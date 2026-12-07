#!/usr/bin/env bash
# Full chain for one split:
#   least-squares physics -> PINN members -> ensemble -> detectors (LOUPE and ablations) -> head features
#   -> heads -> baselines
# Every step is skipped when its output exists, so the script can be re-run after an interruption.
#
# Order matters for three groups of splits, whose heads train on another split's feature tables:
#   S2s after S4, H2s after H4 (new-maneuver heads train on the hover and waypoint flights of S4 / H4),
#   SEAD* after R0_f0, R0_f1, R0_f2 (the UAV-SEAD heads train on the RflyMAD real training pools).
# pipelines/run_all.sh runs the splits in a valid order.
#
# Usage: bash pipelines/run_split.sh R0_f0
# Environment: DEVICE (default cuda:0), ABLATIONS=0 to skip the ablation arms, BASELINES=0 to skip the baselines.
set -euo pipefail
S=$1
REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"
R="${LOUPE_RUNS:-$REPO/runs}/$S"
DEVICE=${DEVICE:-cuda:0}
ABLATIONS=${ABLATIONS:-1}
BASELINES=${BASELINES:-1}
py() { python "$@"; }

# ---------------- recipe ----------------
case $S in
  S4|S2s|H4|H2s) KIND=sim ;;
  TD_*)          KIND=tudelft ;;
  *)             KIND=real ;;            # RflyMAD real (R*) and UAV-SEAD
esac
FIT_ARGS=""
if [ $KIND = sim ]; then
  BETA=0.1; CROSSFIT=0
  DET_ARGS="--channels res anom --alarm-channels anom --aero 0.3 5"
else
  BETA=1; CROSSFIT=1; FIT_ARGS="--crossfit"
  DET_ARGS="--channels res anom --res-weight 0.5 --yaw-trim 0.99"
fi
if [ $KIND = tudelft ]; then              # measured rotor speed as input: thrust linear in u, no motor lag
  FIT_ARGS="$FIT_ARGS --a2-zero --tau 0"
  case $S in TD_HoverFly_*) FIT_ARGS="$FIT_ARGS --no-aero-moment" ;; esac   # no velocity logged
fi
POOLS="test calpool"
case $S in R*|TD_*) POOLS="$POOLS trainpool" ;; S4|H4) POOLS="$POOLS val" ;; esac

# ---------------- 1. least-squares physics ----------------
[ -f $R/physics/theta_tied.json ] || py scripts/fit_physics.py --split $S $FIT_ARGS --out $R/physics

# ---------------- 2. PINN members and ensembles ----------------
members() {   # members <out dir> [extra train_pinn args]
  local out=$1; shift
  for k in 0 1 2 3 4; do
    [ -f $out/theta_s$k.json ] || py scripts/train_pinn.py --split $S --theta $R/physics/theta_tied.json --flights fit \
      --seed $k --beta $BETA --freeze-aero --device $DEVICE --out $out "$@"
    if [ $CROSSFIT = 1 ]; then
      [ -f $out/theta_s${k}_cal.json ] || py scripts/train_pinn.py --split $S --theta $R/physics/theta_tied_cal.json \
        --flights cal --seed $k --beta $BETA --freeze-aero --device $DEVICE --out $out "$@"
    fi
  done
  [ -f $out/gphi_ens.pt ] || py scripts/ensemble_pinn.py --pinn-dir $out --k 5
  if [ $CROSSFIT = 1 ]; then [ -f $out/gphi_ens_cal.pt ] || py scripts/ensemble_pinn.py --pinn-dir $out --k 5 --cal; fi
}
members $R/pinn
if [ $ABLATIONS = 1 ]; then
  members $R/pinn_rawloss --no-bp
  members $R/pinn_fullinput --input-mode full
fi

# ---------------- 3. detectors and head features ----------------
detector() {   # detector <arm> <theta prefix> [<network prefix>]
  local arm=$1 th=$2 g=${3:-} out=$R/detectors/$1 args
  args="--theta $th.json"
  [ -n "$g" ] && args="$args --gphi $g.pt"
  if [ $CROSSFIT = 1 ]; then
    args="$args --crossfit-theta ${th}_cal.json"
    [ -n "$g" ] && args="$args --crossfit-gphi ${g}_cal.pt"
  fi
  [ -f $out/detector.json ] || py scripts/calibrate.py --split $S $args $DET_ARGS --out $out
  [ -f $out/detect/summary.json ] || py scripts/detect.py --detector $out --which test
  for role in $POOLS; do
    [ $role = val ] && { [ -f $out/detect_val/summary.json ] || py scripts/detect.py --detector $out --which val; }
    [ -f $R/features/${arm}_$role.parquet ] || py scripts/head_features.py --detector $out --role $role --out $R/features/${arm}_$role
  done
}
detector loupe $R/pinn/theta_ens $R/pinn/gphi_ens
detector nonet $R/physics/theta_tied
if [ $ABLATIONS = 1 ]; then
  detector rawloss $R/pinn_rawloss/theta_ens $R/pinn_rawloss/gphi_ens
  detector fullinput $R/pinn_fullinput/theta_ens $R/pinn_fullinput/gphi_ens
fi
# physics-residual row: the untied least-squares theta (on HIL and TU Delft the tied one, as in the paper)
case $S in H*|TD_*) PHYS=$R/physics/theta_tied ;; *) PHYS=$R/physics/theta_ls ;; esac
out=$R/detectors/physres
if [ ! -f $out/detect/summary.json ]; then
  args="--theta $PHYS.json"; [ $CROSSFIT = 1 ] && args="$args --crossfit-theta ${PHYS}_cal.json"
  [ -f $out/detector.json ] || py scripts/calibrate.py --split $S $args $DET_ARGS --out $out
  py scripts/detect.py --detector $out --which test
fi

# ---------------- 4. heads ----------------
head() {   # head <name> <train_head args>
  local name=$1; shift
  [ -f $R/heads/$name/detect/summary.json ] || py scripts/train_head.py --split $S --device $DEVICE --out $R/heads/$name "$@"
}
head loupe --arm loupe --inputs loupe
head nocmd --arm loupe --inputs nocmd
head cmdstate --arm loupe --inputs cmdstate
head raw --arm loupe --inputs raw
head rawcmd --arm loupe --inputs rawcmd
head loupe_tau10 --arm loupe --inputs loupe --tau 10
head loupe_tau40 --arm loupe --inputs loupe --tau 40
head nonet --arm nonet --inputs loupe
if [ $ABLATIONS = 1 ]; then
  head rawloss --arm rawloss --inputs loupe
  head fullinput --arm fullinput --inputs loupe
fi

# ---------------- 5. baselines ----------------
if [ $BASELINES = 1 ]; then
  M="sigma3 lstm_ae iforest ekf autocorr tranad usad"
  [ $KIND = tudelft ] && M="sigma3 lstm_ae iforest autocorr tranad usad"   # no EKF innovations logged
  py scripts/baselines.py --split $S --theta $R/physics/theta_ls.json --methods $M --device $DEVICE --out $R/baselines
fi
echo "done $S"
