# LOUPE: calibrated rotor fault detection for quadrotors

LOUPE detects rotor faults (lost thrust, damaged or loose propellers) in quadrotor flight logs and in flight. The
autopilot hides a rotor fault: it raises the command of the weak rotor, and the motion stays almost nominal. LOUPE
models the closed loop instead of fighting it.

* A **physics-informed network** predicts forces and torques from the motor commands (or rotor speeds) and the state.
  The rigid-body model is fitted in the 0.5-8 Hz band, where the commands still drive the motion, so the slow trim
  of the autopilot does not bias the torque gains. A small network learns what the rigid-body model misses.
* A **rotor solve** explains each 1 s window of residual with bounded nuisances (wind, payload, centre-of-gravity
  shift, yaw trim) and a per-rotor loss of effectiveness.
* An **evidence head** (a small temporal convolutional network) reads the physics evidence, the flight state and
  the closed-loop command features of each window.
* **Conformal p-values and a CUSUM** turn the scores into alarms, with the threshold set for at most one false alarm
  per hour on healthy calibration flights.

![LOUPE overview](docs/overview.png)

## Repository layout

```
loupe/            the package
  physics/        rigid-body model, least-squares fit, tied aerodynamic moment, nuisance map, rotor solve
  learn/          physics-informed training of the residual network, window sampling
  detect/         window channels, rotor-score floor, conformal p-values, CUSUM, detector calibration, verdicts
  head/           evidence head and its window inputs
  baselines/      LSTM-AE, isolation forest, TranAD, USAD, EKF innovation, autocorrelation, 3-sigma residual
  parse/          ULog parsing and RflyMAD test-case metadata
  eval/           per-flight metrics, threshold calibration, methods and test conditions
  data.py         data roots, flight cache, split files
configs/          model and detector settings
splits/           the 26 train / calibration / test splits used in the paper
scripts/          one script per pipeline step (see below)
scripts/data/     download and preparation of the four datasets
scripts/analysis/ analyses of the paper (two-level response, band sweep, nuisance bound, missed faults, spectra)
pipelines/        full chains: one split, or every split plus the evaluation
figures/          figures of the paper
onboard/          streaming engine for a vehicle computer (numpy only), bundle export, replay and comparison
tests/            unit tests
```

## Installation

Python 3.10 or newer. A CUDA GPU speeds up network training; everything else runs on the CPU.

```bash
git clone <this repository> loupe && cd loupe
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest -q        # tests that need the parsed flights are skipped until the data are prepared
```

## Data

Four public datasets. Raw downloads go to `data/`, parsed flights to `cache/`, models and outputs to `runs/`
(all three can be moved with the environment variables `LOUPE_DATA`, `LOUPE_CACHE` and `LOUPE_RUNS`).

| Dataset | Content | Get it | Prepare |
|---|---|---|---|
| RflyMAD (real + SIL) | quadrotor, real flights and PX4 software-in-the-loop, injected motor, propeller, sensor, wind and load faults | `bash scripts/data/download_rflymad.sh` (Kaggle API token needed) | `python scripts/data/prepare_rflymad.py --dataset rflymad` |
| RflyMAD-HIL | PX4 hardware-in-the-loop flights of the same test cases | same script | `python scripts/data/prepare_rflymad.py --dataset hil` |
| TU Delft propeller damage | two vehicles (DragonFly, HoverFly), damaged or loose propellers, rotor speeds logged | 4TU.ResearchData, doi:10.4121/308d8c70-cc88-45fb-b16a-5bd80531beef.v2; extract to `data/tudelft/` so that `flight_dragonfly_exp/` and `flight_hoverfly_exp/` are there | `python scripts/data/prepare_tudelft.py` |
| UAV-SEAD | real PX4 flights with expert anomaly annotations | Hugging Face `aykutkabaoglu/uav-flight-anomaly-dataset`, fetched by the prepare script | `python scripts/data/prepare_sead.py --download` |

The raw data take about 100 GB and the parsed cache about 16 GB. The split files in `splits/` are the ones used in
the paper; the TU Delft and UAV-SEAD prepare scripts regenerate theirs identically.

Splits:

| Name | Test condition |
|---|---|
| `R0_f0`, `R0_f1`, `R0_f2` | RflyMAD real, new days (three folds) |
| `R2d` | RflyMAD real, new maneuvers |
| `R4` | RflyMAD real, reverse shift |
| `S4`, `S2s` | PX4 SIL, wind and load / new maneuvers |
| `H4`, `H2s` | PX4 HIL, wind and load / new maneuvers |
| `TD_DragonFly_*`, `TD_HoverFly_*` | TU Delft, leave one date out |
| `SEADc`, `SEADr_f0-2` | UAV-SEAD, chronological / new days |

## Reproducing the paper

Everything, detached (several days on one GPU):

```bash
nohup setsid bash pipelines/run_all.sh > run_all.log 2>&1 < /dev/null &
```

`pipelines/run_split.sh <split>` runs one split and skips every step whose output exists. The main steps for a
real split (RflyMAD real or UAV-SEAD):

```bash
S=R0_f0; R=runs/$S
# 1. least-squares physics on the fit and the calibration flights separately (cross-fitting), then the tied aero moment
python scripts/fit_physics.py --split $S --crossfit --out $R/physics
# 2. five PINN members on each half, then the two ensembles
for k in 0 1 2 3 4; do
  python scripts/train_pinn.py --split $S --theta $R/physics/theta_tied.json --flights fit --seed $k --beta 1 \
      --freeze-aero --out $R/pinn
  python scripts/train_pinn.py --split $S --theta $R/physics/theta_tied_cal.json --flights cal --seed $k --beta 1 \
      --freeze-aero --out $R/pinn
done
python scripts/ensemble_pinn.py --pinn-dir $R/pinn --k 5
python scripts/ensemble_pinn.py --pinn-dir $R/pinn --k 5 --cal
# 3. window detector (residual scale, nuisance bounds, conformal calibration), test windows, head inputs
python scripts/calibrate.py --split $S --theta $R/pinn/theta_ens.json --gphi $R/pinn/gphi_ens.pt \
    --crossfit-theta $R/pinn/theta_ens_cal.json --crossfit-gphi $R/pinn/gphi_ens_cal.pt \
    --channels res anom --res-weight 0.5 --yaw-trim 0.99 --out $R/detectors/loupe
python scripts/detect.py --detector $R/detectors/loupe --which test
for role in test calpool trainpool; do
  python scripts/head_features.py --detector $R/detectors/loupe --role $role --out $R/features/loupe_$role
done
# 4. evidence head, calibrated on the calibration pool, scored on the test flights
python scripts/train_head.py --split $S --arm loupe --inputs loupe --out $R/heads/loupe
# 5. baselines
python scripts/baselines.py --split $S --theta $R/physics/theta_ls.json --out $R/baselines
```

Simulated splits (`S*`, `H*`) use `--beta 0.1`, no cross-fitting, and the detector options
`--channels res anom --alarm-channels anom --aero 0.3 5`. TU Delft splits take the measured rotor speed as input and
fit with `--a2-zero --tau 0`. `run_split.sh` holds the exact recipe of every split, the ablation arms (no network,
raw-residual loss, full-input network) and the ablation heads. Three groups depend on another split: `S2s` after
`S4`, `H2s` after `H4`, and the UAV-SEAD splits after `R0_f0-2`; `run_all.sh` keeps that order.

Then the evaluation, the tables and the analyses:

```bash
python scripts/evaluate.py --out results --analyses mondrian sensitivity
python scripts/tables.py --results results                 # results/tables.txt (Tables I-III)
python scripts/analysis/response.py --out results          # alert / confirm response
python scripts/analysis/band_sweep.py --out results        # torque-gain bias against the fit band
python scripts/analysis/roll_spectrum.py --out results
python scripts/analysis/nuisance_bound.py --out results
python scripts/analysis/missed_faults.py
python figures/example_flight.py                          # figures go to results/figures
python figures/trim_bias.py
python figures/matched.py
```

The comparison with Imran et al. uses the authors' code (Zenodo record 23422874); download it and run
`python scripts/baseline_imran.py --code <their folder> --convert`.

## Main result

Detection within 30 s of the fault onset (%) / false alarms per hour on the test flights, each split at its own
calibrated threshold (target one false alarm per hour):

| Condition | LOUPE | Physics residual | Raw-signal head |
|---|---|---|---|
| RflyMAD real, new days | 88.8 / 1.51 | 77.1 / 0.17 | 79.6 / 0.00 |
| RflyMAD real, new maneuvers | 97.5 / 7.25 | 93.3 / 1.61 | 62.2 / 0.00 |
| RflyMAD real, reverse shift | 71.1 / 0.39 | 72.7 / 2.73 | 86.8 / 0.39 |
| PX4 SIL, wind and load | 99.9 / 0.00 | 86.3 / 0.00 | 99.6 / 0.00 |
| PX4 SIL, new maneuvers | 100 / 0.73 | 92.2 / 14.3 | 70.9 / 8.85 |
| PX4 HIL, wind and load | 99.7 / 0.58 | 76.0 / 0.22 | 100 / 0.00 |
| PX4 HIL, new maneuvers | 98.2 / 1.66 | 96.0 / 46.8 | 89.4 / 6.12 |
| TU Delft, DragonFly | 51.8 / 12.7 | 8.6 / 2.83 | 30.5 / 17.0 |
| TU Delft, HoverFly | 83.0 / 5.60 | 45.5 / 28.0 | 46.6 / 0.00 |
| Mean detection | 87.8 | 72.0 | 73.9 |

`results/tables.txt` has every method of the paper, including the baselines and the ablations.

## On-board

`onboard/` runs the trained detector window by window as samples arrive, with numpy only (no torch on the vehicle).
On a Jetson Orin NX one 0.5 s step takes about 37 ms on one core.

```bash
python onboard/export_bundle.py --split R0_f0          # on the workstation
# copy the repository (or loupe/, configs/ and onboard/) to the vehicle computer, then
python onboard/replay.py --split R0_f0 --mode fast --tag orin
python onboard/compare.py --run onboard/results/orin_R0_f0_fast   # agreement with the offline run
```

## License

MIT, see `LICENSE`. The datasets keep their own licenses.
