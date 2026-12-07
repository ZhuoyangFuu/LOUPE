#!/usr/bin/env bash
# Download RflyMAD (real + SIL) and RflyMAD-HIL from Kaggle into $LOUPE_DATA/rflymad (default: <repo>/data/rflymad).
# Needs the Kaggle CLI with an API token (https://www.kaggle.com/docs/api). About 60 GB; HIL keeps only the ULogs and
# TestInfo files. Each part is skipped once it is complete.
set -eu
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="${LOUPE_DATA:-$REPO/data}/rflymad"
mkdir -p "$OUT"
cd "$OUT"

for slug in rflymad rflymad-sil; do
  [ -f "$slug/.done" ] && { echo "$slug: already downloaded"; continue; }
  mkdir -p "$slug"
  kaggle datasets download -d "xianglile/$slug" -p "$slug" --unzip
  touch "$slug/.done"
done

if [ ! -f rflymad-hil/.done ]; then
  mkdir -p rflymad-hil && cd rflymad-hil
  kaggle datasets download -d xianglile/rflymad-hil -p .
  unzip -q -n rflymad-hil.zip '*.ulg' '*TestInfo*'
  rm -f rflymad-hil.zip
  touch .done
  cd ..
fi
echo "RflyMAD in $OUT"
