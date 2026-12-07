"""Where the data lives and how a flight is loaded.

Three roots, each set by an environment variable or left at its default inside the repository:

    LOUPE_DATA   raw downloads                      (default: data/)
    LOUPE_CACHE  parsed flights and flight indexes  (default: cache/)
    LOUPE_RUNS   models, detectors and results      (default: runs/)

Every dataset has the same cache layout, cache/<dataset>/{index.csv, flights/<flight_id>.parquet}:

    rflymad  RflyMAD real and software-in-the-loop flights (ids Real_*, SIL_*)
    hil      RflyMAD hardware-in-the-loop flights        (ids HIL_*)
    tudelft  TU Delft propeller-damage flights          (ids Real_TUD_*)
    sead     UAV-SEAD flights                            (ids Real_SEAD_*)

The dataset of a flight follows from its id and the dataset of a split from its name, so no script needs a dataset
argument. Split files (lists of flight ids by role) are in splits/<name>.json.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASETS = ("rflymad", "hil", "tudelft", "sead")


def data_root() -> str:
    return os.environ.get("LOUPE_DATA") or os.path.join(REPO, "data")


def cache_root() -> str:
    return os.environ.get("LOUPE_CACHE") or os.path.join(REPO, "cache")


def runs_root() -> str:
    return os.environ.get("LOUPE_RUNS") or os.path.join(REPO, "runs")


def splits_dir() -> str:
    return os.environ.get("LOUPE_SPLITS") or os.path.join(REPO, "splits")


def run_dir(split: str, *parts: str) -> str:
    """runs/<split>/<parts...>"""
    return os.path.join(runs_root(), split, *parts)


def dataset_of_flight(fid: str) -> str:
    if fid.startswith("Real_TUD_"):
        return "tudelft"
    if fid.startswith("Real_SEAD_"):
        return "sead"
    if fid.startswith("HIL_"):
        return "hil"
    return "rflymad"


def dataset_of_split(name: str) -> str:
    if name.startswith("TD_"):
        return "tudelft"
    if name.startswith("SEAD"):
        return "sead"
    if name.startswith("H"):
        return "hil"
    return "rflymad"


def dataset_dir(dataset: str) -> str:
    assert dataset in DATASETS, dataset
    return os.path.join(cache_root(), dataset)


def flight_path(fid: str) -> str:
    return os.path.join(dataset_dir(dataset_of_flight(fid)), "flights", f"{fid}.parquet")


@lru_cache(maxsize=None)
def index(dataset: str) -> pd.DataFrame:
    """Flight index of one dataset, indexed by flight_id."""
    return pd.read_csv(os.path.join(dataset_dir(dataset), "index.csv"), low_memory=False).set_index("flight_id")


def info(fid: str) -> pd.Series:
    """Index row of one flight."""
    return index(dataset_of_flight(fid)).loc[fid]


def load_split(name: str) -> dict:
    sp = json.load(open(os.path.join(splits_dir(), f"{name}.json")))
    sp.setdefault("name", name)
    return sp


def load_flight(fid: str, columns=None) -> pd.DataFrame:
    """Parsed flight table (100 Hz) with its airframe size attached (the detector picks theta and arm length by it)."""
    df = pd.read_parquet(flight_path(fid), columns=columns)
    mm = info(fid).airframe_mm
    df["airframe_mm"] = int(mm) if np.isfinite(mm) else 0
    return df
