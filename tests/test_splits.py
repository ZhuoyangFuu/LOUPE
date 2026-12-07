"""Split integrity: roles disjoint by flight, real-flight roles disjoint by date, every injected fault has an onset."""

import glob
import itertools
import json
import os

import numpy as np
import pytest

from loupe.data import dataset_dir, info, splits_dir

ROLE = {
    "fit": ["fit"],
    "cal": ["cal"],
    "val": ["val_healthy", "val_anom", "val_other"],
    "test": ["test_healthy", "test_anom", "test_other"],
}
FILES = sorted(glob.glob(os.path.join(splits_dir(), "*.json")))
HAVE_CACHE = os.path.exists(os.path.join(dataset_dir("rflymad"), "index.csv"))


def roles(f):
    s = json.load(open(f))
    return {r: {x for k in ks for x in s.get(k, [])} for r, ks in ROLE.items()}


@pytest.mark.parametrize("f", FILES, ids=os.path.basename)
def test_roles_disjoint_by_flight(f):
    R = roles(f)
    for a, b in itertools.combinations(R, 2):
        assert not (R[a] & R[b]), (a, b)


@pytest.mark.skipif(not HAVE_CACHE, reason="no flight cache")
@pytest.mark.parametrize(
    "f", [x for x in FILES if os.path.basename(x).startswith(("R", "SEAD", "TD_"))], ids=os.path.basename
)
def test_real_roles_disjoint_by_date(f):
    D = {r: {str(info(x).date) for x in v} for r, v in roles(f).items()}
    for a, b in itertools.combinations(D, 2):
        assert not (D[a] & D[b]), (a, b)


@pytest.mark.skipif(not HAVE_CACHE, reason="no flight cache")
@pytest.mark.parametrize(
    "f", [x for x in FILES if not os.path.basename(x).startswith(("SEAD", "TD_"))], ids=os.path.basename
)
def test_injected_faults_have_onset(f):
    bad = [
        x
        for v in roles(f).values()
        for x in v
        if info(x).fault_type != "no_fault" and not np.isfinite(info(x).rc_t_inject)
    ]
    assert not bad
