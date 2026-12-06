"""Fast unit tests for SenseNet. Run: python -m pytest -q"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from classify import classify  # noqa: E402
from config import Config  # noqa: E402
from detect import detect  # noqa: E402
from localize import localize  # noqa: E402
from pipeline import run  # noqa: E402
from sim import Event, simulate  # noqa: E402
from topology import build_topology  # noqa: E402

CFG = Config()
TOPO = build_topology(CFG)


def test_topology_counts():
    assert len(TOPO.get_onts_under("feeder")) == 32
    assert all(len(TOPO.get_onts_under(b)) == 8 for b in TOPO.branches)
    assert TOPO.get_onts_under("drop_13") == [13]
    assert TOPO.get_segment_of_ont(13) == "drop_13"


def test_sim_seeded_and_quantized():
    t1, a, _ = simulate(CFG, [], np.random.default_rng(3))
    t2, b, _ = simulate(CFG, [], np.random.default_rng(3))
    assert np.array_equal(a, b)
    steps = a / CFG.quant_step_db
    assert np.allclose(steps, np.round(steps), atol=1e-6)


def test_sim_cut_gives_los_on_right_onts():
    _, rx, _ = simulate(CFG, [Event("cut", "branch_2", 10 * 3600, 0, 0)], np.random.default_rng(1))
    late = rx[-1] <= CFG.los_floor_dbm
    assert late[16:24].all() and late.sum() == 8


def test_noise_only_no_flags():
    t, rx, _ = simulate(CFG, [], np.random.default_rng(4242))
    assert detect(t, rx, CFG)["flags"].sum() == 0


def test_detector_is_causal():
    t, rx, _ = simulate(CFG, [Event("step_dip", "branch_1", 9 * 3600, 0, 1.5)], np.random.default_rng(5))
    cut_at = 700
    full = detect(t, rx, CFG)["flags"][:cut_at]
    part = detect(t[:cut_at], rx[:cut_at], CFG)["flags"]
    assert np.array_equal(full, part)


@pytest.mark.parametrize("seg,level", [("branch_3", "branch"), ("feeder", "feeder"), ("drop_6", "drop")])
def test_localization_levels(seg, level):
    out = run(CFG, [Event("step_dip", seg, 10 * 3600, 0, 2.0)], seed=11)
    assert [a["segment"] for a in out["alerts"]] == [seg]
    assert out["alerts"][0]["level"] == level


@pytest.mark.parametrize("ev", [
    Event("step_dip", "branch_1", 10 * 3600, 0, 2.0),
    Event("transient", "branch_2", 9 * 3600, 25 * 60, 2.5),
    Event("slow_drift", "branch_0", 8 * 3600, 6 * 3600, 2.5),
    Event("cut", "drop_5", 11 * 3600, 0, 0),
    Event("vibration", "branch_3", 12 * 3600, 40 * 60, 0.6),
])
def test_classification(ev):
    t, rx, _ = simulate(CFG, [ev], np.random.default_rng(7))
    det = detect(t, rx, CFG)
    alerts = localize(det, t, TOPO, CFG)
    assert len(alerts) == 1
    assert classify(alerts[0], det, CFG)["type"] == ev.kind
