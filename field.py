"""Field-like stress test, and SenseNet v2 that uses more of what a real PON already reports.

Why: the lab setting (1-minute polling, 0.08 dB noise, 1-4 dB events, perfect inventory,
nothing else going on) gives numbers that look too clean. This file adds the things a real
access network has, and measures the pipeline again.

Field impairments (all ASSUMPTIONS, chosen to be on the harsh side, none tuned on test seeds):
  * Rx polled every 5 minutes instead of every minute
  * 0.15 dB reading noise, event losses drawn from 0.3-4 dB
  * customers switch ONTs off: 3% chance per ONT per day, for 1-10 h; only half of those
    ONTs send a dying-gasp message first (G.984 / G.988), the rest just go dark
  * ONT laser aging on single homes (upstream power fades 1-3 dB over hours)
  * 3% of readings missing (the NMS holds the last value)
  * inventory errors: 2 ONTs on the port are recorded under the wrong branch

SenseNet v1 = the existing pipeline on downstream Rx (ONT side) only.
SenseNet v2 adds three signals operators already have:
  * upstream Rx of every ONT measured at the OLT (ONU Rx power at the OLT port)
  * dying gasp events
  * the ONT's own transmit / bias readings (laser health)
and uses them to
  * average downstream and upstream residuals (two independent readings of the same fiber
    loss, so noise drops by about sqrt 2 and small drifts are found sooner),
  * drop single-home LOS that follows a dying gasp (customer switched it off),
  * call a single-home change that shows up only upstream an ONT laser issue, not fiber,
  * use the 1490/1310 nm loss ratio: macrobends hurt the longer wavelength more.

Usage: python field.py [--trials N]   -> results_field/field_report.json
"""
from __future__ import annotations

import argparse
import json
import os
from copy import deepcopy
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd

from config import Config
from evaluate import LEVELS, score
from pipeline import analyse
from sim import EVENT_KINDS, Event, make_random_event, simulate
from topology import build_topology

OUT = os.environ.get("FIELD_OUT", "results_field")
SEED0 = int(os.environ.get("FIELD_SEED0", 500_000))
V2_FRAC = 0.6            # chosen on tuning seeds 700000+ (see README), not on SEED0          # never used for tuning anything


FIELD = dict(poll_s=300, noise_db=0.15, up_noise_db=0.2, mag=(0.3, 4.0),
             poweroff_per_ont_day=0.03, poweroff_h=(1, 10), gasp_frac=0.5,
             missing_frac=0.03, inventory_swaps=1, laser_mag=(1.0, 3.0))


def field_cfg() -> Config:
    return Config().with_(sample_interval_s=FIELD["poll_s"], noise_std_db=FIELD["noise_db"],
                          event_mag_min_db=FIELD["mag"][0], event_mag_max_db=FIELD["mag"][1])


def recorded_topology(cfg: Config, rng: np.random.Generator):
    """Inventory with mistakes: swap pairs of ONTs between two different branches."""
    topo = build_topology(cfg)
    rec = deepcopy(topo)
    per = cfg.onts_per_branch
    for _ in range(FIELD["inventory_swaps"]):
        b1, b2 = rng.choice(cfg.n_branches, 2, replace=False)
        o1 = int(b1 * per + rng.integers(per)); o2 = int(b2 * per + rng.integers(per))
        s1, s2 = rec.segments[f"branch_{b1}"]["onts"], rec.segments[f"branch_{b2}"]["onts"]
        s1[s1.index(o1)] = o2; s2[s2.index(o2)] = o1
        rec.branch_of_ont[o1], rec.branch_of_ont[o2] = b2, b1
    return topo, rec


def simulate_field(cfg: Config, events: list[Event], ont_events: list[dict], rng, topo):
    """Downstream Rx (ONT), upstream Rx (OLT), ONT bias current, dying-gasp flags."""
    phase = rng.uniform(0, 2 * np.pi)                # one temperature cycle for the whole cable route
    t, down, truth = simulate(cfg, events, rng, topo, phase=phase)
    # Upstream sees the same fiber losses. Macrobends lose less at 1310 nm than at 1490 nm.
    up_events = []
    for ev in events:
        r = rng.uniform(0.4, 0.7) if ev.kind in ("step_dip", "slow_drift") and rng.random() < 0.6 else rng.uniform(0.9, 1.1)
        up_events.append(Event(ev.kind, ev.segment, ev.t_start_s, ev.duration_s,
                               ev.magnitude_db * (1 if ev.kind in ("cut", "vibration") else r)))
    cu = cfg.with_(base_rx_dbm=-24.0, noise_std_db=FIELD["up_noise_db"])
    _, up, _ = simulate(cu, up_events, rng, topo, phase=phase)
    # A neighbouring PON port on the same OLT card and cable route: same temperature cycle,
    # its own ONTs and noise, no fault. v2 uses it as the temperature reference.
    _, ref_down, _ = simulate(cfg, [], rng, topo, phase=phase)
    _, ref_up, _ = simulate(cu, [], rng, topo, phase=phase)
    T, N = down.shape
    bias = 12 + rng.normal(0, 0.15, (T, N))           # mA, ONT laser bias
    gasp = np.zeros((T, N), bool)
    off = np.zeros((T, N), bool)
    # background: customers switching ONTs off
    for j in range(N):
        if rng.random() < FIELD["poweroff_per_ont_day"] * cfg.duration_h / 24:
            ont_events = ont_events + [{"kind": "power_off", "ont": j, "t0": rng.uniform(0, t[-1]),
                                        "dur": rng.uniform(*FIELD["poweroff_h"]) * 3600, "background": True}]
    for oe in ont_events:
        j, i0 = oe["ont"], int(np.searchsorted(t, oe["t0"]))
        if oe["kind"] == "power_off":
            i1 = int(np.searchsorted(t, oe["t0"] + oe["dur"]))
            off[i0:i1, j] = True
            if rng.random() < FIELD["gasp_frac"] and i0 < T:
                gasp[i0, j] = True
        elif oe["kind"] == "laser_aging":
            ramp = np.clip((t - oe["t0"]) / oe["ramp_s"], 0, 1) * oe["mag"]
            up[:, j] -= ramp
            bias[:, j] += ramp * 4                      # APC loop drives more current
    for a in (down, up):
        a[off] = cfg.los_floor_dbm
    # missing readings: hold last value (what most NMS dashboards show)
    miss = rng.random((T, N)) < FIELD["missing_frac"]
    miss[0] = False
    for a in (down, up, bias):
        for i in range(1, T):
            a[i, miss[i]] = a[i - 1, miss[i]]
    return t, down, up, bias, gasp, truth, (ref_down, ref_up)


def _merge_streams(down, up, cfg: Config):
    """Inverse-variance average of downstream and upstream residuals, on the downstream scale."""
    warm = int(cfg.warmup_h * 3600 / cfg.sample_interval_s)
    los = (down <= cfg.los_floor_dbm + 1e-9) | (up <= cfg.los_floor_dbm + 1e-9)
    dref = np.median(down[:warm], axis=0); uref = np.median(up[:warm], axis=0)
    vd = np.maximum(np.var(np.diff(down[:warm], axis=0), axis=0) / 2, 1e-4)
    vu = np.maximum(np.var(np.diff(up[:warm], axis=0), axis=0) / 2, 1e-4)
    wd = (1 / vd) / (1 / vd + 1 / vu)
    comb = dref + wd * (down - dref) + (1 - wd) * (up - uref)
    comb[los] = cfg.los_floor_dbm
    return comb


def remove_reference(comb, ref_comb, cfg: Config):
    """Subtract the neighbouring port's common trend (temperature) instead of this port's own.
    A feeder fault moves every ONT on THIS port, so using this port's own median would hide it."""
    warm = int(cfg.warmup_h * 3600 / cfg.sample_interval_s)
    los = comb <= cfg.los_floor_dbm + 1e-9
    rr = ref_comb - np.median(ref_comb[:warm], axis=0)
    cm = np.median(rr, axis=1)
    k = max(1, cfg.samples(60))
    cm = np.convolve(np.pad(cm, (k // 2, k - 1 - k // 2), mode="edge"), np.ones(k) / k, mode="valid")
    out = comb - cm[:, None]
    out[los] = cfg.los_floor_dbm
    return out


DRIFT_K, DRIFT_MIN_DB = float(os.environ.get("DRIFT_K", 6.0)), float(os.environ.get("DRIFT_MIN", 0.25))    # chosen on tuning seeds 700000+


def segment_drift_stage(t, x, cfg: Config, rec):
    """Long-horizon check per branch and for the feeder: average the residual of all homes on
    the segment (noise falls by sqrt(n)), smooth over an hour and compare with the warm-up level.
    Catches sub-dB drifts that never push any single home over its own threshold."""
    warm = int(cfg.warmup_h * 3600 / cfg.sample_interval_s)
    los = x <= cfg.los_floor_dbm + 1e-9
    r = np.where(los, np.nan, x - np.median(x[:warm], axis=0))
    k = max(1, cfg.samples(60)); persist = 3
    found = []
    segs = [("feeder", "feeder")] + [(b, "branch") for b in rec.branches]
    for seg, level in segs:
        on = rec.segments[seg]["onts"]
        m = np.nanmedian(r[:, on], axis=1)
        m = np.where(np.isnan(m), 0, m)
        sm = np.convolve(np.pad(m, (k - 1, 0), mode="edge"), np.ones(k) / k, mode="valid")
        sd = np.std(np.diff(sm[:warm])) * np.sqrt(k) + 1e-6
        thr = -max(DRIFT_MIN_DB, DRIFT_K * sd)
        below = sm < thr
        below[:warm] = False
        run = np.convolve(below.astype(int), np.ones(persist, int), mode="full")[:len(below)]
        hit = np.where(run >= persist)[0]
        if len(hit):
            i = int(hit[0])
            j0 = i
            while j0 > warm and sm[j0 - 1] < thr / 2: j0 -= 1
            found.append({"segment": seg, "level": level, "onts": list(on), "type": "slow_drift",
                          "label": "slow loss on the segment (long-horizon check)", "confidence": 0.7,
                          "t_start_s": float(t[i]), "t_last_s": float(t[-1]), "fiber": True, "source": "segment_drift"})
    # keep the deepest segments only (feeder fires too when one branch drifts)
    br = [f for f in found if f["level"] == "branch"]
    if len(br) >= 3 or (not br and found):
        return [f for f in found if f["level"] == "feeder"]
    return br


def v2_postprocess(alerts, t, down, up, bias, gasp, cfg: Config, rec, x=None):
    """Label single-home alerts that are not fiber faults; add the wavelength hint."""
    warm = int(cfg.warmup_h * 3600 / cfg.sample_interval_s)
    dref = np.median(down[:warm], axis=0); uref = np.median(up[:warm], axis=0); bref = np.median(bias[:warm], axis=0)
    out = []
    for a in alerts:
        a = dict(a)
        i0 = int(np.searchsorted(t, a["t_start_s"])); i1 = max(i0 + 1, int(np.searchsorted(t, a["t_last_s"])) + 1)
        if a["level"] == "drop":
            j = a["onts"][0]
            g0 = max(0, i0 - 3)
            if gasp[g0:i1, j].any():
                a.update(fiber=False, type="customer_power_off", label="ONT switched off (dying gasp)")
            else:
                dd = float(np.median(down[i0:i1, j]) - dref[j]); du = float(np.median(up[i0:i1, j]) - uref[j])
                db = float(np.median(bias[i0:i1, j]) - bref[j])
                if du < -0.5 and abs(dd) < 0.3 * abs(du) and db > 1.0:
                    a.update(fiber=False, type="ont_laser", label="ONT laser aging (upstream only, bias up)")
        if a.get("fiber", True) and a["type"] in ("step_dip", "slow_drift"):
            on = a["onts"]
            dd = float(np.median(down[i0:i1][:, on]) - np.median(dref[on]))
            du = float(np.median(up[i0:i1][:, on]) - np.median(uref[on]))
            if dd < -0.3 and du / dd < 0.75:
                a["hint"] = "1490 nm loss > 1310 nm loss: likely macrobend"
        a.setdefault("fiber", True)
        out.append(a)
    # Direct ONT laser health check, independent of the fiber alerts
    k = max(1, cfg.samples(60))
    for j in range(down.shape[1]):
        if (down[:, j] <= cfg.los_floor_dbm + 1e-9).any():
            continue
        du = np.convolve(up[:, j] - uref[j], np.ones(k) / k, mode="same")
        dd = np.convolve(down[:, j] - dref[j], np.ones(k) / k, mode="same")
        dbias = np.convolve(bias[:, j] - bref[j], np.ones(k) / k, mode="same")
        bad = (du < -1.0) & (dd > -0.3) & (dbias > 2.0)
        bad[:warm] = False
        if bad.sum() >= 3:
            i = int(np.argmax(bad))
            out = [a for a in out if not (a["fiber"] and a["level"] == "drop" and a["onts"][0] == j)]
            if not any((not a["fiber"]) and a["onts"] == [j] for a in out):
                out.append({"segment": f"drop_{j}", "level": "drop", "onts": [j], "type": "ont_laser",
                            "label": "ONT laser aging (upstream only, bias up)", "fiber": False,
                            "t_start_s": float(t[i]), "t_last_s": float(t[-1]), "confidence": 0.8})
    out = fold_alerts(out, rec, cfg)
    if x is not None:
        for d in segment_drift_stage(t, x, cfg, rec):
            covered = any(a["fiber"] and set(d["onts"]) <= set(a["onts"]) | set() and a["level"] != "drop"
                          and a["t_last_s"] >= d["t_start_s"] - 3600 for a in out)
            covered = covered or any(a["fiber"] and a["level"] != "drop" and (set(a["onts"]) >= set(d["onts"]))
                                     and a["t_last_s"] >= d["t_start_s"] - 3600 for a in out)
            if not covered:
                # drop alerts inside this segment become part of it
                inside = [a for a in out if a["fiber"] and a["level"] == "drop" and a["onts"][0] in d["onts"]]
                if inside:
                    d["t_start_s"] = min([d["t_start_s"]] + [a["t_start_s"] for a in inside])
                out = [a for a in out if a not in inside] + [d]
    return out


def fold_alerts(alerts, rec, cfg: Config, window_h: float = 4.0):
    """Slow events cross the threshold one home at a time, hours apart, so the 30-minute
    escalation in localize.py misses them. Fold fiber alerts that start within `window_h`:
      * drop alerts covering >= half of a branch (min 3 homes) -> one branch alert
      * branch alerts on >= 3 of the branches -> one feeder alert
      * a drop alert that starts with a parent alert of the same type but sits on another branch
        in the inventory -> folded in, with an inventory warning (the home is probably mis-recorded)."""
    W = window_h * 3600
    fib = [a for a in alerts if a["fiber"]]; other = [a for a in alerts if not a["fiber"]]
    def merged(group, seg, level):
        types = [g["type"] for g in group]
        onts = sorted({o for g in group for o in g["onts"]} | set(rec.segments[seg]["onts"]))
        return {**group[0], "segment": seg, "level": level, "onts": onts,
                "type": max(set(types), key=types.count),
                "t_start_s": min(g["t_start_s"] for g in group), "t_last_s": max(g["t_last_s"] for g in group),
                "folded": len(group), "fiber": True}
    changed = True
    while changed:
        changed = False
        drops = [a for a in fib if a["level"] == "drop"]
        for b in rec.branches:
            members = set(rec.segments[b]["onts"])
            cand = sorted([a for a in drops if a["onts"][0] in members], key=lambda a: a["t_start_s"])
            for i, a in enumerate(cand):
                grp = [c for c in cand[i:] if c["t_start_s"] - a["t_start_s"] <= W]
                if len(grp) >= max(3, len(members) // 2):
                    fib = [x for x in fib if x not in grp] + [merged(grp, b, "branch")]; changed = True; break
            if changed: break
        if changed: continue
        brs = sorted([a for a in fib if a["level"] == "branch"], key=lambda a: a["t_start_s"])
        for i, a in enumerate(brs):
            grp = [c for c in brs[i:] if c["t_start_s"] - a["t_start_s"] <= W]
            if len({g["segment"] for g in grp}) >= 3:
                fib = [x for x in fib if x not in grp] + [merged(grp, "feeder", "feeder")]; changed = True; break
    parents = [a for a in fib if a["level"] != "drop"]
    keep = []
    for a in fib:
        if a["level"] == "drop":
            step = 2 * cfg.sample_interval_s
            p = next((q for q in parents if abs(q["t_start_s"] - a["t_start_s"]) <= max(step, 1800)
                      and (q["type"] == a["type"] or {q["type"], a["type"]} <= {"step_dip", "slow_drift", "transient"})), None)
            if p is not None:
                p["onts"] = sorted(set(p["onts"]) | set(a["onts"]))
                p.setdefault("inventory_check", []).append(int(a["onts"][0]))
                p["t_start_s"] = min(p["t_start_s"], a["t_start_s"])
                continue
        keep.append(a)
    return keep + other


def run_field(kind, level, seed, ont_kind=None):
    cfg = field_cfg()
    rng = np.random.default_rng(seed)
    topo, rec = recorded_topology(cfg, rng)
    events = [] if kind is None else [make_random_event(kind, cfg, rng, level)]
    ont_events = []
    if ont_kind == "laser_aging":
        ont_events = [{"kind": "laser_aging", "ont": int(rng.integers(cfg.n_onts)),
                       "t0": rng.uniform(5 * 3600, 15 * 3600), "ramp_s": rng.uniform(1, 4) * 3600,
                       "mag": rng.uniform(*FIELD["laser_mag"])}]
    elif ont_kind == "power_off":
        ont_events = [{"kind": "power_off", "ont": int(rng.integers(cfg.n_onts)),
                       "t0": rng.uniform(5 * 3600, 15 * 3600), "dur": rng.uniform(*FIELD["poweroff_h"]) * 3600}]
    t, down, up, bias, gasp, truth, ref = simulate_field(cfg, events, ont_events, rng, topo)
    days = cfg.duration_h / 24
    res = {"kind": kind or ont_kind or "noise", "level": level, "seed": seed,
           "mag": events[0].magnitude_db if events else np.nan}
    for ver in ("v1", "v2"):
        if ver == "v1":
            o = analyse(t, down, cfg, rec)
            alerts = [dict(a, fiber=True) for a in o["alerts"]]
        else:
            c2 = cfg.with_(use_common_mode=False, frac_thresh=V2_FRAC)
            x = remove_reference(_merge_streams(down, up, cfg), _merge_streams(*ref, cfg), cfg)
            o = analyse(t, x, c2, rec)
            alerts = v2_postprocess(o["alerts"], t, down, up, bias, gasp, c2, rec, x)
        fib = [a for a in alerts if a["fiber"]]
        # score fiber faults against truth using the TRUE topology segment names
        if truth:
            s = score({"alerts": fib, "truth": truth, "baseline": o["baseline"], "cfg": cfg})
            res.update({f"{ver}_{k}": s[k] for k in ("detected", "delay_min", "seg_correct", "type_correct")})
            res[f"{ver}_extra"] = s["extra_alerts"]
            res[f"{ver}_alerts"] = len(fib)
            res["base_detected"] = s["base_detected"]; res["base_alarms"] = s["base_alarms"]
        else:
            res[f"{ver}_false"] = len(fib) / days
            res[f"{ver}_false_home_dark"] = sum(a["level"] == "drop" and a["type"] == "cut" for a in fib) / days
            if ont_kind:
                j = ont_events[0]["ont"]
                res[f"{ver}_ont_misread_as_fiber"] = any(j in a["onts"] for a in fib)
                res[f"{ver}_ont_named"] = any(j in a["onts"] and not a["fiber"] for a in alerts)
    return res


def ci(x, n=2000, seed=1):
    x = np.asarray(x, float); r = np.random.default_rng(seed)
    b = [r.choice(x, len(x)).mean() for _ in range(n)]
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def site_summary(path=f"{OUT}/field_report.json"):
    """The block that web/results.json shows on the home and Results pages."""
    F = json.load(open(path))
    p = lambda x: f"{x*100:.0f}%" if x in (0, 1) else f"{x*100:.1f}%"
    v1, v2, b = F["v1"], F["v2"], F["classic_3dB_alarm"]
    row = lambda name, key, fmt=p: [name, fmt(v1[key]), fmt(v2[key])]
    return {"n": F["fiber_faults"], "ci": v2["ci95"],
            "kpis": [[p(v2["detected"]), "faults detected"], [p(v2["segment_exact"]), "exact segment named"],
                     [f"{v2['alerts_per_fault']:.1f} vs {b['alarms_per_fault']:.1f}", "alerts per fault vs classic alarms"]],
            "rows": [row("Faults detected", "detected") + [p(b["detected"])],
                     row("Exact segment named", "segment_exact") + ["n/a"],
                     row("Fault type correct (when found)", "type_correct_given_detected") + ["n/a"],
                     row("Alerts per fault", "alerts_per_fault", lambda x: f"{x:.2f}") + [f"{b['alarms_per_fault']:.1f}"],
                     row("Median time to detect", "median_delay_min", lambda x: f"{x:.0f} min") + [""],
                     row("Slow drift under 1 dB found", "slow_drift_under_1dB_detected") + [""],
                     ["Vibration found", p(v1["per_kind_detected"]["vibration"]), p(v2["per_kind_detected"]["vibration"]), ""],
                     row("False alerts per port-day", "false_alerts_per_day", lambda x: f"{x:.2f}") + [""],
                     row("  of which: one home dark, no dying gasp", "false_alerts_per_day_home_dark", lambda x: f"{x:.2f}") + [""],
                     row("ONT laser aging named as ONT, not fiber", "laser_aging_named_correctly") + [""],
                     row("Customer power-off named as such", "power_off_named_correctly") + [""]]}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--trials", type=int, default=60)
    n = ap.parse_args().trials
    os.makedirs(OUT, exist_ok=True)
    jobs = [(k, l, SEED0 + 1000 * ki + 100 * li + s, None) for ki, k in enumerate(EVENT_KINDS)
            for li, l in enumerate(LEVELS) for s in range(n)]
    jobs += [(None, None, SEED0 + 90_000 + s, None) for s in range(2 * n)]
    jobs += [(None, None, SEED0 + 95_000 + s, "laser_aging") for s in range(n)]
    jobs += [(None, None, SEED0 + 97_000 + s, "power_off") for s in range(n)]
    with Pool(os.cpu_count()) as p:
        rows = p.starmap(run_field, jobs, chunksize=4)
    df = pd.DataFrame(rows); df.to_csv(f"{OUT}/field_results.csv", index=False)
    ev = df[df.kind.isin(EVENT_KINDS)]; noise = df[df.kind == "noise"]
    rep = {"setting": FIELD, "trials_per_cell": n, "fiber_faults": len(ev)}
    for v in ("v1", "v2"):
        d = ev[ev[f"{v}_detected"] == True]
        rep[v] = {
            "detected": ev[f"{v}_detected"].mean(),
            "median_delay_min": float(ev[f"{v}_delay_min"].median()),
            "segment_exact": ev[f"{v}_seg_correct"].mean(),
            "segment_exact_given_detected": d[f"{v}_seg_correct"].mean(),
            "type_correct_given_detected": d[f"{v}_type_correct"].mean(),
            "alerts_per_fault": ev[f"{v}_alerts"].mean(),
            "false_alerts_per_day": noise[f"{v}_false"].mean(),
            "false_alerts_per_day_home_dark": noise[f"{v}_false_home_dark"].mean(),
            "ci95": {m: ci(ev[c].astype(float)) for m, c in [("detected", f"{v}_detected"), ("segment_exact", f"{v}_seg_correct")]},
            "per_kind_detected": ev.groupby("kind")[f"{v}_detected"].mean().round(3).to_dict(),
            "per_level_segment_exact": ev.groupby("level")[f"{v}_seg_correct"].mean().round(3).to_dict(),
            "loss_faults_under_1dB_detected": ev[ev.kind.isin(["step_dip", "slow_drift", "transient"]) & (ev.mag < 1)][f"{v}_detected"].mean(),
            "slow_drift_under_1dB_detected": ev[(ev.kind == "slow_drift") & (ev.mag < 1)][f"{v}_detected"].mean(),
        }
        for ok in ("laser_aging", "power_off"):
            o = df[df.kind == ok]
            rep[v][f"{ok}_misread_as_fiber"] = o[f"{v}_ont_misread_as_fiber"].mean()
            rep[v][f"{ok}_named_correctly"] = o[f"{v}_ont_named"].mean()
    rep["classic_3dB_alarm"] = {"detected": ev.base_detected.mean(), "alarms_per_fault": ev.base_alarms.mean()}
    rep = json.loads(json.dumps(rep, default=float))
    json.dump(rep, open(f"{OUT}/field_report.json", "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
