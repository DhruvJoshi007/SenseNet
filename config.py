"""All tunable numbers for SenseNet live here (one place to change them).

Values marked ASSUMPTION are typical figures for GPON/XGS-PON ONT digital
diagnostics (SFF-8472 / OMCI), not measurements from a real network.
"""
from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Config:
    # --- PON topology: OLT port -> feeder -> 1:N splitter -> branches -> 1:M splitter -> drops -> ONTs
    n_branches: int = 4
    onts_per_branch: int = 8

    # --- Telemetry / simulation
    duration_h: float = 24.0
    sample_interval_s: int = 60          # OMCI/DDM polling period
    noise_std_db: float = 0.08           # ASSUMPTION: Rx power reading noise
    quant_step_db: float = 0.1           # ASSUMPTION: DDM reporting resolution
    base_rx_dbm: float = -20.0           # ASSUMPTION: typical GPON Rx level
    ont_offset_std_db: float = 0.8       # per-ONT static offset (different drop lengths, splices)
    tempdrift_amp_db: float = 0.2        # common-mode daily temperature swing
    tempdrift_period_h: float = 24.0
    los_floor_dbm: float = -40.0         # reading reported on loss of signal
    seed: int = 0
    event_mag_min_db: float = 1.0        # random events in evaluation draw their loss from this range
    event_mag_max_db: float = 4.0

    # --- Detector (detect.py)
    warmup_h: float = 4.0                # quiet reference period for the noise scale (no alarms before)
    baseline_window_h: float = 1.0       # rolling baseline window (short = less lag behind temperature)
    baseline_update_s: int = 300         # how often the rolling median is recomputed
    cm_window_h: float = 3.0             # smoothing window of the common-mode (temperature) estimate
    cusum_k: float = 0.75               # tuned on noise-only seeds 100-119 (not the evaluation seeds)
    cusum_h: float = 8.0
    cusum_cap_factor: float = 1.5        # clamp CUSUM at cap*h so alarms clear soon after recovery
    wobble_guard: bool = True            # gate level alarms by the warm-up envelope when warm-up noise is slow/correlated
    var_window: int = 10                 # samples in the short variance window (vibration)
    var_ratio_thresh: float = 6.0
    min_sigma_db: float = 0.05           # floor on the per-ONT noise scale

    # --- Localization (localize.py)
    loc_window: int = 10                 # samples per sliding window
    loc_min_hits: int = 3                # flagged samples in the window to count an ONT as anomalous
    frac_thresh: float = 0.8             # fraction of descendants needed to blame a parent segment
    merge_gap_min: float = 30.0          # windows with the same segment closer than this merge
    escalation_grace_min: float = 30.0   # child alerts this close before a parent alert fold into it
    min_drop_windows: int = 3            # a single-ONT alert must persist this many windows

    # --- Classification (classify.py)
    step_persist_min: float = 30.0
    transient_recover_min: float = 60.0
    drift_rise_min: float = 60.0

    # --- Baseline per-ONT threshold alarm (baseline.py)
    baseline_drop_db: float = 3.0

    # --- Ablation switches (ablation.py); all True = full SenseNet
    use_common_mode: bool = True
    use_baseline_freeze: bool = True
    use_topology: bool = True
    use_cusum: bool = True               # False -> plain |z| > zscore_thresh
    zscore_thresh: float = 4.0

    @property
    def n_onts(self) -> int:
        return self.n_branches * self.onts_per_branch

    @property
    def n_samples(self) -> int:
        return int(self.duration_h * 3600 // self.sample_interval_s)

    def samples(self, minutes: float) -> int:
        """Convert a duration in minutes to a whole number of samples (at least 1)."""
        return max(1, int(round(minutes * 60 / self.sample_interval_s)))

    def with_(self, **kw) -> "Config":
        return replace(self, **kw)
