# SenseNet: limitations (for slide 5)

> Written on 6 Dec for the clean lab test. The current numbers (field-like test, real ARNO data) are in README.md and on the Performance page of the site.

All numbers come from `results/` and `results_hard/` (100 seeded trials per cell, synthetic data).

## Where it performs worst

1. **Slow drift on small events (water ingress, aging).** With 0.15 dB noise and 0.3 to 1 dB losses
   building over 3 to 8 hours, only 40% are found and 8.7% are put on the exact segment
   (`results_hard`). A loss that grows by a few hundredths of a dB per hour looks like temperature
   drift, which SenseNet deliberately ignores. Partly fundamental; longer baselines or a
   temperature reference from the OLT could help.
2. **Slow drift on the feeder.** Even at 1 to 4 dB, feeder-level drift is on the right segment 89% of
   the time (vs 99 to 100% for other events). When every ONT drifts together, part of the change is
   absorbed by the common-mode (temperature) estimate. Fundamental trade-off of common-mode removal.
3. **Telling vibration from a transient on a single drop.** Detection is 100%, but the type is right
   only 55% of the time (30% in the hard setting): one ONT gives no cross-ONT agreement to separate
   "shaking" from "short dip". Fixable in part with a richer feature set or faster sampling.
4. **Typing small steps.** In the hard setting, small bends are found 100% of the time but typed
   correctly 60%; with noise close to the event size, a sharp step can look like a ramp.
5. **Sampling every 300 s.** Still detects 0.3 dB steps at least 90% of the time, but the median time to
   detect grows from 2.6 min (60 s) to 12.3 min, and vibration shorter than a few samples is invisible.

## General limits

- **Synthetic data only.** Noise (0.08 dB, white Gaussian), 0.1 dB quantization and -20 dBm Rx level are
  assumptions from typical DDM specs (SFF-8472), not measurements. Real telemetry has missing polls,
  ONT reboots, laser aging and non-Gaussian noise, so real-world results will be lower. The 0.2 dB
  detection limit in particular reflects the idealised noise model.
- **Some tuning saw evaluation-like data.** Detector thresholds were tuned on noise-only seeds
  100-119, which are separate from the evaluation seeds (10 000+). Some classification thresholds were
  adjusted while looking at a 10-trial quick run that overlaps the first 10 seeds of the full run.
- **Coarse, level-based sensing.** OMCI/DDM is polled every few seconds to minutes; SenseNet sees level
  changes and slow disturbances, not the acoustic signals that DAS / Phi-OTDR captures. It is a
  screening layer that tells operators where a DAS unit is worth deploying, not a replacement.
- **Segment, not metre.** Localization is to feeder / branch / drop. A feeder fault and a first-splitter
  fault affect the same ONTs and cannot be told apart.
- **Confounders.** A single-ONT change can be ONT-side (laser aging, dirty connector, customer unplugging
  the ONT). Drop alerts therefore carry lower confidence (at most 0.8).
- **Next step:** replay real OLT/ONT telemetry from a pilot port (the CSV/ReplaySource path in the build
  plan) and validate localization on labelled faults, e.g. the Fraunhofer HHI OLT-OTDR dataset.
