# Limen Evidence Record

Maintained by: Koduru Yagnesh Kumar
Updated: 2026-12-21
Status: software simulation and offline replay of public datasets. No hardware runs.

This file documents every number used in project descriptions and README
claims. No claim appears in public without a source entry here.

---

## 1. Python Benchmark Results (seed 20260722)

Run date: 2026-08-22 (original simulation run from backup archive)
Re-run: 2026-12-01 from a clean clone at commit beda189, `python -m limen`;
accuracy, false-activation rate and envelope-event counts reproduce exactly.
Committed artifact: `results/synthetic_benchmark_seed20260722.json` (seed,
configuration, environment, command and commit inside; latency fields are
workstation timings from the re-run and differ from the archived ones).
Environment: Python 3.11.15, numpy 2.2.6, scipy 1.15.3, scikit-learn 1.6.1
Dataset: limen-synthetic-emg-imu (deterministic in-repo generator, seeded)
Signal: EMG 1000 Hz x 8 channels, IMU 100 Hz, window 200 ms, stride 20 ms

### 1a. Clean condition

| Model | Eval windows | Accuracy | False activation rate | Rejection rate |
|---|---|---|---|---|
| classical-lda | 4365 | 1.0000 | 0.0000 | 0.0000 |
| temporal-lda-smoothing | 4365 | 1.0000 | 0.0000 | 0.0000 |

Envelope events (clean): 4365 nominal, 0 degraded, 0 safe_halt
End-to-end latency (classical-lda, clean): p50 0.3242 ms, p95 0.82 ms, p99 1.1774 ms, max 3.1236 ms

### 1b. Fault-injected condition

| Model | Eval windows | Accuracy | Rejection rate | Safe-halt events |
|---|---|---|---|---|
| classical-lda | 4365 | 0.9883 | 0.0708 | 287 |
| temporal-lda-smoothing | 4365 | 0.9885 | 0.0779 | 287 |

Fault schedule: channel 1 dropout at 3.0 s, motion artifact at 4.5 s
(amplitude 8x nominal), burst duration 250 ms.

The envelope enters SAFE_HALT on the injected degradation. This is a synthetic
mechanism check (clean accuracy 1.0000 on separable synthetic data), not evidence of
real-world safety; the real-data evaluation is section 7b.

### Interpretation limits

- These numbers use synthetic data where class separability is higher than
  real surface EMG. They demonstrate the envelope mechanism, not real-world
  accuracy.
- Latency is measured on a development workstation, not an embedded target.
- Zero-phase filtfilt is used for offline replay; a causal filter adds delay.
- Torque and velocity values are simulated actuator abstractions.

---

## 2. Safety Envelope Tests (Python)

Location: tests/test_safety_envelope.py
Result: 6/6 pass

| Test | What it proves |
|---|---|
| test_full_confidence_clean_signal_stays_nominal | C_eff >= T_high -> NOMINAL state, positive commands |
| test_electrode_dropout_triggers_persistent_safe_halt | Dropout -> DEGRADED then SAFE_HALT after persistence_windows |
| test_degraded_confidence_damps_output | T_low <= C_eff < T_high -> DEGRADED, scaled torque and velocity |
| test_supervisor_vetoes_beyond_hard_bounds | Hard supervisor clips over-limit commands regardless of confidence |
| test_unknown_intent_fails_safe | Unknown intent class -> SAFE_HALT immediately |
| test_recovery_requires_high_confidence | SAFE_HALT -> DEGRADED at mid-band, NOMINAL requires C_eff >= T_high |

---

## 3. Scheduler Tests (Python)

Location: tests/test_scheduler.py
Result: 4/4 pass

| Test | What it proves |
|---|---|
| test_safety_ticks_are_continuous_without_inference_events | 21 safety ticks in 20 ms, 0 inference events when no signal |
| test_meaningful_signal_activates_one_due_inference_cycle | Meaningful event triggers exactly one inference cycle |
| test_same_timestamp_signal_consumed_before_inference | Event ordering: safety tick -> inference -> telemetry at same timestamp |
| test_scheduler_is_deterministic_and_rejects_unordered_input | Identical inputs produce identical outputs; out-of-order input raises ValueError |

---

## 4. Profile Compiler Tests (Python)

Location: tests/test_profile_compiler.py
Result: 5/5 pass

| Test | What it proves |
|---|---|
| test_example_profile_validates | Reference profile parses and validates correctly |
| test_unknown_fields_are_rejected | Strict schema rejects extra fields |
| test_missing_sensor_fault_path_is_rejected | All sensors must have a fault path |
| test_invalid_position_type_is_reported_as_profile_error | Type errors produce ProfileValidationError |
| test_target_generation_is_deterministic | Same profile always produces same 4 artifacts |

Profile limits correctly propagated:
- Firmware header contains: `LIMEN_PROFILE_MAX_TORQUE_NM (25.000000F)`
- RTL parameters contain: `LIMEN_ASSISTIVE_CONTROLLER_V0_MAX_TORQUE_MNM = 25000`

---

## 5. Capability Negotiation Tests (Python)

Location: tests/test_capability_negotiation.py
Result: 5/5 pass

| Test | What it proves |
|---|---|
| test_signed_manifest_is_accepted | Valid signed manifest with matching policy -> accepted with agreed limits |
| test_tampering_is_refused_before_capability_checks | HMAC tamper detection fires before any capability check |
| test_missing_command_and_sensor_are_refused_explicitly | Refusal reasons are explicit and enumerated |
| test_over_limit_device_is_refused | Device exceeding safety ceiling is refused even if it has required capabilities |
| test_negotiation_reasons_are_stable | Same input always produces same reasons (deterministic refusal) |

---

## 6. Firmware Conformance (C)

Location: firmware/tests/test_conformance.c + golden_conformance.h
Result (from backup archive): 30/30 checks pass
Re-run: 2026-12-01 from a clean clone at commit beda189 (CMake + Ninja,
MinGW GCC 6.3.0, Windows host): 30/30 checks pass, model CRC OK.
Committed artifact: `results/firmware_conformance.json` (command, compiler,
commit, date, golden-vector hash and console output).
Scope: the C firmware is checked against the committed golden vectors in
`firmware/tests/golden_conformance.h`. Those vectors were generated by the
Python fixed-point reference exporter (`limen_sim.model_export`), which is
not part of this repository, so the vectors themselves cannot be
regenerated here.
Model CRC32: 0x5D9CA66A (verified at runtime before running vectors)

| Suite | Vectors | Result |
|---|---|---|
| Single window (golden_single) | 18 | PASS |
| Sequence (golden_sequence, stateful supervisor) | 9 | PASS |
| Trace ring buffer wrap and CRC8 validation | 3 | PASS |

The C fixed-point pipeline (features -> SQG -> inference -> supervisor) matches
the committed golden vectors on 18 independent windows and 9 stateful sequence
windows. Because the exporter that produced the vectors is not in this repository,
this shows agreement with those vectors, not a regenerable end-to-end parity test.

---

## 7. Real-Dataset Results (UCI sEMG Basic Hand Movements, Database 1)

Run date: 2026-11-14
Dataset: UCI sEMG for Basic Hand Movements, Database 1 (5 subjects, 6
gestures, 30 trials each; CC BY 4.0, DOI 10.24432/C5TK53). Dataset files
are not redistributed in this repository; download from the UCI ML
Repository and place under data/.

Pipeline: src/limen/datasets_real.py
Runner: experiments/run_real_semg_benchmark.py
Full reports: results/real_semg_summary.json, results/real_semg_loso.json,
results/real_semg_within_subject.json

### Leave-one-subject-out (5 folds, accuracy mean +/- std)

| Model | Clean | Fault-injected |
|---|---|---|
| lda-time | 0.2752 +/- 0.0845 | 0.2379 +/- 0.0384 |
| lda-rich | 0.2815 +/- 0.0881 | 0.2280 +/- 0.0373 |
| rf-rich | 0.2644 +/- 0.0986 | 0.2346 +/- 0.0440 |

### Within-subject, trial-disjoint (selected by train-only CV: rf-rich)

| Model | Clean | Fault-injected |
|---|---|---|
| rf-rich | 0.7797 | 0.5037 |

### Domain-adversarial training attempt (DANN + CORAL + per-subject BN)

Run date: 2026-11-14. Runner: experiments/run_dann_loso.py. Artifact:
results/real_semg_loso_dann.json. 60 epochs, seed 20261011, torch 2.15.0 CPU.

A three-stage domain-adaptation stack (CORAL covariance pre-alignment,
domain-adversarial neural network with gradient reversal, per-subject
batch-norm recalibration from unlabeled calibration windows) was trained
under the same strict LOSO protocol (held-out subject test windows never
influence alignment, adversarial training, or BN statistics).

| Subject | DANN LOSO accuracy |
|---|---|
| female_1 | 0.1384 |
| female_2 | 0.3432 |
| female_3 | 0.2999 |
| male_1 | 0.2854 |
| male_2 | 0.2266 |
| **Aggregate** | **0.2587 +/- 0.0708** |

Result: statistically identical to the feature-pipeline LOSO baseline
(0.26-0.28). The domain-adaptation stack did NOT close the cross-subject
gap on this dataset. This is a genuine negative result: the cross-subject
variance in 2-channel sEMG from 5 subjects is not removed by second-order
covariance alignment or adversarial feature learning at this scale. Closing
the gap requires either more subjects, more channels, or a fundamentally
different representation - documented as an open research problem.

### Interpretation limits

- Cross-subject generalization (LOSO) is near chance level for all models
  (6 classes; chance = 0.1667). This is the honest headline: the safety
  envelope mechanism works, but the underlying classifier does not
  generalize across subjects on this dataset.
- Within-subject performance is substantially higher, consistent with
  published sEMG literature on small subject pools.
- These results measure classification accuracy only; they are not timing,
  power, or hardware results.

---

## 7b. FaultBench and the few-shot calibration curve (NinaPro DB5, GRABMyo, Hyser PR, UCI DB1)

### 7b.1 DB5 FaultBench, masked MLP (PARTIAL, MEASURED)

Artifact: `results/faultbench_db5_partial.json` (aggregated with
`experiments/faultbench_partial.py` from the fold files of a local CPU run
started 2026-12-01 at commit 05a1cfe; the run was stopped when compute moved
to AWS). 25 of 30 folds (seeds 0 and 1 complete, seed 2 has 5 of 10
subjects); the method summary uses the two complete seeds only.
NinaPro DB5 exercise 2, 18 classes (17 movements + rest), leave-one-subject-out,
test repetition 6, 250 ms windows every 100 ms, classifier = masked MLP on
6 features per channel, k = calibration repetitions of the new person.

| k | Clean test accuracy (all 25 folds) | Same, complete seeds 0-1 |
|---|---|---|
| 0 | 0.410 | 0.410 |
| 1 | 0.551 | 0.550 |
| 5 | 0.638 | 0.636 |

### 7b.2 Calibration curve with a cross-subject encoder (MEASURED, complete)

Code: `src/limen/faultbench/richfeat.py` (multi-scale causal features: the 250 ms decision window plus the
last 1 s, 14 features per channel and scale), `encoder.py` (MLP encoder pretrained across subjects with
per-subject normalization, gain / channel-mask / armband-rotation augmentation; calibration by
re-normalization, prototypes, fine-tuning, a product of experts with a within-subject shrinkage LDA, or an
LDA on the embedding; within-subject baselines: the same MLP from scratch and a shrinkage LDA on the same k
repetitions), `calib_curve.py` (nested LOSO: per outer fold, every setting is chosen per k on pseudo-target
TRAINING subjects only; the held-out person's test repetitions are read once per k and method). Tests:
`tests/test_calib_curve.py`.

Protocol notes: zero-shot is reported strict (global-normalization encoder, no data from the person) and
label-free (the person's repetitions 1-5 without labels, used only for standardization). After the first
pilot fold the candidate set was extended with the LDA product-of-experts and embedding-LDA candidates
because the INNER scores showed the within-subject LDA competitive; pilot folds are not reported. GRABMyo:
pretraining on sessions 1-3 of the training subjects, calibration and test on session 1, sessions 2 and 3
are cross-day tests. Hyser PR: 64 of 256 channels, dynamic 1 s trials, 4 calibration repetitions (k = 5
equals k = 4), day 2 is the cross-day test.

Window accuracy on the new user's held-out repetitions, same day (mean +/- std over seeds; in brackets the
share of subjects at or above 80%):

| Dataset (classes, seeds) | zero-shot strict / label-free | k = 1 | k = 2 | k = 3 | k = 5 (Hyser k = 4) | within-subject LDA at k = 5 (4) | smallest k reaching 80% |
|---|---|---|---|---|---|---|---|
| NinaPro DB5 (18, 5) `results/calib_curve_db5.json` | 0.507 / 0.540 | 0.600 (0.00) | 0.687 (0.00) | 0.733 (0.00) | 0.777 +/- 0.003 (0.20) | 0.747 | none |
| GRABMyo (17, 3) `results/calib_curve_grabmyo.json` | 0.678 / 0.762 | 0.831 (0.70) | 0.871 (0.86) | 0.902 (0.88) | 0.933 +/- 0.001 (0.88) | 0.931 | 1 |
| Hyser PR (34, 3) `results/calib_curve_hyser.json` | 0.395 / 0.474 | 0.642 (0.00) | 0.785 (0.60) | 0.845 (0.75) | 0.895 +/- 0.000 (0.95) | 0.889 | 3 |
| UCI DB1 (6, 5) `results/calib_curve_uci.json` | 0.303 / 0.329 | 0.636 (0.20) | 0.737 (0.40) | 0.776 (0.40) | 0.796 +/- 0.004 (0.40) | 0.799 | none |

- Owner target "at least 80% on people the model was not trained on": met on GRABMyo with one calibration
  repetition (0.831) and on Hyser with three (0.845); NOT met on DB5 (0.777 at k = 5) or UCI (0.796); never
  met at zero calibration on any dataset (best: GRABMyo label-free 0.762).
- Calibration repetitions to reach 80% mean accuracy (X-factor check, 2026-12-21): GRABMyo 1 for the
  calibrated encoder vs 2 for the within-subject LDA (0.797 at k = 1; 70% vs 51% of subjects at or above
  80% at k = 1); Hyser 3 for both; DB5 and UCI never. One repetition saved on one dataset: a small advantage.
  The larger calibration-cost advantage is on the safety side, under faults (CertGuard EVIDENCE E31).
- Gain over the stronger within-subject baseline (always the LDA): DB5 +3.0 to +4.8 points for k = 1-5
  (10/10 subjects at k >= 2); GRABMyo +3.4 at k = 1 but only +0.2 to +0.6 for k >= 2; Hyser +0.7 to +1.8;
  UCI -3.1 to +0.1 (no gain).
- NEGATIVE (ablation, `results/calib_curve_{db5,hyser,uci}_no_lda.json`, grid `no_lda`, 3 / 3 / 2 seeds):
  without the two LDA-based calibration candidates the encoder loses to the within-subject LDA for
  k >= 3 on DB5 (0.723 vs 0.747 at k = 5) and for k >= 2 on Hyser (0.832 vs 0.888 at k = 4) and UCI. The
  encoder's edge at k >= 2 therefore comes from combining it with a within-subject LDA, not from the
  encoder alone.
- NEGATIVE (cross-day): calibration on day 1 does not carry to Hyser day 2 (0.385 at k = 4, below the
  label-free zero-shot on day 2, 0.498). On GRABMyo days 2 and 3 the calibrated encoder reaches 0.858 /
  0.823 at k = 5, and a within-subject MLP re-normalized with that day's unlabeled repetitions does better
  (0.871 / 0.839).
- Context only (different class sets and windows, not a like-for-like comparison): EMGBench (Yang et al.,
  NeurIPS 2024 D&B) reports DB5 LOSO 41.3% (raw input; 42.1% best model) on 10 gestures with 250 ms windows
  and 48.4% / 69.7% after fine-tuning on 5% / 20% of the new subject's data; Hyser LOSO 61.8% (best model,
  10 gestures, 256 channels). Our DB5 numbers are on 18 classes, Hyser on 34 classes and 64 channels.

### 7b.3 FaultBench with the calibrated encoder (MEASURED, DB5, 3 seeds)

Runs 20261202-110941 (`results/faultbench_db5_encoder_k5.json`), 20261202-115053
(`..._ablations.json`) and 20261202-120847 (`..._xpred.json`); thresholds from calibration subjects calibrated
like the test subject. Clean accuracy 0.422 (k = 0) / 0.765 (k = 5). All-fault AURC (15 conditions):

| Method | k = 0 | k = 5 |
|---|---|---|
| MSP / LAC / APS | 0.578 / 0.559 / 0.566 | 0.525 / 0.525 / 0.525 |
| gate + vote (Shinde et al. 2026) | 0.599 | 0.572 |
| Limen v2 (fault-aware envelope) | 0.489 | 0.303 |
| Limen v2 without detector / without routing | 0.569 / 0.582 | 0.538 / 0.549 |
| Limen v2 + cross-channel consensus detector (xpred) | 0.540 | 0.373 |

- All of Limen v2's fault gain comes from the per-channel detector and routing, whose ideas are prior art
  (Huang et al. 2010; Zhang and Huang 2015; Fraser et al. 2014; ModDrop); see `methods.py` and section 8.
- NEGATIVE: the cross-channel consensus detector is worse than Limen v2 on every fault family, including gain
  drift. Own-baseline deviation (0.497), rail masking (0.498), a dispersion gate (0.499) and fast halt
  (0.530) also hurt at k = 0.
- `results/faultbench_db5_encoder_k5_insample_cal.json` (run 20261202-105851) is SUPERSEDED: thresholds were
  chosen on in-sample calibration windows (cal accuracy 0.94 vs test 0.77), cutting deployed availability.
- The GRABMyo safety run (`cloud/entry_safety_grabmyo.sh`) was never launched. Not established.

### 7b.4 AWS spend (MODEL, from the run ledger)

`tools/spend_from_ledger.py` over `research/ledger/` (price at launch, start to first terminal event;
`results/spend_ledger.json`): 23 instances, 35.9 instance-hours, about **USD 26.5**. The largest item is the
Hyser run 20261202-122819 (c7a.8xlarge on-demand at the 1.64 USD/h list price, 10 h until the hard stop,
about USD 16.4); the GPU calibration shards cost about USD 9; the CPU attempt 20261202-061259 about USD 0.8
(stopped after 95 minutes without a fold). Run prefixes without a launch record (refused requests) cost
nothing. Nothing is running.

### 7b.5 Joint paper

The FaultBench results with the CertGuard selector and online controllers are written up with this
repository's decoder results in the CertGuard repository, `paper/main.tex` (branch
`research/certguard-faultbench`).

## 8. Contribution and prior art

| Component | Status | Prior art |
|---|---|---|
| Confidence x reliability envelope with tiers and hard supervisor | not novel | Scheme et al. 2013; Robertson et al. 2019; Simon et al. 2011 |
| Fault detector + routing (Limen v2) | borrowed ideas, own implementation | Huang et al. 2010; Zhang and Huang 2015; Fraser et al. 2014; ModDrop 2016; closest recent QA-CMIF 2026 (sEMG + inertial) |
| Cross-subject encoder with k-shot calibration | not novel (transfer / few-shot learning; Cote-Allard et al. 2019, FS-HGR 2021) | edge over within-subject LDA rests on LDA candidates (7b.2) |
| FaultBench (LOSO unsafe actuation vs availability under 8 fault families) | own benchmark, the most defensible element | fault injection in Huang 2010, Zhang and Huang 2015, McCool 2014 |
| Profile compiler, eventized scheduler, fixed-point C and RTL mirrors | engineering | |

## 9. What is NOT yet demonstrated

- Embedded timing on any MCU hardware (Cortex-M class or otherwise)
- Physical actuator trials (real motor or joint)
- Power measurement on target silicon
- RTL synthesis, timing closure, or FPGA floorplan
- Any human participant involvement

Do not claim embedded timing, power, or physical system results without
adding them to this file with a hardware run ID and measurement context.
