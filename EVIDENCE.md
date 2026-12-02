# Limen Evidence Record

Maintained by: Koduru Yagnesh Kumar
Updated: 2026-09-12
Status: Software simulation stage. No hardware runs yet.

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

SAFE_HALT events confirm the envelope correctly detects and responds to
injected degradation. Research gate status: PASS.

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

The C fixed-point pipeline (features -> SQG -> inference -> supervisor) reproduces
the Python simulation output exactly on 18 independent windows and 9 stateful
sequence windows. This confirms behavioral parity between the Python reference
and the C firmware implementation.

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

## 7b. FaultBench and the few-shot calibration curve (NinaPro DB5, GRABMyo)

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

### 7b.2 Calibration curve with a cross-subject encoder (IN PROGRESS)

Code: `src/limen/faultbench/richfeat.py` (multi-scale causal features: the
250 ms decision window plus the last 1 s of signal, 14 features per channel
and scale), `encoder.py` (MLP encoder pretrained across subjects with
per-subject normalization, gain / channel-mask / armband-rotation
augmentation; calibration by re-normalization, prototypes, fine-tuning, a
product of experts with a within-subject shrinkage LDA, or an LDA on the
embedding; within-subject baselines: the same MLP from scratch and a
shrinkage LDA on the same k repetitions), `calib_curve.py` (nested LOSO:
per outer fold, calibration settings and baseline settings are chosen per k
on pseudo-target TRAINING subjects only; the held-out person's test
repetitions are read once per k and method), `calib_features.py`.
Tests: `tests/test_calib_curve.py` (causality of the features, nested-protocol
read count, FaultBench encoder path end to end).

Protocol notes:
- Zero-shot is reported two ways: strict (global-normalization encoder, no
  data from the person) and label-free (repetitions 1-5 of the person,
  without labels, used only for feature standardization).
- After the first pilot fold (DB5 s1, seed 0) the candidate set was extended
  with the LDA product-of-experts and embedding-LDA candidates, because the
  INNER (training-subject) scores showed the within-subject LDA competitive
  at k >= 3 (also seen in the GRABMyo pilot fold's inner scores). Candidates
  are still chosen per fold by inner validation only. Pilot fold results are
  not part of the reported numbers; every reported fold was recomputed at
  commit 43c9277 or later with the same fold code.
- GRABMyo: pretraining uses sessions 1-3 of the training subjects; the
  person is calibrated with session-1 repetitions and scored on session-1
  repetitions 6-7 (within day) and on sessions 2 and 3 (cross-day).

AWS runs (us-east-1; spot prices from `describe-spot-price-history` at
launch, on-demand g4dn.xlarge 0.526 USD/h list price):

| Run ID | Purpose | Instance | Price/h | Outcome |
|---|---|---|---|---|
| 20261202-051917-limen-calib | pilot: features DB5 + GRABMyo sessions 1-3 | g4dn.xlarge spot | 0.2031 | features built and synced (DB5 3-5 s per subject, GRABMyo 32-38 s per subject-session with 4 workers); spot interruption before the fold timing |
| 20261202-054920-limen-calib | pilot 2: fold timing | g4dn.xlarge on-demand | 0.526 | DB5 fold 362 s, GRABMyo fold 588 s (T4, 13 candidates) |
| 20261202-060739-limen-calib | DB5 batch, 10 subjects x 5 seeds | g4dn.xlarge on-demand | 0.526 | running (about 4.2 min per fold, 3 processes) |
| 20261202-060948-limen-calib | GRABMyo seed 0 on CPU | c7a.8xlarge spot | 0.5266 | failed at setup: pip could not replace Debian typing_extensions (fixed with a venv, e46c7f2) |
| 20261202-061259-limen-calib | GRABMyo seed 0 on CPU | c7a.8xlarge spot | 0.5266 | stopped after 95 min with no fold (BLAS oversubscription likely; thread caps added); replaced by a GPU shard |
| 20261202-072307-limen-calib | GRABMyo seed 1 | g4dn.xlarge spot | 0.2021 | spot-interrupted one minute after boot |
| 20261202-072334-limen-calib | GRABMyo seed 2 | g4dn.xlarge spot | 0.2021 | running (about 7.4 min per fold, 3 processes) |
| 20261202-073456-limen-calib | GRABMyo seed 1 | g4dn.xlarge spot | 0.2021 | running |
| 20261202-074731-limen-calib | GRABMyo seed 0 | g4dn.xlarge spot | 0.2021 | running |

Estimated spend for these runs: about 7 USD (pilots 0.26, DB5 batch about
2.0, CPU attempts 0.87, GRABMyo GPU shards about 3.6). Actual spend and the
curve numbers are added when the runs end. GPU spot capacity in the default
subnet was repeatedly unavailable and the account's on-demand G-instance
vCPU quota (64) was full, which forced the CPU attempt.

Remaining: aggregate the folds into `results/calib_curve_db5.json` and
`results/calib_curve_grabmyo.json`, pick k (smallest k reaching 80%, else
k = 5), then the FaultBench safety re-run with the calibrated encoder
(`cloud/entry_safety_<dataset>.sh`, Limen gate and CertGuard rows in one run).

---

## 8. What is NOT yet demonstrated

- Embedded timing on any MCU hardware (Cortex-M class or otherwise)
- Physical actuator trials (real motor or joint)
- Power measurement on target silicon
- RTL synthesis, timing closure, or FPGA floorplan
- Any human participant involvement

Do not claim embedded timing, power, or physical system results without
adding them to this file with a hardware run ID and measurement context.
