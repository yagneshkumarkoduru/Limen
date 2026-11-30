"""FaultBench: unsafe actuation rate vs availability under injected electrode faults.

Subject-independent (leave-one-subject-out) benchmark for sEMG intent
decoders with a reject option. Every method shares one classifier per fold
and differs only in when it grants actuation authority. The package holds:

- ``data``: loaders for NinaPro DB5, GRABMyo and the UCI 5-subject set.
- ``features``: windowing, classifier features and label-free signal-quality
  statistics.
- ``faults``: the electrode fault injector (dropout, flatline, saturation,
  motion artifact bursts, gain drift) with three severity levels.
- ``cache``: per-subject feature cache (clean, augmentation, test faults).
- ``model``: the from-scratch MLP classifier (PyTorch tensors) with a
  channel-mask input and few-shot fine-tuning.
- ``methods``: baselines (plain, softmax threshold, conformal sets, gated
  temporal voting) and the Limen fault-aware envelope.
- ``metrics``: risk-coverage curves, AURC, unsafe rate at fixed
  availability, halt latency and false halts.
- ``runner``: the LOSO driver.
"""
