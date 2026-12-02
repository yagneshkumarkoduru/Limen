"""FaultBench method list with every ablation: Limen (default_methods, including the Limen v2 ablations)
plus every CertGuard row and ablation. Needs the CertGuard ``src`` on sys.path (run through CertGuard's
``experiments/run_faultbench.py``)."""

from __future__ import annotations


def methods() -> list:
    from certguard.faultbench import certguard_methods

    from limen.faultbench.methods import default_methods

    return default_methods() + certguard_methods()
