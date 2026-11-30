# Contributing to Limen

Thank you for your interest in contributing. Limen has a Python reference implementation, a profile compiler and a fixed-point C firmware port that must stay bit-exact with the Python reference.

Issues and pull requests are welcome: bug fixes, reproducibility reports,
new baselines, documentation and accessibility improvements.

## Development setup

```bash
git clone https://github.com/yagneshkumarkoduru/Limen.git
cd Limen
python -m venv .venv
source .venv/bin/activate        # Windows: .\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

Python 3.11 or newer is required. For the firmware you also need CMake,
Ninja and `gcc`.

## Running the tests

```bash
python -m pytest tests/ -v
```

If you change the safety envelope, the profile compiler or the firmware,
rebuild the host conformance test and confirm bit-exact agreement with the
Python reference:

```bash
cmake -S firmware -B firmware/build-host -G Ninja -DCMAKE_C_COMPILER=gcc
cmake --build firmware/build-host
./firmware/build-host/limen_conformance       # Windows: .\firmware\build-host\limen_conformance.exe
```

## Regenerating results

```bash
python -m limen --out out/
python -m limen.profile compile examples/controller_v0.json --out out/profile
```

The benchmark writes `out/benchmark_report.json` and `out/benchmark_report.md`.
Results that back a claim belong under `results/`, and the claim belongs in
[EVIDENCE.md](EVIDENCE.md).

## Evidence rules

These rules apply to every number in the README, [EVIDENCE.md](EVIDENCE.md), docs, figures
and paper drafts. A pull request that adds or changes a number without them
will not be merged.

1. **Committed artifact.** The number must come from a file committed to the
   repository (JSON, CSV or log under `results/`), written by a committed script.
   Do not type numbers into docs by hand; regenerate them.
2. **Seed, command and environment.** Record the seed(s), the exact command
   line and the environment (OS, language and key package versions, CPU, GPU,
   board or toolchain) in the artifact or right next to it.
3. **One evidence label.** Label each result as exactly one of:

| Label | Use it when the number comes from |
| --- | --- |
| **measured** | a run on real data, real hardware, a GPU, a QPU or open-source CAD tools |
| **simulation** | a physics, cycle or cost model; not hardware |
| **model** | an analytical, op-count or synthesis estimate |
| **synthetic** | synthetic benchmark data or synthetic streams |

4. **Keep negative results.** If a change makes a number worse, or shows a
   claim does not hold, report it and update the docs. Add the new artifact
   next to the old one instead of deleting history.
5. **Report spread.** When several seeds or runs exist, report mean and
   spread, and say how many runs.
6. **No private data.** Artifacts must not contain secrets, tokens, absolute
   local paths (such as `C:\Users\...` or `/home/...`) or personal data.

## Style

- Python: PEP 8, type hints on new functions, docstrings on public functions.
- C firmware: keep to the fixed-point Q8 and permille arithmetic used by the
  existing code, and keep the golden-vector conformance test passing.
- Constants are defined once in the profile and compiled out, not repeated in
  firmware headers or RTL.
- Match the style of the file you are editing.

## Accessibility (docs and figures)

Follow [ACCESSIBILITY.md](https://github.com/yagneshkumarkoduru/.github/blob/main/ACCESSIBILITY.md). In short:

- every image in Markdown gets alt text that states what the figure shows and
  its main takeaway, not just its title;
- plots use a colour-blind-safe palette and never carry information by colour
  alone (also vary line style, marker or direct labels);
- figure text, including ticks and legends, stays readable (about 10 pt or
  more at display size);
- numbers go in Markdown tables rather than images of tables where possible;
- headings stay hierarchical (one `#` title, then `##`, `###`).

## Proposing changes

1. For anything larger than a typo or small fix, open an issue first (bug
   report, feature request or reproducibility report) so the approach can be
   agreed before you spend time on it.
2. Fork the repository and create a branch from `main`
   (for example `fix/short-description` or `exp/short-description`).
3. Keep each pull request focused on one change. Use clear commit messages in
   the imperative mood ("Add seed sweep for ...").
4. Run the tests above and make sure CI passes.
5. Open the pull request and fill in the template, including the evidence
   table for any number you add or change.
6. Be patient: this is a one-person project and review is best effort.

## Code of Conduct and security

Everyone taking part is expected to follow the
[Code of Conduct](CODE_OF_CONDUCT.md). Report security problems privately as
described in [SECURITY.md](SECURITY.md), never in a public issue.

## License

By contributing you agree that your contribution is licensed under the
Apache License 2.0 that covers this repository (see [LICENSE](LICENSE)).
