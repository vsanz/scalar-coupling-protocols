# Scalar coupling protocols — numerical experiments

Simulations and figure generation for scalar coupling protocols in oscillator
networks. All values are generated from fixed seeds.

## Scientific scope

The code classifies scalar coupling protocols by their behavior under the
exposure clock `S(t) = integral K(t) dt`:

1. invariant deterministic quantities;
2. reciprocal-schedule responses weighted by `1/K`;
3. mechanisms outside scalar time reparametrization.

It tests deterministic clock equivalence, the reciprocal response kernel,
stochastic mode covariance and bounded optimal scheduling, collective-phase
estimability, and winding sectors on periodic rings.

## Repository layout

- `simulate_revision.py`: all principal simulations and figure generation.
- `validate_convergence.py`: independent numerical convergence checks.
- `figures/`: PDF and PNG versions of all six figures.
- `data/numerical_summary.json`: machine-readable results.
- `data/convergence_summary.json`: convergence report.
- `.vscode/`: recommended extensions, tasks, settings, and debug launcher.
- `.github/workflows/ci.yml`: continuous integration.

## Quick start

Python 3.10 or newer is required.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
make all
```

On Windows PowerShell, activate the environment with:

```powershell
.venv\Scripts\Activate.ps1
```

If `make` is unavailable, run:

```bash
python simulate_revision.py
python validate_convergence.py
```

The fixed master random seed is `260305668`. A complete numerical run takes
well under two minutes on a typical laptop.

## VS Code

Open the repository folder in VS Code, install the recommended extensions, and
select the Python interpreter inside `.venv`. The command palette task
`Run all reproducibility checks` regenerates the figures and runs the
convergence checks.

## Reproducibility contract

The scripts overwrite only generated files under `figures/` and `data/`.
Quoted numerical values should be read from `data/numerical_summary.json`,
not copied from terminal output. Continuous integration checks Python syntax
and reruns the experiments.

## License

No public reuse license has yet been selected. The included `LICENSE` retains
all rights until the repository owner chooses a license.
