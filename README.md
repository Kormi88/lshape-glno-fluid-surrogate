# L-shaped GLNO fluid surrogate

This repository contains the code and dataset for my thesis project,
**Predicting Fluid Dynamical Processes on Non-Rectangular Domains**.

The project is a small JAX/Equinox neural-operator experiment for 2D lid-driven cavity flow on a fixed L-shaped domain. Instead of using the usual Fourier basis of an FNO, the model uses eigenvectors of a finite-difference discrete Laplace operator built only on the valid fluid cells.

The OpenFOAM-generated dataset is included in `data/`.

## What is in here?

- `src/naviertrain.py` — training and evaluation script for the Graph/Laplacian Neural Operator
- `scripts/generate_openfoam_dataset.py` — utility used to generate the OpenFOAM dataset
- `data/L_alak_adatbazis_v3_80cases.npz` — final dataset used in the thesis
- `figures/` — selected geometry, interpolation, and stress-test figures

## The experiment

The physical problem is a 2D lid-driven cavity on a 0.1 m × 0.1 m square with the top-right 20% × 20% region removed.

- Grid: 40 × 40 structured grid
- Valid fluid cells: 1536
- Simulations: 80 OpenFOAM cases
- Lid velocity range: 0.1 to 2.0 m/s
- Split: 64 training cases and 16 held-out cases, selected by a deterministic interleaved split
- Input at each fluid cell: `[U_lid / 2.0, x, y]`
- Output at each fluid cell: `(Ux, Uy)`
- Spectral basis: first 64 eigenvectors of the discrete Laplace operator
- Model: pointwise lift `3 → 64`, four spectral blocks with local 1×1 channel mixing, projection `64 → 32 → 2`

The final supervised run achieved a mean boundary-enforced relative L2 error of **8.72%** for the full velocity field on the 16 held-out interpolation cases.

## A note on scope

This is a fixed-geometry interpolation experiment. It is not intended as a general CFD solver, and the 15 m/s stress test is deliberately far outside the training range. A masked FNO, CNN, or POD-based model would be useful baselines for a future comparison.

## Dataset

The repository includes:

```text
data/L_alak_adatbazis_v3_80cases.npz
```

It contains:

```text
input_velocities : (80,)
flow_fields      : (80, 40, 40, 3)
```

The three `flow_fields` channels are:

```text
0 = Ux
1 = Uy
2 = fluid-domain mask
```

Quick check:

```python
import numpy as np

data = np.load("data/L_alak_adatbazis_v3_80cases.npz")
print(data["input_velocities"].shape)  # (80,)
print(data["flow_fields"].shape)       # (80, 40, 40, 3)
```

## Installation

The code was developed with Python, JAX, Equinox, Optax, NumPy, SciPy, and Matplotlib.

```bash
python -m venv .venv
```

Linux/macOS:

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

For GPU execution, install the JAX build appropriate for your CUDA setup. GPU selection is intentionally left outside the source code.

## Running the final protocol

Create output folders:

```bash
mkdir -p checkpoints outputs
```

Train the model:

```bash
python src/naviertrain.py \
  --mode train \
  --train-data data/L_alak_adatbazis_v3_80cases.npz \
  --train-indices auto64 \
  --output-checkpoint checkpoints/glno_80_train64_supervised.eqx \
  --autosave-checkpoint checkpoints/autosave_glno_80_train64_supervised.eqx
```

Evaluate on the held-out cases:

```bash
python src/naviertrain.py \
  --mode eval \
  --checkpoint checkpoints/glno_80_train64_supervised.eqx \
  --eval-data data/L_alak_adatbazis_v3_80cases.npz \
  --eval-indices auto16 \
  --figure-output outputs/eval_interpolation.png
```

The evaluation reports both raw and boundary-enforced relative L2 errors. The thesis result uses the boundary-enforced metric: the moving-lid velocity is imposed on the lid and zero velocity is imposed on stationary walls before computing the final error.

## OpenFOAM dataset generation

`scripts/generate_openfoam_dataset.py` was used from a configured OpenFOAM `icoFoam` case. It updates the lid velocity, runs the simulation, samples the final velocity field, checks the geometry mask, and saves the resulting `.npz` dataset.

## Figures

| Geometry-adapted eigenmodes | Held-out interpolation example |
| --- | --- |
| ![Laplacian eigenmodes](figures/eigenmodes.png) | ![Interpolation example](figures/interpolation_case.png) |

## Author

Ádám Kormos
