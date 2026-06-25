# Dataset

This folder contains the final dataset used in the thesis:

```text
L_alak_adatbazis_v3_80cases.npz
```

Contents:

* `input_velocities`: shape `(80,)`
* `flow_fields`: shape `(80, 40, 40, 3)`

The three `flow_fields` channels are:

* `0`: horizontal velocity component, `Ux`
* `1`: vertical velocity component, `Uy`
* `2`: fluid-domain mask

The dataset contains 80 OpenFOAM simulations of the fixed L-shaped lid-driven cavity. The lid velocities are evenly spaced between `0.1` and `2.0 m/s`.

The `auto64` and `auto16` options in `src/naviertrain.py` implement the deterministic interleaved train/test split used in the final experiment.

