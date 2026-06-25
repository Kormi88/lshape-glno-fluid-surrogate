"""Train, resume, or evaluate the graph/Laplacian neural-operator model.

This script loads OpenFOAM-generated velocity fields for an L-shaped lid-driven
cavity, constructs a graph/discrete-Laplacian spectral basis on the valid fluid
cells, and trains or evaluates a graph/Laplacian neural operator (GLNO).

The optional physics-loss branch is retained for reproducibility of exploratory
experiments; the final reported thesis result uses the supervised GLNO baseline
with V_SCALE = 2.0 and no physics-loss term.
"""

import argparse
import os

# Optional GPU selection should be set externally, for example:
#   CUDA_VISIBLE_DEVICES=0 python src/naviertrain.py ...
# Disabling eager JAX memory preallocation is convenient on shared GPUs.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

# -----------------------------------------------------------------------------
# Command-line interface and run-mode validation
# -----------------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(description="Train or evaluate the GLNO cavity-flow model.")
    parser.add_argument("--mode", choices=("train", "resume", "eval"), required=True)
    parser.add_argument(
        "--checkpoint",
        help="Checkpoint to load. Required for resume and eval; forbidden for train.",
    )
    parser.add_argument(
        "--output-checkpoint",
        help="Checkpoint to write after training. Required for train and resume.",
    )
    parser.add_argument(
        "--autosave-checkpoint",
        help="Optional checkpoint path for periodic autosaves during training.",
    )
    parser.add_argument(
        "--figure-output",
        default="l_alak_eredmeny.png",
        help="Evaluation figure path (eval mode only).",
    )
    parser.add_argument(
        "--train-data",
        default="data/L_alak_adatbazis_v3_80cases.npz",
        help="NPZ dataset used in train and resume modes.",
    )
    parser.add_argument(
        "--train-indices",
        default="all",
        help="Training sample selection: all, auto64, auto16, or comma-separated zero-based indices.",
    )
    parser.add_argument(
        "--eval-data",
        help="NPZ dataset used in eval mode. Omit for the legacy 15 m/s evaluation.",
    )
    parser.add_argument(
        "--eval-indices",
        help="Evaluation sample selection: all, auto16, auto64, or comma-separated zero-based indices. Defaults to all when --eval-data is set.",
    )
    parser.add_argument(
        "--nu-physical",
        type=float,
        help="Physical kinematic viscosity in m^2/s, required when --use-physics-loss is set.",
    )
    parser.add_argument(
        "--physics-max-velocity",
        type=float,
        default=15.0,
        help="Maximum curriculum velocity in m/s when --use-physics-loss is set.",
    )
    parser.add_argument(
        "--use-physics-loss",
        action="store_true",
        help="Include divergence and physics-curriculum losses during training.",
    )
    args = parser.parse_args()

    if args.mode == "train":
        if args.checkpoint is not None:
            parser.error("--checkpoint is not allowed in train mode; use --mode resume.")
        if args.output_checkpoint is None:
            parser.error("--output-checkpoint is required in train mode.")
    elif args.mode == "resume":
        if args.checkpoint is None or args.output_checkpoint is None:
            parser.error("--checkpoint and --output-checkpoint are required in resume mode.")
    elif args.mode == "eval":
        if args.checkpoint is None:
            parser.error("--checkpoint is required in eval mode.")
        if args.output_checkpoint is not None or args.autosave_checkpoint is not None:
            parser.error("eval mode cannot write weight checkpoints.")

    if args.mode in ("train", "resume") and args.use_physics_loss:
        if args.nu_physical is None or args.nu_physical <= 0.0:
            parser.error("--nu-physical must be positive when --use-physics-loss is set.")
        if args.physics_max_velocity <= 0.0:
            parser.error("--physics-max-velocity must be positive when --use-physics-loss is set.")

    return args


# Parse command-line arguments before initializing the numerical stack.
args = parse_args()

import jax
import jax.numpy as jnp
import numpy as np
import equinox as eqx
import optax
import matplotlib.pyplot as plt
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh

print("Starting GLNO run...")
print(f"Run mode: {args.mode}")
print(f"Input checkpoint: {args.checkpoint if args.checkpoint is not None else 'none (seeded initialization)'}")
print(f"Output checkpoint: {args.output_checkpoint if args.output_checkpoint is not None else 'none'}")
print(f"Autosave checkpoint: {args.autosave_checkpoint if args.autosave_checkpoint is not None else 'none'}")

# -----------------------------------------------------------------------------
# Geometry, physical scale and masked L-shaped grid
# -----------------------------------------------------------------------------
RESOLUTION = 40
NUM_MODES = 64
DOMAIN_SIZE_M = 0.1
dx = DOMAIN_SIZE_M / (RESOLUTION - 1)
dy = DOMAIN_SIZE_M / (RESOLUTION - 1)

x_coords = np.linspace(0, DOMAIN_SIZE_M, RESOLUTION)
y_coords = np.linspace(0, DOMAIN_SIZE_M, RESOLUTION)
xv, yv = np.meshgrid(x_coords, y_coords, indexing="xy")


# The final geometry is a square with the upper-right 20% x 20% corner removed.
geo_mask = ~((xv >= 0.08) & (yv >= 0.08))
fluid_points = np.argwhere(geo_mask)
num_fluid = len(fluid_points)

y_coords_fluid = fluid_points[:, 0] * dx
x_coords_fluid = fluid_points[:, 1] * dx


# Moving lid: top boundary segment that remains in the L-shaped domain.
lid_mask = (fluid_points[:, 0] == RESOLUTION - 1) & (fluid_points[:, 1] <= 32)
lid_indices = np.where(lid_mask)[0]
lid_indices_jax = jnp.array(lid_indices)


i_idx = fluid_points[:, 0]
j_idx = fluid_points[:, 1]

# Fluid cells adjacent to the internal L-step are treated as wall nodes.
internal_step_mask = (
    ((i_idx == 31) & (j_idx >= 32))
    | ((j_idx == 31) & (i_idx >= 32))
)

wall_mask = (
    (i_idx == 0) | (j_idx == 0)
    | ((j_idx == RESOLUTION - 1) & (i_idx <= 32))
    | internal_step_mask
) & (~lid_mask)
wall_indices = np.where(wall_mask)[0]
wall_indices_jax = jnp.array(wall_indices)

# Interior masks for finite-difference residuals. The two-ring mask ensures
# that all stencil points used by the optional physics residual stay in fluid.
def erode_cross(mask):
    result = np.zeros_like(mask, dtype=bool)
    result[1:-1, 1:-1] = (
        mask[1:-1, 1:-1]
        & mask[:-2, 1:-1]
        & mask[2:, 1:-1]
        & mask[1:-1, :-2]
        & mask[1:-1, 2:]
    )
    return result


one_ring_mask = erode_cross(geo_mask)
physics_mask = erode_cross(one_ring_mask)
physics_points = np.argwhere(physics_mask)
physics_i_jax = jnp.array(physics_points[:, 0])
physics_j_jax = jnp.array(physics_points[:, 1])

stencil_offsets = (
    (0, 0), (-1, 0), (1, 0), (0, -1), (0, 1),
    (-2, 0), (2, 0), (0, -2), (0, 2),
    (-1, -1), (-1, 1), (1, -1), (1, 1),
)
assert num_fluid == 1536
assert len(physics_points) == 1235
assert int(np.sum(internal_step_mask)) == 16
for di, dj in stencil_offsets:
    assert np.all(geo_mask[physics_points[:, 0] + di, physics_points[:, 1] + dj])

print(f"Fluid cells: {num_fluid}")
print(f"One-ring valid cells: {int(np.sum(one_ring_mask))}")
print(f"Two-ring physics cells: {len(physics_points)}")
print(f"Internal wall-adjacent cells: {int(np.sum(internal_step_mask))}")
print(f"Wall cells after lid precedence: {len(wall_indices)}")
print(f"dx: {dx:.10f} m")
print(f"dy: {dy:.10f} m")


# Map 2D grid coordinates to compact fluid-node indices.
index_map = np.full((RESOLUTION, RESOLUTION), -1, dtype=int)
for idx, (i, j) in enumerate(fluid_points):
    index_map[i, j] = idx


# Discrete Laplace operator on the masked physical grid.
# This is the 5-point finite-difference stencil restricted to valid fluid cells.
A = sp.lil_matrix((num_fluid, num_fluid))
factor = 1.0 / (dx**2)
for idx, (i, j) in enumerate(fluid_points):
    A[idx, idx] = 4.0 * factor
    neighbors = [(i+1, j), (i-1, j), (i, j+1), (i, j-1)]
    for ni, nj in neighbors:
        if 0 <= ni < RESOLUTION and 0 <= nj < RESOLUTION:
            n_idx = index_map[ni, nj]
            if n_idx != -1:
                A[idx, n_idx] = -1.0 * factor


# Low-frequency eigenvectors form the geometry-adapted spectral basis.
_, eigenvectors = eigsh(A, k=NUM_MODES, which='SM')
eigen_train = jnp.array(eigenvectors)


# -----------------------------------------------------------------------------
# Dataset loading and deterministic train/eval sample selection
# -----------------------------------------------------------------------------
def load_and_prep_data(filepath="data/L_alak_adatbazis_v3_80cases.npz"):
    data = np.load(filepath)
    X_raw = data['input_velocities']
    Y_raw = data['flow_fields']
    mask_2d = Y_raw[0, :, :, 2]
    Y_flat = Y_raw.reshape(Y_raw.shape[0], -1, 3)
    mask_flat = mask_2d.reshape(-1)
    fluid_indices_local = np.where(mask_flat == 1.0)[0]
    Y_fluid_local = Y_flat[:, fluid_indices_local, :2]
    return jnp.array(X_raw).reshape(-1, 1), jnp.array(Y_fluid_local)


def resolve_sample_indices(selection, n_samples, argument_name):
    selection = selection.strip().lower()
    if not selection:
        raise ValueError(f"{argument_name} cannot be empty.")
    if selection == "all":
        return np.arange(n_samples, dtype=int)

    if selection in ("auto16", "auto64"):
        if n_samples != 80:
            raise ValueError(
                f"{argument_name}={selection} requires an 80-sample dataset; "
                f"loaded dataset has {n_samples} samples."
            )
        # Interleaved 16-sample evaluation split: indices 2, 7, 12, ...
        # This covers the full 0.1--2.0 m/s velocity interval.
        eval_indices = np.arange(2, 80, 5, dtype=int)
        if selection == "auto16":
            return eval_indices
        return np.setdiff1d(np.arange(80, dtype=int), eval_indices)

    try:
        indices = np.array([int(value.strip()) for value in selection.split(",")], dtype=int)
    except ValueError as exc:
        raise ValueError(
            f"{argument_name} must be all, auto16, auto64, or comma-separated integer indices."
        ) from exc
    if indices.size == 0:
        raise ValueError(f"{argument_name} cannot be empty.")
    if np.any(indices < 0) or np.any(indices >= n_samples):
        raise ValueError(
            f"{argument_name} contains an out-of-range index for a {n_samples}-sample dataset."
        )
    if len(np.unique(indices)) != len(indices):
        raise ValueError(f"{argument_name} contains duplicate indices.")
    return indices


# Velocity normalization scale used for input/output velocity normalization.
V_SCALE = 2.0
NU_PHYSICAL = args.nu_physical
NU_RESIDUAL = 0.0 if NU_PHYSICAL is None else NU_PHYSICAL / V_SCALE
print(f"Velocity scale: {V_SCALE:.10f} m/s")
if args.mode in ("train", "resume") and args.use_physics_loss:
    print(f"Physical kinematic viscosity: {NU_PHYSICAL:.10e} m^2/s")
    print(f"Normalized residual viscosity coefficient: {NU_RESIDUAL:.10e} m")


# -----------------------------------------------------------------------------
# Model definition: Laplacian spectral convolution and GLNO architecture
# -----------------------------------------------------------------------------
class LaplaceSpectralConv(eqx.Module):
    weights: jax.Array
    in_channels: int = eqx.field(static=True)
    out_channels: int = eqx.field(static=True)
    num_modes: int = eqx.field(static=True)

    def __init__(self, in_channels, out_channels, num_modes, key):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_modes = num_modes
        lim = 1.0 / (in_channels * out_channels)
        self.weights = jax.random.uniform(key, (out_channels, in_channels, num_modes), minval=-lim, maxval=lim)

    def __call__(self, x, e_vecs):
        # Project node features to the Laplacian eigenbasis.
        x_hat = jnp.einsum('cn,nm->cm', x, e_vecs)
        # Apply learned channel mixing independently for each retained mode.
        out_hat = jnp.einsum('oim,im->om', self.weights, x_hat)
        # Reconstruct the transformed features on the fluid nodes.
        return jnp.einsum('om,nm->on', out_hat, e_vecs)

# Graph/Laplacian Neural Operator: pointwise lifting, operator blocks,
# and pointwise projection back to the two velocity components.
class GLNO(eqx.Module):
    lifting: eqx.nn.Conv1d
    spectral_layers: list
    local_layers: list
    project_1: eqx.nn.Conv1d
    project_2: eqx.nn.Conv1d

    def __init__(self, in_channels, out_channels, hidden_channels, num_modes, num_layers, key):
        keys = jax.random.split(key, num_layers * 2 + 3)
        self.lifting = eqx.nn.Conv1d(in_channels, hidden_channels, kernel_size=1, key=keys[0])
        self.spectral_layers = []
        self.local_layers = []
        for i in range(num_layers):
            self.spectral_layers.append(LaplaceSpectralConv(hidden_channels, hidden_channels, num_modes, keys[i+1]))
            self.local_layers.append(eqx.nn.Conv1d(hidden_channels, hidden_channels, kernel_size=1, key=keys[i + 1 + num_layers]))
        self.project_1 = eqx.nn.Conv1d(hidden_channels, 32, kernel_size=1, key=keys[-2])
        self.project_2 = eqx.nn.Conv1d(32, out_channels, kernel_size=1, key=keys[-1])

    def __call__(self, x, e_vecs):
        x = self.lifting(x)
        for spec_conv, local_conv in zip(self.spectral_layers, self.local_layers):
            x_global = spec_conv(x, e_vecs)
            x_local = local_conv(x)
            x = jax.nn.gelu(x_global + x_local)
        x = jax.nn.gelu(self.project_1(x))
        x = self.project_2(x)
        return x

key = jax.random.PRNGKey(42)
model = GLNO(in_channels=3, out_channels=2, hidden_channels=64, num_modes=64, num_layers=4, key=key)
if args.mode in ("resume", "eval"):
    model = eqx.tree_deserialise_leaves(args.checkpoint, model)
    print(f"Loaded checkpoint: {args.checkpoint}")
else:
    print("Model initialized from PRNG seed: 42")


fluid_points_jax = jnp.array(fluid_points)
LAMBDA_PHYS = 1e-5
LAMBDA_EXTREME = 1e-5

# -----------------------------------------------------------------------------
# Optional physics-inspired residuals used only in exploratory experiments
# -----------------------------------------------------------------------------
def dimensionless_physics_terms(u_grid, v_grid, nu_residual):
    def sample(field, di, dj):
        return field[physics_i_jax + di, physics_j_jax + dj]

    def omega(di, dj):
        dv_dx = (sample(v_grid, di, dj + 1) - sample(v_grid, di, dj - 1)) / (2.0 * dx)
        du_dy = (sample(u_grid, di + 1, dj) - sample(u_grid, di - 1, dj)) / (2.0 * dy)
        return dv_dx - du_dy

    du_dx = (sample(u_grid, 0, 1) - sample(u_grid, 0, -1)) / (2.0 * dx)
    dv_dy = (sample(v_grid, 1, 0) - sample(v_grid, -1, 0)) / (2.0 * dy)
    div_scaled = du_dx + dv_dy

    omega_center = omega(0, 0)
    domega_dx = (omega(0, 1) - omega(0, -1)) / (2.0 * dx)
    domega_dy = (omega(1, 0) - omega(-1, 0)) / (2.0 * dy)
    laplace_omega = (
        (omega(0, 1) - 2.0 * omega_center + omega(0, -1)) / (dx**2)
        + (omega(1, 0) - 2.0 * omega_center + omega(-1, 0)) / (dy**2)
    )
    convection = (
        sample(u_grid, 0, 0) * domega_dx
        + sample(v_grid, 0, 0) * domega_dy
    )
    vorticity_residual_scaled = convection - nu_residual * laplace_omega

    div_dimensionless = DOMAIN_SIZE_M * div_scaled
    vorticity_residual_dimensionless = (DOMAIN_SIZE_M**2) * vorticity_residual_scaled
    return div_dimensionless, vorticity_residual_dimensionless


# Supervised MSE on OpenFOAM velocity fields; optionally adds a divergence penalty.
def supervised_sample_loss(model_local, x, y_true, e_vecs):
    pred_y = model_local(x, e_vecs)
    mse_data = jnp.mean((pred_y - y_true) ** 2)
    if not args.use_physics_loss:
        return mse_data, (mse_data, jnp.array(0.0))

    u_grid = jnp.zeros((RESOLUTION, RESOLUTION))
    v_grid = jnp.zeros((RESOLUTION, RESOLUTION))
    i_idx, j_idx = fluid_points_jax[:, 0], fluid_points_jax[:, 1]
    u_grid = u_grid.at[i_idx, j_idx].set(pred_y[0])
    v_grid = v_grid.at[i_idx, j_idx].set(pred_y[1])

    div, _ = dimensionless_physics_terms(u_grid, v_grid, NU_RESIDUAL)
    mse_phys = jnp.mean(div ** 2)
    return mse_data + LAMBDA_PHYS * mse_phys, (mse_data, mse_phys)

# Physics-only loss for the exploratory high-velocity curriculum/stress-test branch.
def physics_only_loss(model_local, x_extreme, e_vecs, lid_idx, wall_idx, nu_residual):
    pred_y_raw = model_local(x_extreme, e_vecs)
    
    v_test_val = x_extreme[0, 0] 
    
    pred_y = pred_y_raw.at[0, lid_idx].set(v_test_val)
    pred_y = pred_y.at[1, lid_idx].set(0.0)
    
    pred_y = pred_y.at[0, wall_idx].set(0.0)
    pred_y = pred_y.at[1, wall_idx].set(0.0)
    
    u_grid = jnp.zeros((RESOLUTION, RESOLUTION))
    v_grid = jnp.zeros((RESOLUTION, RESOLUTION))
    i_idx, j_idx = fluid_points_jax[:, 0], fluid_points_jax[:, 1]
    u_grid = u_grid.at[i_idx, j_idx].set(pred_y[0])
    v_grid = v_grid.at[i_idx, j_idx].set(pred_y[1])

    div, vorticity_residual = dimensionless_physics_terms(u_grid, v_grid, nu_residual)
    mse_div = jnp.mean(div ** 2)
    mse_ns = jnp.mean(vorticity_residual ** 2)

    return mse_div + (1.0 * mse_ns)

def supervised_plus_physics_loss(model, x_batch, y_batch, e_vecs, x_extreme, lid_idx, wall_idx, nu_residual):
    total_train_loss, metrics = jax.vmap(lambda x, y: supervised_sample_loss(model, x, y, e_vecs))(x_batch, y_batch)
    mean_train_loss = jnp.mean(total_train_loss)
    mean_data_loss = jnp.mean(metrics[0])
    if args.use_physics_loss:
        extreme_phys_loss = physics_only_loss(model, x_extreme, e_vecs, lid_idx, wall_idx, nu_residual)
    else:
        extreme_phys_loss = jnp.array(0.0)
    final_loss = mean_train_loss + LAMBDA_EXTREME * extreme_phys_loss
    return final_loss, (mean_data_loss, extreme_phys_loss)

# One JIT-compiled optimization step.
@eqx.filter_jit
def make_step(model, optimizer, opt_state, x_batch, y_batch, e_vecs, x_extreme, lid_idx, wall_idx, nu_residual):
    (loss, (mse_data, ext_phys)), grads = eqx.filter_value_and_grad(supervised_plus_physics_loss, has_aux=True)(
        model, x_batch, y_batch, e_vecs, x_extreme, lid_idx, wall_idx, nu_residual
    )
    updates, opt_state = optimizer.update(grads, opt_state, model)
    model = eqx.apply_updates(model, updates)
    return model, opt_state, loss, mse_data, ext_phys


EPOCHS = 2000
BATCH_SIZE = 5

# -----------------------------------------------------------------------------
# Training / resume branch
# -----------------------------------------------------------------------------
if args.mode in ("train", "resume"):
    training_data_path = args.train_data
    X_all, Y_all = load_and_prep_data(training_data_path)
    try:
        train_indices = resolve_sample_indices(args.train_indices, X_all.shape[0], "--train-indices")
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    X = X_all[train_indices]
    Y = Y_all[train_indices]
    n_samples = X.shape[0]

    print("Run provenance summary:")
    print(f"  mode: {args.mode}")
    print("  seed: 42")
    print(f"  number of training samples: {n_samples}")
    print(f"  V_SCALE: {V_SCALE:.10f} m/s")
    print(f"  use_physics_loss: {args.use_physics_loss}")
    if args.use_physics_loss:
        print(f"  nu_physical: {NU_PHYSICAL:.10e} m^2/s")
        print(f"  physics_max_velocity: {args.physics_max_velocity:.10f} m/s")
        print("  physics curriculum residual: evaluated after boundary enforcement")
    print(f"  input checkpoint: {args.checkpoint if args.checkpoint is not None else 'none (seeded initialization)'}")
    print(f"  output checkpoint: {args.output_checkpoint}")
    print(f"Training dataset: {training_data_path}")
    print(f"Training indices ({n_samples}): {train_indices.tolist()}")
    print(f"Training epochs: {EPOCHS}")
    if args.mode == "resume":
        print("Optimizer state: freshly initialized; not restored from checkpoint.")
    else:
        print("Optimizer state: freshly initialized.")

    # Build model inputs: normalized lid velocity plus physical x/y coordinates.
    X_train_smart = np.zeros((n_samples, 3, num_fluid))
    for idx in range(n_samples):
        X_train_smart[idx, 0, :] = X[idx, 0] / V_SCALE
        X_train_smart[idx, 1, :] = x_coords_fluid
        X_train_smart[idx, 2, :] = y_coords_fluid
    X_train_smart = jnp.array(X_train_smart)
    Y_train = jnp.transpose(Y, (0, 2, 1)) / V_SCALE
    num_batches = (n_samples + BATCH_SIZE - 1) // BATCH_SIZE

    optimizer = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(1e-3)
    )
    opt_state = optimizer.init(eqx.filter(model, eqx.is_array))

    print("Training started.")
    for epoch in range(1, EPOCHS + 1):

        # Optional curriculum velocity for the exploratory physics-loss branch.
        if args.use_physics_loss:
            current_v = 2.0 + (args.physics_max_velocity - 2.0) * min((epoch - 1) / 1000.0, 1.0)
            X_extreme_train = np.zeros((3, num_fluid))
            X_extreme_train[0, :] = current_v / V_SCALE
            X_extreme_train[1, :] = x_coords_fluid
            X_extreme_train[2, :] = y_coords_fluid
        else:
            current_v = None
            X_extreme_train = np.zeros((3, num_fluid))
        X_extreme_jax = jnp.array(X_extreme_train)

        epoch_loss_data = 0.0
        epoch_ext_phys = 0.0
        
        for b in range(num_batches):
            start_idx = b * BATCH_SIZE
            end_idx = min(start_idx + BATCH_SIZE, n_samples)
            
            x_batch = X_train_smart[start_idx:end_idx]
            y_batch = Y_train[start_idx:end_idx]
            
            model, opt_state, total_loss, loss_data, ext_phys = make_step(
                model, optimizer, opt_state, x_batch, y_batch, eigen_train, X_extreme_jax, lid_indices_jax, wall_indices_jax, NU_RESIDUAL
            )
            
            epoch_loss_data += loss_data
            epoch_ext_phys += ext_phys
            
        epoch_loss_data /= num_batches
        epoch_ext_phys /= num_batches
        
        if epoch % 100 == 0 or epoch == 1:
            if args.use_physics_loss:
                print(f"Epoch {epoch:4d} | V: {current_v:5.2f} | NU_RES: {NU_RESIDUAL:.3e} | Adat: {epoch_loss_data:.6f} | Fizika: {epoch_ext_phys:.6f}")
            else:
                print(f"Epoch {epoch:4d} | Adat: {epoch_loss_data:.6f}")
            if args.autosave_checkpoint is not None:
                eqx.tree_serialise_leaves(args.autosave_checkpoint, model)
                print(f"Autosaved checkpoint: {args.autosave_checkpoint}")

    eqx.tree_serialise_leaves(args.output_checkpoint, model)
    print(f"Saved trained checkpoint: {args.output_checkpoint}")

# -----------------------------------------------------------------------------
# Evaluation branch
# -----------------------------------------------------------------------------
elif args.mode == "eval":
    legacy_eval = args.eval_data is None
    evaluation_data_path = "L_alak_EXTREM_15.npz" if legacy_eval else args.eval_data
    with np.load(evaluation_data_path) as evaluation_data:
        input_velocities = evaluation_data['input_velocities']
        flow_fields = evaluation_data['flow_fields']
    index_selection = "0" if legacy_eval else (args.eval_indices or "all")
    if legacy_eval and args.eval_indices is not None:
        raise SystemExit("--eval-indices requires --eval-data; without it eval mode preserves the legacy 15 m/s case.")
    try:
        eval_indices = resolve_sample_indices(index_selection, input_velocities.shape[0], "--eval-indices")
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    eval_velocities = [float(input_velocities[index]) for index in eval_indices]

    print("Run provenance summary:")
    print(f"  mode: {args.mode}")
    print("  seed: 42 (model template initialization before checkpoint deserialization)")
    print("  number of training samples: not loaded in eval mode")
    print(f"  V_SCALE: {V_SCALE:.10f} m/s")
    print("  use_physics_loss: unknown for loaded checkpoint; not used during evaluation")
    print("  nu_physical: not used during evaluation")
    print("  physics_max_velocity: not used during evaluation")
    print(f"  input checkpoint: {args.checkpoint}")
    print("  output checkpoint: none")
    print(f"Evaluation dataset: {evaluation_data_path}")
    print(f"Evaluation indices ({len(eval_indices)}): {eval_indices.tolist()}")
    print(f"Evaluation velocities ({len(eval_velocities)}): {eval_velocities}")
    if legacy_eval:
        print("Evaluation selection: legacy 15 m/s case.")
    print("Evaluation mode: no optimization and no weight serialization.")

    # Relative L2 error used for quantitative evaluation.
    def relative_l2(pred, truth):
        denominator = np.linalg.norm(truth)
        return np.nan if denominator == 0.0 else np.linalg.norm(pred - truth) / denominator

    def relative_l2_metrics(pred, truth):
        return np.array(
            [
                relative_l2(pred[0], truth[0]),
                relative_l2(pred[1], truth[1]),
                relative_l2(pred, truth),
            ]
        )

    def report_relative_l2(label, metrics):
        print(f"{label} relative L2 Ux: {metrics[0]:.6e}")
        print(f"{label} relative L2 Uy: {metrics[1]:.6e}")
        print(f"{label} relative L2 vector field: {metrics[2]:.6e}")

    def report_metric_summary(label, metrics_all):
        print(f"{label} summary over {len(metrics_all)} evaluation sample(s):")
        report_relative_l2("  mean", np.mean(metrics_all, axis=0))
        report_relative_l2("  std", np.std(metrics_all, axis=0))
        report_relative_l2("  max", np.max(metrics_all, axis=0))

    def sample_figure_path(base_path, eval_index, multiple_samples):
        if not multiple_samples:
            return base_path
        root, extension = os.path.splitext(base_path)
        return f"{root}_index_{eval_index}{extension or '.png'}"

    raw_metrics_all = []
    enforced_metrics_all = []
    for eval_index in eval_indices:
        V_test = float(input_velocities[eval_index])
        U_true = flow_fields[eval_index]

        X_test_final = np.zeros((3, num_fluid))
        X_test_final[0, :] = V_test / V_SCALE
        X_test_final[1, :] = x_coords_fluid
        X_test_final[2, :] = y_coords_fluid
        X_test_jax = jnp.array(X_test_final)

        pred_y_raw_scaled = model(X_test_jax, eigen_train)
        pred_y_enforced_scaled = pred_y_raw_scaled.at[0, lid_indices_jax].set(V_test / V_SCALE)
        pred_y_enforced_scaled = pred_y_enforced_scaled.at[1, lid_indices_jax].set(0.0)
        pred_y_enforced_scaled = pred_y_enforced_scaled.at[0, wall_indices_jax].set(0.0)
        pred_y_enforced_scaled = pred_y_enforced_scaled.at[1, wall_indices_jax].set(0.0)

        pred_y_raw = np.asarray(pred_y_raw_scaled * V_SCALE)
        pred_y_enforced = np.asarray(pred_y_enforced_scaled * V_SCALE)
        true_y = np.stack(
            (
                U_true[fluid_points[:, 0], fluid_points[:, 1], 0],
                U_true[fluid_points[:, 0], fluid_points[:, 1], 1],
            )
        )

        raw_metrics = relative_l2_metrics(pred_y_raw, true_y)
        enforced_metrics = relative_l2_metrics(pred_y_enforced, true_y)
        raw_metrics_all.append(raw_metrics)
        enforced_metrics_all.append(enforced_metrics)
        print(f"Evaluation sample index {eval_index} (V={V_test}):")
        report_relative_l2("Raw prediction", raw_metrics)
        report_relative_l2("Boundary-enforced prediction", enforced_metrics)

        magnitude_true = np.sqrt(U_true[:, :, 0]**2 + U_true[:, :, 1]**2)
        pred_mag_flat = np.sqrt(pred_y_enforced[0]**2 + pred_y_enforced[1]**2)
        magnitude_pred_enforced = np.zeros((RESOLUTION, RESOLUTION))
        for idx, (i, j) in enumerate(fluid_points):
            magnitude_pred_enforced[i, j] = pred_mag_flat[idx]
        error_map = np.zeros((RESOLUTION, RESOLUTION))
        for idx, (i, j) in enumerate(fluid_points):
            error_map[i, j] = np.abs(magnitude_true[i, j] - magnitude_pred_enforced[i, j])
        max_error = np.max(error_map)

        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        im0 = axes[0].imshow(magnitude_true, cmap='jet', origin='lower', vmin=0, vmax=V_test)
        truth_title = f"OpenFOAM reference (V={V_test})" if legacy_eval else f"OpenFOAM reference (index={eval_index}, V={V_test})"
        axes[0].set_title(truth_title)
        fig.colorbar(im0, ax=axes[0])

        im1 = axes[1].imshow(magnitude_pred_enforced, cmap='jet', origin='lower', vmin=0, vmax=V_test)
        axes[1].set_title("Prediction magnitude (boundary-enforced)")
        fig.colorbar(im1, ax=axes[1])

        im2 = axes[2].imshow(error_map, cmap='magma', origin='lower')
        axes[2].set_title(f"Boundary-enforced absolute error (Max: {max_error:.2f})")
        fig.colorbar(im2, ax=axes[2])

        for ax in axes:
            ax.axis('off')

        plt.tight_layout()
        figure_output_path = sample_figure_path(args.figure_output, eval_index, len(eval_indices) > 1)
        plt.savefig(figure_output_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"Saved evaluation figure: {figure_output_path}")
        print(f"Maximum magnitude error (sample index {eval_index}): {max_error:.2f} m/s")

    report_metric_summary("Raw prediction", np.array(raw_metrics_all))
    report_metric_summary("Boundary-enforced prediction", np.array(enforced_metrics_all))
