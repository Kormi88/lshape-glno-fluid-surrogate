"""Generate the final OpenFOAM dataset for the L-shaped cavity experiment.

Run this script from inside a configured OpenFOAM case directory. For each
requested lid velocity it rewrites the moving-wall boundary condition, runs
icoFoam, samples the resulting velocity field on a 40 x 40 grid, applies the
L-shaped fluid mask, and stores the collected fields in a compressed NPZ file.

Default final dataset:
    - 80 lid velocities between 0.1 and 2.0 m/s
    - output file: L_alak_adatbazis_v3_80cases.npz
    - field shape: (80, 40, 40, 3), channels: Ux, Uy, mask
"""

import argparse
import csv
import glob
import json
import os
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np


# ---------------------------------------------------------------------
# Dataset generator v3.0 - L-shaped cavity OpenFOAM dataset generator
#
# Run this from inside an already configured OpenFOAM case directory.
# It rewrites 0/U, runs icoFoam, samples fno_grid.xy, and writes an .npz.
#
# Default target:
#   80 velocities from 0.1 to 2.0 m/s
#   L_alak_adatbazis_v3_80cases.npz
# ---------------------------------------------------------------------

# -----------------------------------------------------------------------------
# Geometry and dataset configuration
# -----------------------------------------------------------------------------
RESOLUTION = 40
DOMAIN_SIZE_M = 0.1
CUTOUT_START_M = 0.08
EXPECTED_FLUID_CELLS = 1536

DEFAULT_NUM_SAMPLES = 80
DEFAULT_VMIN = 0.1
DEFAULT_VMAX = 2.0
DEFAULT_OUTPUT_FILE = "L_alak_adatbazis_v3_80cases.npz"


# Template for the OpenFOAM velocity boundary-condition file 0/U.
# The placeholder {VELOCITY} is replaced for each generated case.
U_TEMPLATE = """/*--------------------------------*- C++ -*----------------------------------*\\
| =========                 |                                                 |
| \\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox           |
|  \\    /   O peration     | Version:  v2012                                 |
|   \\  /    A nd           | Website:  www.openfoam.com                      |
|    \\/     M anipulation  |                                                 |
\\*---------------------------------------------------------------------------*/
FoamFile
{
    version     2.0;
    format      ascii;
    class       volVectorField;
    object      U;
}
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

dimensions      [0 1 -1 0 0 0 0];

internalField   uniform (0 0 0);

boundaryField
{
    movingWall
    {
        type            fixedValue;
        value           uniform ({VELOCITY} 0 0);
    }
    fixedWalls
    {
        type            noSlip;
    }
    frontAndBack
    {
        type            empty;
    }
}
// ************************************************************************* //
"""


# -----------------------------------------------------------------------------
# Command-line options
# -----------------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(description="Generate L-shaped OpenFOAM cavity dataset.")
    parser.add_argument("--num-samples", type=int, default=DEFAULT_NUM_SAMPLES)
    parser.add_argument("--vmin", type=float, default=DEFAULT_VMIN)
    parser.add_argument("--vmax", type=float, default=DEFAULT_VMAX)
    parser.add_argument("--output", default=DEFAULT_OUTPUT_FILE)
    parser.add_argument(
        "--sample-command",
        default="foamPostProcess -func sampleDict -latestTime",
        help="OpenFOAM sampling command. If this fails, try: postProcess -func sampleDict -latestTime",
    )
    parser.add_argument(
        "--keep-logs",
        action="store_true",
        help="Write full icoFoam/sample logs to logs_dataset_generation/.",
    )
    return parser.parse_args()


# Run a shell command and optionally store stdout/stderr for provenance.
def run_cmd(cmd, log_path=None):
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)

    if log_path is not None:
        Path(log_path).write_text(
            "COMMAND:\n" + cmd + "\n\nSTDOUT:\n" + result.stdout + "\n\nSTDERR:\n" + result.stderr,
            encoding="utf-8",
        )

    return result


# Remove previous OpenFOAM time folders and sampling output before each run.
def clean_case():
    subprocess.run("foamListTimes -rm", shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run("rm -rf postProcessing", shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


# Rewrite 0/U so that the moving lid has the selected horizontal velocity.
def write_velocity_boundary(vel):
    u_path = Path("0/U")
    if not u_path.exists():
        raise FileNotFoundError("Missing 0/U. Run this script from the OpenFOAM case directory.")
    u_path.write_text(U_TEMPLATE.replace("{VELOCITY}", f"{vel:.10g}"), encoding="utf-8")


# Run one OpenFOAM simulation and sample its final velocity field.
def run_simulation(vel, sample_command, keep_logs=False, log_dir=None):
    print(f"\n=== Starting simulation: V = {vel:.6f} m/s ===")
    clean_case()
    write_velocity_boundary(vel)

    ico_log = None
    sample_log = None
    if keep_logs and log_dir is not None:
        ico_log = log_dir / f"log_icoFoam_U_{vel:.6f}.txt"
        sample_log = log_dir / f"log_sample_U_{vel:.6f}.txt"

    print("Running icoFoam...")
    result = run_cmd("icoFoam", ico_log)
    if result.returncode != 0:
        tail = (result.stderr or result.stdout)[-1000:]
        raise RuntimeError(f"icoFoam failed for V={vel:.6f}.\n{tail}")

    print("Sampling velocity field...")
    result_pp = run_cmd(sample_command, sample_log)
    if result_pp.returncode != 0:
        tail = (result_pp.stderr or result_pp.stdout)[-1000:]
        raise RuntimeError(f"Sampling failed for V={vel:.6f}.\n{tail}")


# Locate the sampled OpenFOAM output file produced by sampleDict.
def find_sample_file():
    patterns = [
        os.path.join("postProcessing", "sampleDict", "**", "fno_grid.xy"),
        os.path.join("postProcessing", "**", "fno_grid.xy"),
    ]

    found_files = []
    for pattern in patterns:
        found_files.extend(glob.glob(pattern, recursive=True))

    if not found_files:
        raise FileNotFoundError("Could not find postProcessing/**/fno_grid.xy.")

    return sorted(found_files)[-1]


# Reconstruct the final L-shaped mask used throughout the project.
def expected_geo_mask():
    x_coords = np.linspace(0.0, DOMAIN_SIZE_M, RESOLUTION)
    y_coords = np.linspace(0.0, DOMAIN_SIZE_M, RESOLUTION)
    xv, yv = np.meshgrid(x_coords, y_coords, indexing="xy")
    return ~((xv >= CUTOUT_START_M) & (yv >= CUTOUT_START_M))


# Convert the sampled OpenFOAM text output into a dense 40 x 40 x 3 array.
def harvest_data(vel):
    data_file = find_sample_file()
    raw_data = np.loadtxt(data_file)

    if raw_data.ndim != 2 or raw_data.shape[1] < 5:
        raise RuntimeError(f"Unexpected fno_grid.xy shape: {raw_data.shape}. Expected columns x,y,z,Ux,Uy,...")

    grid = np.zeros((RESOLUTION, RESOLUTION, 3), dtype=np.float32)
    measured_mask = np.zeros((RESOLUTION, RESOLUTION), dtype=np.float32)
    geo_mask = expected_geo_mask()

    dx = DOMAIN_SIZE_M / (RESOLUTION - 1)
    dy = DOMAIN_SIZE_M / (RESOLUTION - 1)

    # Map physical sample coordinates back to integer grid indices.
    for row in raw_data:
        rx, ry = float(row[0]), float(row[1])
        ux, uy = float(row[3]), float(row[4])

        j = int(round(rx / dx))
        i = int(round(ry / dy))

        if not (0 <= i < RESOLUTION and 0 <= j < RESOLUTION):
            continue

        grid[i, j, 0] = ux
        grid[i, j, 1] = uy
        measured_mask[i, j] = 1.0

    # The mask channel is 1 only where the point belongs to the final geometry
    # and was also present in the sampled OpenFOAM output.
    grid[:, :, 2] = geo_mask.astype(np.float32) * measured_mask

    fluid_cells = int(np.sum(grid[:, :, 2]))
    if fluid_cells != EXPECTED_FLUID_CELLS:
        raise RuntimeError(f"Invalid fluid-cell count for V={vel:.6f}: {fluid_cells}, expected {EXPECTED_FLUID_CELLS}")

    if not np.isfinite(grid).all():
        raise RuntimeError(f"NaN or Inf found in grid for V={vel:.6f}")

    speed = np.sqrt(grid[:, :, 0] ** 2 + grid[:, :, 1] ** 2)
    max_speed = float(np.max(speed))

    return grid, {
        "sample_file": data_file,
        "fluid_cells": fluid_cells,
        "max_speed": max_speed,
    }


# -----------------------------------------------------------------------------
# Main dataset-generation loop
# -----------------------------------------------------------------------------
def main():
    args = parse_args()

    if args.num_samples <= 0:
        raise ValueError("--num-samples must be positive")
    if args.vmax <= args.vmin:
        raise ValueError("--vmax must be larger than --vmin")

    # Uniform parameter grid in the prescribed low-velocity interval.
    velocities = np.linspace(args.vmin, args.vmax, args.num_samples)

    output_path = Path(args.output)
    metadata_path = output_path.with_suffix(".metadata.json")
    report_csv_path = output_path.with_suffix(".report.csv")

    log_dir = Path("logs_dataset_generation")
    if args.keep_logs:
        log_dir.mkdir(exist_ok=True)

    print("DATASET GENERATOR V3.0 - L-SHAPED CAVITY")
    print(f"Requested samples: {args.num_samples}")
    print(f"Velocity range: {args.vmin:.6f} .. {args.vmax:.6f} m/s")
    print(f"Output file: {output_path}")
    print(f"Sampling command: {args.sample_command}")

    all_fields = []
    successful_velocities = []
    failures = []
    per_case_report = []

    # Generate, sample and validate each OpenFOAM case independently.
    for case_idx, vel in enumerate(velocities):
        try:
            run_simulation(
                float(vel),
                sample_command=args.sample_command,
                keep_logs=args.keep_logs,
                log_dir=log_dir,
            )
            grid, info = harvest_data(float(vel))

            all_fields.append(grid)
            successful_velocities.append(float(vel))

            per_case_report.append({
                "index": case_idx,
                "velocity": float(vel),
                "status": "ok",
                "fluid_cells": info["fluid_cells"],
                "max_speed": info["max_speed"],
                "sample_file": info["sample_file"],
                "error": "",
            })

            print(
                f"OK: V={vel:.6f} | fluid cells={info['fluid_cells']} | max speed={info['max_speed']:.6f}"
            )

        except Exception as exc:
            print(f"FAILED: V={vel:.6f} | {exc}")
            failures.append({"index": case_idx, "velocity": float(vel), "error": str(exc)})
            per_case_report.append({
                "index": case_idx,
                "velocity": float(vel),
                "status": "failed",
                "fluid_cells": "",
                "max_speed": "",
                "sample_file": "",
                "error": str(exc),
            })

    if not all_fields:
        raise RuntimeError("No simulation completed successfully.")

    X = np.array(successful_velocities, dtype=np.float32)
    Y = np.array(all_fields, dtype=np.float32)

    mask_counts = np.sum(Y[:, :, :, 2], axis=(1, 2)).astype(int)
    if not np.all(mask_counts == EXPECTED_FLUID_CELLS):
        raise RuntimeError(f"Dataset mask-count validation failed: {sorted(set(mask_counts.tolist()))}")

    # Store provenance information next to the numerical arrays.
    metadata = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "description": "L-shaped cavity OpenFOAM dataset",
        "resolution": RESOLUTION,
        "domain_size_m": DOMAIN_SIZE_M,
        "cutout_start_m": CUTOUT_START_M,
        "geometry": "L-shape, top-right cutout",
        "channels": ["Ux", "Uy", "Boolean_Mask"],
        "requested_num_samples": int(args.num_samples),
        "num_successful": int(len(successful_velocities)),
        "requested_vmin": float(args.vmin),
        "requested_vmax": float(args.vmax),
        "requested_velocities": [float(v) for v in velocities],
        "successful_velocities": [float(v) for v in successful_velocities],
        "expected_fluid_cells": EXPECTED_FLUID_CELLS,
        "mask_counts_unique": sorted(set(mask_counts.tolist())),
        "solver": "icoFoam",
        "sample_command": args.sample_command,
        "output_file": str(output_path),
        "failures": failures,
    }

    # Final compressed dataset used by the neural-operator training script.
    np.savez_compressed(
        output_path,
        input_velocities=X,
        flow_fields=Y,
        metadata=np.array(metadata, dtype=object),
    )

    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    with report_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["index", "velocity", "status", "fluid_cells", "max_speed", "sample_file", "error"],
        )
        writer.writeheader()
        writer.writerows(per_case_report)

    print("\n" + "=" * 70)
    print(f"Saved dataset: {output_path}")
    print(f"Flow-field array shape: {Y.shape}")
    print(f"Velocity array shape: {X.shape}")
    print(f"Mask counts unique: {sorted(set(mask_counts.tolist()))}")
    print(f"Metadata: {metadata_path}")
    print(f"Report: {report_csv_path}")
    print(f"Failures: {len(failures)}")
    print("=" * 70)


if __name__ == "__main__":
    main()
