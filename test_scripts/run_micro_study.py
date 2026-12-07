#!/usr/bin/env python3

from __future__ import annotations

import csv
import argparse
import json
from itertools import product
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from shutil import copy2, copytree

from foamlib import FoamCase, FoamFile
from foamlib.postprocessing.load_tables import functionobject, load_tables

import sys

parent_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(parent_dir))

from micro.helpers.compute_dispersion import breakthrough_properties
from micro.helpers.example_flow.makeFractureSTL import (
    makeFracture,
    make_fitted_from_top_bot,
)

BASE_CASE_FLOW = Path("../micro/helpers/example_flow")
BASE_CASE_SCALAR = Path("../micro/helpers/example_scalar")


@dataclass(frozen=True)
class StudyPoint:
    lx_mm: float
    mean_aperture: float
    factor: float
    nz: int
    pressure_grad: float
    lambda_abs: float
    amplitude: float


@dataclass
class StudyResult:
    lx_mm: float
    mean_aperture: float
    factor: float
    nz: int
    pressure_grad: float
    lambda_abs: float
    amplitude: float
    time_cost: float | None
    flux: float | None
    dispersion: float | None
    status: str


def case_name(point: StudyPoint) -> str:
    return (
        f"lx{point.lx_mm:g}"
        f"_aperture{point.mean_aperture:g}"
        f"_factor{point.factor:g}_nz{point.nz:g}_dp{point.pressure_grad:g}_lmd{point.lambda_abs:g}_amp{point.amplitude:g}"
    )


def run_study_case(
    run_root: Path,
    point: StudyPoint,
) -> StudyResult:
    name = case_name(point)
    case_dir = run_root / name

    if case_dir.exists():
        print(f"Skipping {name}: case directory already exists")

        return StudyResult(
            lx_mm=point.lx_mm,
            mean_aperture=point.mean_aperture,
            factor=point.factor,
            nz=point.nz,
            pressure_grad=point.pressure_grad,
            lambda_abs=point.lambda_abs,
            amplitude=point.amplitude,
            time_cost=None,
            flux=None,
            dispersion=None,
            status="skipped: case directory exists",
        )

    case_dir_flow = case_dir / "flow"
    case_dir_scalar = case_dir / "scalar"
    FoamCase(BASE_CASE_FLOW).clone(case_dir_flow)
    FoamCase(BASE_CASE_SCALAR).clone(case_dir_scalar)

    start_time = time.perf_counter()
    outlet_phi_per_width = None
    micro_dispersion = None

    try:
        fc = FoamCase(case_dir_flow)
        x, y, t, b = makeFracture(
            aperture=point.mean_aperture,  # it uses mm
            shear=1.0,
            disc=0.5,  # Preserves the original fracture generation setting
            roughness=point.amplitude,
            lx=point.lx_mm,
            lambda_abs=point.lambda_abs,
        )
        make_fitted_from_top_bot(
            x, y, t, b, case_dir_flow / "system/blockMeshDict", point.factor, point.nz
        )

        fc[0]["p"].boundary_field["inlet"].value = (
            point.pressure_grad * (point.lx_mm / 1000.0) / 1000.0
        )

        fc.run()

        # read flux am outlet from postprocessing results
        file = functionobject(
            file_name="surfaceFieldValue.dat", folder="outletFlowRate"
        )
        fluxes = load_tables(source=file, dir_name=case_dir_flow)
        flux = fluxes.iloc[-1]["sum(phi)"]  # m^3/s
        outlet_phi_per_width = flux / 0.01

        # read max.(Co) to be used for time step approximation in scalarTransportFoam
        file = functionobject(file_name="volFieldValue.dat", folder="fieldMaxCo")
        maxCo = load_tables(source=file, dir_name=case_dir_flow).iloc[-1]["max(Co)"]

        # copy flow field over
        fs = FoamCase(case_dir_scalar)
        latest_time = fc[-1]
        scalar_zero = fs[0].path
        copy2(latest_time["p"].path, scalar_zero / "p")
        copy2(latest_time["U"].path, scalar_zero / "U")
        copy2(latest_time["phi"].path, scalar_zero / "phi")

        # copy mesh
        scalar_mesh = fs.path / "constant" / "polyMesh"
        copytree(fc.path / "constant" / "polyMesh", scalar_mesh)

        # set time step and end time
        scalar_time_step = 1.0 / maxCo
        with FoamFile(fs.path / "system" / "controlDict") as f:
            f["deltaT"] = scalar_time_step
            f["endTime"] = 5000 * scalar_time_step

        fs.run()

        # read T flux at outlet
        micro_dispersion = breakthrough_properties(
            case_dir_scalar, point.lx_mm / 1000, "outletFlux"
        )

        status = "finished"
    except subprocess.CalledProcessError as exc:
        outlet_phi_per_width = None
        status = f"failed: {' '.join(exc.cmd)}"
    finally:
        time_cost = time.perf_counter() - start_time

    return StudyResult(
        amplitude=point.amplitude,
        lambda_abs=point.lambda_abs,
        lx_mm=point.lx_mm,
        mean_aperture=point.mean_aperture,
        factor=point.factor,
        nz=point.nz,
        pressure_grad=point.pressure_grad,
        flux=outlet_phi_per_width,
        dispersion=micro_dispersion,
        time_cost=time_cost,
        status=status,
    )


def write_summary(path: Path, results: list[StudyResult]) -> None:
    if not results:
        return

    fieldnames = list(asdict(results[0]).keys())
    write_header = not path.exists() or path.stat().st_size == 0

    if path.exists() and path.stat().st_size > 0:
        with path.open(newline="") as f:
            existing_header = next(csv.reader(f), None)
        if existing_header != fieldnames:
            raise ValueError(
                f"Existing summary header in {path} does not match current output fields: "
                f"{existing_header} != {fieldnames}"
            )

    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        for result in results:
            row = asdict(result)

            if row["time_cost"] is not None:
                row["time_cost"] = f"{row['time_cost']:.2f}"

            if row["flux"] is not None:
                row["flux"] = f"{row['flux']:.2e}"

            if row["dispersion"] is not None:
                row["dispersion"] = f"{row['dispersion']:.2e}"

            writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    run_root = Path(config["run_root"])
    run_root.mkdir(parents=True, exist_ok=True)
    (run_root / "study_config.json").write_text(json.dumps(config, indent=2) + "\n")
    summary = run_root / "summary.csv"

    fields = tuple(StudyPoint.__dataclass_fields__)
    for sweep in config["sweeps"]:
        for values in product(*(sweep[field] for field in fields)):
            point = StudyPoint(**dict(zip(fields, values)))
            print(f"Running {case_name(point)}")
            result = run_study_case(run_root, point)
            print(f"  {result.status}")
            if not result.status.startswith("skipped"):
                write_summary(summary, [result])
                print(f"  wrote {summary}")


if __name__ == "__main__":
    main()
