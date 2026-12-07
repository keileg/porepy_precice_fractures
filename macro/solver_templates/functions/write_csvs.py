from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np
import porepy as pp


class BreakthroughCurve:
    """Flux-weighted tracer BTC at a subdomain's external east outlet."""

    def __init__(
        self,
        model: Any,
        tracer_component: Any,
        path: Path,
        *,
        subdomain: pp.Grid,
    ) -> None:
        self.model = model
        self.component = tracer_component
        self.sd = subdomain
        self.faces = np.flatnonzero(model.domain_boundary_sides(subdomain).east)
        if self.faces.size == 0:
            raise ValueError("No east external boundary faces found for BTC.")

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = path.open("w", newline="")
        self.writer = csv.writer(self.file)
        self.writer.writerow(["time_s", "tracer_fraction_flux_averaged"])

    def register_time_step(self) -> None:
        eq = self.model.equation_system
        fluid = np.asarray(eq.evaluate(self.model.fluid_flux([self.sd]))).ravel()
        tracer = np.asarray(
            eq.evaluate(self.model.component_flux(self.component, [self.sd]))
        ).ravel()

        q = float(fluid[self.faces].sum())  # fluid rate
        qc = float(tracer[self.faces].sum())  # tracer rate
        self.writer.writerow(
            [
                float(self.model.time_manager.time),
                qc / q if q > 0 else np.nan,
            ]
        )
        self.file.flush()

    def close(self) -> None:
        self.file.close()


class TipFlux:
    """Write tip values with cells/faces as rows and time steps as columns."""

    def __init__(self, path: Path, y: np.ndarray):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

        self.y = y
        self.times = []
        self.values = []

    def write(self, time: float, values: np.ndarray) -> None:
        self.times.append(float(time))
        self.values.append(np.asarray(values, dtype=float).copy())

        with self.path.open("w", newline="") as f:
            writer = csv.writer(f)

            writer.writerow(["y"] + [f"t={t:g}" for t in self.times])

            for i, yi in enumerate(self.y):
                writer.writerow([float(yi)] + [float(v[i]) for v in self.values])

    def close(self) -> None:
        pass


class FractureTipBTC:
    """Tracer fraction in the last fracture-cell column before the tip."""

    def __init__(self, model, tracer_component, path, *, subdomain):
        self.model = model
        self.component = tracer_component
        self.sd = subdomain

        x = subdomain.cell_centers[0]
        y = subdomain.cell_centers[1]

        # Last fracture-cell column
        cells = np.flatnonzero(np.isclose(x, x.max()))
        y = y[cells]

        self.csv = TipFlux(path, y)
        self.cells = cells

    def register_time_step(self):
        fraction = np.asarray(
            self.model.equation_system.evaluate(self.component.fraction([self.sd]))
        ).ravel()

        self.csv.write(
            self.model.time_manager.time,
            fraction[self.cells],
        )

    def close(self):
        self.csv.close()


class MidlinePressure:
    """Pressure profile along x at the fracture y-midline."""

    def __init__(self, model, path, *, subdomain):
        self.model = model
        self.sd = subdomain
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

        centers = subdomain.cell_centers
        y = centers[1]

        y_mid = 0.5 * (y.min() + y.max())

        distance = np.abs(y - y_mid)

        self.cells = np.flatnonzero(np.isclose(distance, distance.min()))

    def register_time_step(self):
        eq = self.model.equation_system

        pressure = np.asarray(eq.evaluate(self.model.pressure([self.sd]))).ravel()

        x = self.sd.cell_centers[0, self.cells]
        p = pressure[self.cells]

        # Group cells belonging to the same x-coordinate.
        x_rounded = np.round(x, decimals=10)
        unique_x, inverse = np.unique(x_rounded, return_inverse=True)

        # Average pressure across the selected y-rows.
        p_avg = np.bincount(inverse, weights=p) / np.bincount(inverse)

        with self.path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["x", "pressure"])
            writer.writerows(zip(unique_x, p_avg))

    def close(self):
        pass


class TransversePressure:
    """Pressure profile along y at the fracture x-midline."""

    def __init__(self, model, path, *, subdomain):
        self.model = model
        self.sd = subdomain
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

        centers = subdomain.cell_centers
        x = centers[0]

        # x_mid = 0.5 * (x.min() + x.max())
        x_mid = x.max()

        # Select the nearest x-column(s)
        distance = np.abs(x - x_mid)
        self.cells = np.flatnonzero(np.isclose(distance, distance.min()))

    def register_time_step(self):
        eq = self.model.equation_system

        pressure = np.asarray(eq.evaluate(self.model.pressure([self.sd]))).ravel()

        y = self.sd.cell_centers[1, self.cells]
        p = pressure[self.cells]

        # Group cells belonging to the same y-coordinate
        y_rounded = np.round(y, decimals=10)
        unique_y, inverse = np.unique(y_rounded, return_inverse=True)

        # Average pressure across the selected x-columns
        p_avg = np.bincount(inverse, weights=p) / np.bincount(inverse)

        with self.path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["y", "pressure"])
            writer.writerows(zip(unique_y, p_avg))

    def close(self):
        pass
