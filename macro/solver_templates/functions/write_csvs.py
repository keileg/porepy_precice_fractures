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


class FractureTipBTC:
    """Tracer fraction at the tip of internal fracture"""

    def __init__(
        self, model: Any, tracer_component: Any, path: Path, *, subdomain: pp.Grid
    ):
        self.model = model
        self.component = tracer_component
        self.sd = subdomain
        x = subdomain.cell_centers[0]
        # Cells nearest the tip in x; this does not assume the tip is an external BC.
        self.cells = np.flatnonzero(
            np.isclose(x, x.max(), rtol=0, atol=1e-10 * max(1.0, np.ptp(x)))
        )
        if self.cells.size == 0:
            raise ValueError("No fracture tip cells found.")

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = path.open("w", newline="")
        self.writer = csv.writer(self.file)
        self.writer.writerow(["time_s", "tracer_fraction_at_fracture_tip"])

    def register_time_step(self) -> None:
        fraction = np.asarray(
            self.model.equation_system.evaluate(self.component.fraction([self.sd]))
        ).ravel()
        self.writer.writerow(
            [
                float(self.model.time_manager.time),
                float(fraction[self.cells].mean()),
            ]
        )
        self.file.flush()

    def close(self) -> None:
        self.file.close()


class PressureMidline:
    """Write the latest pressure profile along x near the subdomain's y-midline."""

    def __init__(self, model: Any, path: Path, *, subdomain: pp.Grid):
        self.model = model
        self.sd = subdomain
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

        centers = subdomain.cell_centers
        y = centers[1]
        y_mid = 0.5 * (y.min() + y.max())
        distance = np.abs(y - y_mid)
        self.cells = np.flatnonzero(np.isclose(distance, distance.min()))
        self.cells = self.cells[np.argsort(centers[0, self.cells])]

    def register_time_step(self) -> None:
        eq = self.model.equation_system

        p = np.asarray(eq.evaluate(self.model.pressure([self.sd]))).ravel()

        x = self.sd.cell_centers[0, self.cells]
        pressure = p[self.cells]

        # Add left and right boundary pressures
        faces = self.sd.face_centers
        boundary = self.sd.tags["domain_boundary_faces"]
        y_mid = np.mean(self.sd.cell_centers[1, self.cells])

        left = np.flatnonzero(boundary & np.isclose(faces[0], faces[0, boundary].min()))
        right = np.flatnonzero(
            boundary & np.isclose(faces[0], faces[0, boundary].max())
        )

        left = left[np.argmin(np.abs(faces[1, left] - y_mid))]
        right = right[np.argmin(np.abs(faces[1, right] - y_mid))]

        p_faces = np.asarray(eq.evaluate(self.model.pressure_trace([self.sd]))).ravel()

        x = np.r_[faces[0, left], x, faces[0, right]]
        pressure = np.r_[p_faces[left], pressure, p_faces[right]]

        with self.path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["x", "pressure"])
            writer.writerows(zip(x, pressure))

    def close(self) -> None:
        pass
