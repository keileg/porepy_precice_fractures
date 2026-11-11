from __future__ import annotations

from pathlib import Path

import numpy as np
import porepy as pp
import precice

from porepy.compositional.compositional_mixins import CompositionalVariables
from porepy.models.compositional_flow import ComponentMassBalanceEquations
from porepy.models.fluid_mass_balance import SinglePhaseFlow
from porepy.applications.material_values.fluid_values import water
from porepy.models.compositional_flow import (
    BoundaryConditionsMulticomponent,
    InitialConditionsFractions,
)

{% if coupled %}
from solver_templates.functions.operator_on_ff_face import *
from solver_templates.functions.couple_mixin import *
{% endif %}
from solver_templates.functions.write_csvs import *

class ApertureProfile:
    aperture_mode = "{{ mesh.aperture }}"
    mean_aperture = {{ mesh.aperture_base_value }}
    aperture_amplitude = {{ mesh.aperture_amplitude }}
    lengths = {{ fbox }}

    def grid_aperture(self, grid: pp.Grid) -> np.ndarray:
        x = grid.cell_centers[0]
        y = grid.cell_centers[1]
        fx = np.sin(np.pi * (x - self.lengths[0]) / (self.lengths[1] - self.lengths[0]))
        fy = np.sin(np.pi * (y - self.lengths[2]) / (self.lengths[3] - self.lengths[2]))
        modes = {
            "constant": 0.0,
            "vary_in_x": fx,
            "vary_in_y": fy,
            "vary_in_xy": fx * fy,
        }
        return self.mean_aperture * (1.0 + self.aperture_amplitude * modes[self.aperture_mode]) * np.ones(grid.num_cells)

    def specific_volume(self, grids: pp.GridLikeSequence) -> pp.ad.Operator:
        if len(grids) == 0:
            return pp.wrap_as_dense_ad_array(0.0, size=0)
        # 2D: the domain itself represents a fracture. 3D: only fracture grids.
        if all(isinstance(g, pp.Grid) and g.dim == 2 for g in grids):
            values = np.concatenate([self.grid_aperture(g) for g in grids])
            return pp.wrap_as_dense_ad_array(
                values, size=values.size, name="fracture_specific_volume"
            )
        return super().specific_volume(grids)

{% if dimension == 3 %}
class ModifiedGeometry(ApertureProfile):
    mesh_size = np.array({{ mesh_size }}, dtype=float)[0]
    fracture_points = np.array(
        [
            [{{ fbox[0] }}, {{ fbox[1] }}, {{ fbox[1] }}, {{ fbox[0] }}],
            [{{ fbox[2] }}, {{ fbox[2] }}, {{ fbox[3] }}, {{ fbox[3] }}],
            [{{ fbox[4] }}, {{ fbox[4] }}, {{ fbox[5] }}, {{ fbox[5] }}],
        ], dtype=float,
    )

    def set_domain(self) -> None:
        self._domain = pp.Domain(bounding_box={
            "xmin": {{ mbox[0] }}, "xmax": {{ mbox[1] }},
            "ymin": {{ mbox[2] }}, "ymax": {{ mbox[3] }},
            "zmin": {{ mbox[4] }}, "zmax": {{ mbox[5] }},
        })

    def set_fractures(self) -> None:
        points = self.units.convert_units(self.fracture_points, "m")
        self._fractures = [pp.PlaneFracture(points)]

    def grid_type(self) -> str:
        return self.params.get("grid_type", "cartesian")

    def meshing_arguments(self) -> dict:
        return {"cell_size": self.units.convert_units(self.mesh_size, "m")}

{% else %}
class ModifiedGeometry(ApertureProfile):
    def set_geometry(self) -> None:
        bounds = {
            "xmin": {{ fbox[0] }}, "xmax": {{ fbox[1] }},
            "ymin": {{ fbox[2] }}, "ymax": {{ fbox[3] }},
        }
        self._domain = pp.Domain(bounding_box=bounds)
        grid = pp.CartGrid(
            nx=np.array([int(({{ fbox[1] }}-{{ fbox[0] }})/{{ mesh_size[0] }}),  int(({{ fbox[3] }}-{{ fbox[2] }})/{{ mesh_size[1] }})]),
            physdims=np.array([{{ fbox[1] }}-{{ fbox[0] }}, {{ fbox[3] }}-{{ fbox[2] }}]),
        )
        self.mdg = pp.MixedDimensionalGrid()
        self.mdg.add_subdomains(grid)
        self.mdg.compute_geometry()
        self.mdg.set_boundary_grid_projections()
        self.nd = 2

{% endif %}

class TracerFluid:
    def get_components(self) -> Sequence[pp.FluidComponent]:
        component_1 = pp.FluidComponent(**water)
        component_2 = pp.FluidComponent(name="tracer")
        return [component_1, component_2]


class TracerIC(InitialConditionsFractions):
    def ic_values_pressure(self, sd: pp.Grid) -> np.ndarray:
        return self.reference_variable_values.pressure * np.ones(sd.num_cells)

    def ic_values_overall_fraction(
        self, component: pp.Component, sd: pp.Grid
    ) -> np.ndarray:
        assert component.name == "tracer", "Only the tracer is independent."
        return np.zeros(sd.num_cells)


class TracerBC(BoundaryConditionsMulticomponent):
    def bc_type_darcy_flux(self, sd: pp.Grid) -> pp.BoundaryCondition:
        """Assign Dirichlet to the west and east boundaries. The rest are Neumann by
        default."""
        domain_sides = self.domain_boundary_sides(sd)
        bc = pp.BoundaryCondition(sd, domain_sides.west + domain_sides.east, "dir")
        return bc

    def bc_values_pressure(self, bg: pp.BoundaryGrid) -> np.ndarray:
        """Zero bc value on top and bottom, p_l on west side, p_r on east side."""
        domain_sides = self.domain_boundary_sides(bg)
        values = np.zeros(bg.num_cells)
        # See section on scaling for explanation of the conversion.
        values[domain_sides.west] = self.units.convert_units({{ p_grad }}*({{ mbox[1] }} - {{ mbox[0]}}), "Pa")
        values[domain_sides.east] = self.units.convert_units(0, "Pa")
        return values

    def bc_values_overall_fraction(
        self, component: pp.Component, bg: pp.BoundaryGrid
    ) -> np.ndarray:
        """Inject tracer at the west inlet."""

        z = np.zeros(bg.num_cells)

        assert component.name == "tracer", "Only the tracer is independent."

        domain_sides = self.domain_boundary_sides(bg)
        if self.time_manager.time < 5:
            z[domain_sides.west] = (
                1.0  # * (bg.cell_centers[1, domain_sides.west] <= 0.55) * (bg.cell_centers[1, domain_sides.west] >= 0.45)
            )
        return z

{% if coupled %}
class SinglePhaseFlowGeometry(
    ModifiedGeometry,
    TracerFluid,
    CompositionalVariables,
    FaceDispersionMixin,
    ComponentMassBalanceEquations,
    TracerIC,
    TracerBC,
    pp.constitutive_laws.CubicLawPermeability,
    FaceTransmissibilityFluxMixin,
    LinearProblemMixin,
    SinglePhaseFlow,
):
    pass


fluid_constants = pp.FluidComponent(viscosity=1e-3, density=1000.0)
solid_constants = pp.SolidConstants(
    permeability=1e-10, normal_permeability=1e-2, residual_aperture=0.001
)
material_constants = {"fluid": fluid_constants, "solid": solid_constants}
model_params = {
    "material_constants": material_constants,
}
model = SinglePhaseFlowGeometry(model_params)
model.prepare_simulation()

participant = precice.Participant("Macro", "../precice-config.xml", 0, 1)

sd = model.mdg.subdomains(dim=2)[0]
coupling_faces, coords = coupling_faces_and_coords(sd)
coupling_face_widths = sd.face_areas[coupling_faces]
vertex_ids = participant.set_mesh_vertices("Macro-Mesh", coords)
participant.initialize()
tracer_component = next(
    component for component in model.fluid.components if component.name == "tracer"
)

if model.nd == 2:
    fracture_sd = model.mdg.subdomains(dim=2)[0]
    geometry_sd = fracture_sd
else:
    fracture_sd = model.mdg.subdomains(dim=2)[0]
    geometry_sd = model.mdg.subdomains(dim=3)[0]

writers = []
{% if write_to_csv.Pressure_along_midline %}
writers.append(
    MidlinePressure(
    model,
    "pressure_midline.csv",
    subdomain=fracture_sd,
))
{% endif %}
{% if write_to_csv.Pressure_along_transverse %}
writers.append(
    TransversePressure(
    model,
    "pressure_trans.csv",
    subdomain=fracture_sd,
))
{% endif %}
{% if dimension == 2 %}
    {% if write_to_csv.BTC_at_fracture_end or write_to_csv.BTC_at_geometry_end %}
writers.append(BreakthroughCurve(
    model,
    tracer_component,
    "BTC_2D.csv",
    subdomain=fracture_sd,
))
    {% endif %}
{% else %}
    {% if write_to_csv.BTC_at_fracture_end %}
writers.append(FractureTipBTC(
    model,
    tracer_component,
    "BTC_fracture_end.csv",
    subdomain=fracture_sd,
))
    {% endif %}
    {% if write_to_csv.BTC_at_geometry_end %}
writers.append(BreakthroughCurve(
    model,
    tracer_component,
    "BTC_geometry_end.csv",
    subdomain=geometry_sd,
))
    {% endif %}
{% endif %}

for subdomain in model.mdg.subdomains():
    data = model.mdg.subdomain_data(subdomain)
    pp.set_solution_values(
        name=model.face_transmissibility_cpl,
        values=np.ones(subdomain.num_faces),
        data=data,
        iterate_index=0,
    )
    pp.set_solution_values(
        name=model.face_transmissibility_no_cpl,
        values=np.zeros(subdomain.num_faces),
        data=data,
        iterate_index=0,
    )
    {% if dispersion %}
    pp.set_solution_values(
        name=model.face_dispersion_cpl,
        values=np.zeros(subdomain.num_faces),
        data=data,
        iterate_index=0,
    )
    {% endif %}

fracture_cell_aperture = model.equation_system.evaluate(model.aperture([sd]))
aperture_cpl = face_average_from_cells(sd, coupling_faces, fracture_cell_aperture)
pressure = model.equation_system.evaluate(model.pressure([sd]))
pressure_grad = get_pressure_grad(sd, coupling_faces, pressure)
tracer_fraction = model.equation_system.evaluate(tracer_component.fraction([sd]))
tracer_fraction_grad = get_face_scalar_grad(sd, coupling_faces, tracer_fraction)

solver = pp.LinearSolver({})

while participant.is_coupling_ongoing():
    if participant.requires_writing_checkpoint():
        pass

    dt = participant.get_max_time_step_size()
    model.time_manager.dt = dt
    model.ad_time_step.set_value(dt)
    model.update_all_boundary_conditions()  # switch tracer injection off after given time period

    # The received flux values are volumetric fluxes per width
    # (total_phi [m^3/s] / micro width). Multiply by the PorePy fracture face
    # length to get an integrated macro face flux.
    read_flux_per_width = participant.read_data("Macro-Mesh", "flux", vertex_ids, dt)
    read_flux = (
        model.fluid.reference_component.viscosity
        * read_flux_per_width
        * coupling_face_widths
    )

    valid = np.isfinite(read_flux) & np.isfinite(pressure_grad)
    valid &= np.abs(pressure_grad) > 1e-20

    face_transmissibility = np.zeros(sd.num_faces)
    face_transmissibility[coupling_faces[valid]] = (
        read_flux[valid] / pressure_grad[valid]
    )

    face_mask = np.zeros(sd.num_faces)
    face_mask[coupling_faces[valid]] = 1.0

    pp.set_solution_values(
        name=model.face_transmissibility_cpl,
        values=face_transmissibility,
        data=model.mdg.subdomain_data(sd),
        iterate_index=0,
    )
    pp.set_solution_values(
        name=model.face_transmissibility_no_cpl,
        values=face_mask,
        data=model.mdg.subdomain_data(sd),
        iterate_index=0,
    )

    {% if dispersion %}
    # Read in dispersion, convert and write
    read_dispersion = participant.read_data("Macro-Mesh", "dispersion", vertex_ids, dt)
    face_dispersion = np.zeros(sd.num_faces)
    fracture_cell_aperture = model.equation_system.evaluate(model.aperture([sd]))
    face_dispersion[coupling_faces] = (
        fluid_constants.density * aperture_cpl * coupling_face_widths * read_dispersion
    )

    pp.set_solution_values(
        name=model.face_dispersion_cpl,
        values=face_dispersion,
        data=model.mdg.subdomain_data(sd),
        iterate_index=0,
    )

    {% endif %}

    solver.solve(model)

    pressure = model.equation_system.evaluate(model.pressure([sd]))
    pressure_grad = get_pressure_grad(sd, coupling_faces, pressure)
    participant.write_data("Macro-Mesh", "pressure-grad", vertex_ids, pressure_grad)

    tracer_fraction = model.equation_system.evaluate(tracer_component.fraction([sd]))
    tracer_fraction_grad = get_face_scalar_grad(sd, coupling_faces, tracer_fraction)
    participant.write_data(
        "Macro-Mesh", "tracer-fraction-grad", vertex_ids, tracer_fraction_grad
    )

    aperture_cpl = face_average_from_cells(sd, coupling_faces, fracture_cell_aperture)
    participant.write_data("Macro-Mesh", "aperture", vertex_ids, aperture_cpl)

    participant.advance(dt)

    if participant.requires_reading_checkpoint():
        pass
    else:
        model.time_manager.increase_time()
        model.time_manager.increase_time_index()
        model.update_time_step_solution()
        model.save_data_time_step()
        for writer in writers:
            writer.register_time_step()

participant.finalize()
for writer in writers:
    writer.close()

{% else %}
class SinglePhaseFlowGeometry(
    ModifiedGeometry,
    TracerFluid,
    CompositionalVariables,
    ComponentMassBalanceEquations,
    TracerIC,
    TracerBC,
    pp.constitutive_laws.CubicLawPermeability,
    pp.SinglePhaseFlow,
):
    pass

fluid_constants = pp.FluidComponent(viscosity=1.0e-3, density=1000.0)
solid_constants = pp.SolidConstants(
    permeability=1e-10, normal_permeability=1e-8, residual_aperture=0.001
)
material_constants = {"fluid": fluid_constants, "solid": solid_constants}
model_params = {
    "material_constants": material_constants,
    "time_manager": pp.TimeManager(
        schedule=[0.0, 300 * pp.MINUTE],
        dt_init=pp.MINUTE,
        dt_min_max=(0.01 * pp.MINUTE, 10 * pp.MINUTE),
        constant_dt=False,
    ),
}

model = SinglePhaseFlowGeometry(model_params)
pp.ModelRunner(model).run()
for intf, data in model.mdg.interfaces(return_data=True):
    print(data[pp.TIME_STEP_SOLUTIONS][model.interface_darcy_flux_variable])
{% endif %}
