import json
from pathlib import Path

from jinja2 import Environment, FileSystemLoader


root = Path(__file__).resolve().parent
config = json.loads((root / "config_solver.json").read_text())
mesh_config = config["mesh"]

# Load the template
env = Environment(loader=FileSystemLoader(root))
template = env.get_template("template.py")

# fill in config
output = template.render(
    coupled=config["coupled"],
    dispersion=config["couple_with_dispersion"],
    mesh=mesh_config,
    dimension=mesh_config["geometry_dimension"],
    mbox=mesh_config["matrix_bounding_box"],
    fbox=mesh_config["frac_bounding_box"],
    mesh_size=mesh_config["mesh_size"],
    p_grad=config["pressure_gradient"],
    write_to_csv=config["write_to_csv"],
)

(root.parent / "solver.py").write_text(output)
