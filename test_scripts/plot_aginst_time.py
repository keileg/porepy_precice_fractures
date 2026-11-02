from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

plots = ["BTC", "pressure"]
xLabels = ["Time (s)", "x (m)"]
yLabels = ["Flux-averaged tracer fraction", "Pressure (Pa)"]
xColumns = ["time_s", "x"]
yColumns = ["tracer_fraction_flux_averaged", "pressure"]

# Folder containing the CSV files
folder = Path("./coupled_test_results")

for j, to_plot in enumerate(plots):
    # Find all files matching breakthrough_curve*.csv
    files = sorted(folder.glob(f"*{to_plot}*.csv"))

    fig, ax = plt.subplots(figsize=(6, 4))

    for i, file in enumerate(files):
        if "coupled_dispersion" in file.stem:
            label = "Coupled flow and dispersion"
            line = "-"
        elif "coupled_flow" in file.stem:
            label = "Coupled flow"
            line = "-"
        elif "no_coupling" in file.stem:
            label = "No coupling"
            line = "--"
        else:
            label = file.stem
        df = pd.read_csv(file)
        ax.plot(
            df[xColumns[j]],
            df[yColumns[j]],
            linestyle=line,
            label=label,
            linewidth=1,
            markersize=2
        )

    ax.set_ylabel(yLabels[j])
    ax.set_xlabel(xLabels[j])
    # ax.legend(["Numerical diffusion", "Molecular diffusion", "With Dispersion"])
    ax.legend()

    # ax.set_xlim(0, 100)
    # ax.set_ylim(0, 1.02)

    ax.grid(True, alpha=0.25)

    fig.tight_layout()

    out = f"./coupled_test_results/{to_plot}_comparison.pdf"
    fig.savefig(out, dpi=300, bbox_inches="tight")
