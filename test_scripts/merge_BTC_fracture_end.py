from pathlib import Path
import numpy as np
import pandas as pd

# methods = ("no_coupling", "coupled_flow", "coupled_dispersion")
# pGrads = (200, 20)
methods = ("simulation", "LUT_0", "LUT_1", "LUT_2", "LUT_3")
pGrads = (200,)


def main():
    output_csv = []
    headers = []
    y_exist = False
    for pGrad in pGrads:
        for method in methods:
            input_path = Path(
                f"coupled_test_results/{pGrad}_{method}_BTC_fracture_end.csv"
            )
            df = pd.read_csv(input_path)
            if not y_exist:
                output_csv.append(df.iloc[:, 0].to_numpy())
                headers.append("y")
                y_exist = True
            output_csv.append(df.iloc[:, -1].to_numpy())
            headers.append(f"{pGrad}_{method}")
    pd.DataFrame(np.array(output_csv).T, columns=headers).to_csv(
        "coupled_test_results/BTC_fracture_end.csv", index=False
    )


if __name__ == "__main__":
    main()
