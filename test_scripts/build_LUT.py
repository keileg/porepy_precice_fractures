from pathlib import Path
import numpy as np
import pandas as pd


df = pd.read_csv(Path("LUT/summary.csv"))
df['delta'] = (df['mean_aperture'] / 1000.0).round(9)

p_grid_full = np.linspace(0, 200, 33)
delta_grid_full = np.linspace(0.001, 0.0012, 9).round(9)

expected_p = p_grid_full[1:]  # CSV starts at 6.25; p=0 is inserted below.

def build_grid(value_column):
    table = df.pivot(index='delta', columns='pressure_grad', values=value_column)
    table = table.reindex(index=delta_grid_full, columns=expected_p)
    return np.column_stack([np.zeros(len(delta_grid_full)), table.to_numpy()])


def array_as_code(name, array):
    if array.ndim == 1:
        values = ', '.join(f'{v:.12g}' for v in array)
        return f'{name} = np.array([{values}])\n'
    rows = [
        '    [' + ', '.join(f'{v:.12g}' for v in row) + '],'
        for row in array
    ]
    return f'{name} = np.array([\n' + '\n'.join(rows) + '\n])\n'

df['trans'] = df['flux'] / df['pressure_grad']
trans_grid_full = build_grid('trans')
disp_grid_full = build_grid('dispersion')

output = '\n'.join([
    array_as_code('p_grid_full', p_grid_full),
    array_as_code('delta_grid_full', delta_grid_full),
    array_as_code('trans_grid_full', trans_grid_full),
    array_as_code('disp_grid_full', disp_grid_full),
])
print(output)
