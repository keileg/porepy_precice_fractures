from pathlib import Path
import csv
import math

SOURCE = Path('coupled_test_results')
CASES = ('coupled_dispersion', 'coupled_flow', 'no_coupling')
PLOTS = {
    'BTC': ('time_s', 'tracer_fraction_flux_averaged'),
    'pressure': ('x', 'pressure'),
}


def numeric_rows(file, xcolumn, ycolumn):
    with file.open(newline='', encoding='utf-8-sig') as handle:
        reader = csv.DictReader(handle)
        missing = {xcolumn, ycolumn} - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f'{file}: missing columns {sorted(missing)}')
        values = []
        for row in reader:
            try:
                x, y = float(row[xcolumn]), float(row[ycolumn])
            except (ValueError, TypeError):
                continue
            if math.isfinite(x) and math.isfinite(y):
                values.append((x, y))
        return values


def main():
    for plot, (xcol, ycol) in PLOTS.items():
        data = {}
        candidates = sorted(SOURCE.glob(f'*{plot}*.csv'))
        for case in CASES:
            matches = [f for f in candidates if case in f.stem]
            # 'coupled_flow' is not a substring of 'coupled_dispersion',
            # but require unique files to avoid silently losing a curve.
            if len(matches) > 1:
                raise ValueError(f'{plot}/{case}: multiple files: {matches}')
            data[case] = numeric_rows(matches[0], xcol, ycol) if matches else []


        output = SOURCE / f'{plot}.csv'
        header = [field for case in CASES for field in (f'x_{case}', f'y_{case}')]
        nrows = max(len(values) for values in data.values())
        with output.open('w', newline='', encoding='utf-8') as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            for index in range(nrows):
                row = []
                for case in CASES:
                    if index < len(data[case]):
                        row.extend(data[case][index])
                    else:
                        row.extend(('nan', 'nan'))
                writer.writerow(row)
        print(f'Wrote {output}')


if __name__ == '__main__':
    main()
