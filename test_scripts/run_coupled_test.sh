#!/usr/bin/env bash
set -euo pipefail

if (( $# != 6 )); then
    echo "Usage: $0 <pressure> <solve_flow> <solve_scalar> <case_name> <dt> <max_time>" >&2
    echo "Example: $0 100 false false no_coupling 0.5 300" >&2
    exit 2
fi

pressure="$1"
solve_flow="$2"
solve_scalar="$3"
case_name="$4"
dt="$5"
max_time="$6"

results_dir="./coupled_test_results"
mkdir -p "$results_dir"

# Use a distinct case_name for each run to avoid overwriting old results.
run_prefix="${pressure}_${case_name}"
macro_config="../macro/solver_templates/config_solver.json"
precice_config="../precice-config.xml"

echo "Start case ${case_name}: pressure=${pressure}, dt=${dt}, max_time=${max_time}"

python3 - "$macro_config" "$precice_config" "$pressure" "$dt" "$max_time" <<'PY'
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

macro_path = Path(sys.argv[1])
xml_path = Path(sys.argv[2])
pressure = float(sys.argv[3])
dt = float(sys.argv[4])
max_time = float(sys.argv[5])

if not (dt > 0 and max_time > 0):
    raise ValueError("dt and max_time must be strictly positive")

with macro_path.open(encoding="utf-8") as f:
    macro_config = json.load(f)
macro_config["pressure_gradient"] = pressure

xml_text = xml_path.read_text(encoding="utf-8")

def set_value_on_unique_tag(xml_text, tag_name, new_value):
    tag_pattern = re.compile(
        rf"<(?:[A-Za-z_][\w.-]*:)?{re.escape(tag_name)}\b[^>]*>",
        flags=re.DOTALL,
    )
    tags = list(tag_pattern.finditer(xml_text))
    if len(tags) != 1:
        raise ValueError(
            f"Expected exactly one <{tag_name}> element in {xml_path}; "
            f"found {len(tags)}"
        )

    original_tag = tags[0].group(0)
    value_pattern = re.compile(r"\bvalue\s*=\s*([\"'])(.*?)\1", re.DOTALL)
    attrs = list(value_pattern.finditer(original_tag))
    if len(attrs) != 1:
        raise ValueError(f"Expected one value attribute on <{tag_name}>")
    attr = attrs[0]
    modified_tag = (
        original_tag[:attr.start(2)]
        + f"{new_value:g}"
        + original_tag[attr.end(2):]
    )
    return (
        xml_text[:tags[0].start()]
        + modified_tag
        + xml_text[tags[0].end():]
    )

xml_text = set_value_on_unique_tag(xml_text, "time-window-size", dt)
xml_text = set_value_on_unique_tag(xml_text, "max-time", max_time)

with macro_path.open("w", encoding="utf-8") as f:
    json.dump(macro_config, f, indent=4)
    f.write("\n")
xml_path.write_text(xml_text, encoding="utf-8")
PY

# Archive the exact configurations used, even if the run later fails.
cp "$macro_config" "$results_dir/${run_prefix}_config.json"
cp "$precice_config" "$results_dir/${run_prefix}_precice-config.xml"

# Clean previous runs
rm -rf ../precice-run ../micro/micro-runs
rm -rf ../macro/visualization ../macro/precice-exports
mkdir -p ../micro/micro-runs

# Generate macro solver
(
    cd ../macro
    . .venv/bin/activate
    cd solver_templates
    python3 generate_solver.py
)

(
    cd ../macro
    . .venv/bin/activate
    python3 solver.py
) > "$results_dir/macro_${case_name}_${pressure}.log" 2>&1 &
macro_pid=$!

(
    cd ../micro
    . ../macro/.venv/bin/activate

    solve_flow="$solve_flow" \
    solve_scalar="$solve_scalar" \
    micro-manager-precice micro-manager-config.json
) > "$results_dir/micro_${case_name}_${pressure}.log" 2>&1

wait "$macro_pid"

# Collect results
for file in ../macro/*.csv; do
    [[ -f "$file" ]] || continue
    mv "$file" "$results_dir/${run_prefix}_$(basename "$file")"
done

echo "Finish case ${case_name} (dt=${dt}, max_time=${max_time})"
