#!/usr/bin/env bash
set -euo pipefail

pressure="$1"
solve_flow="$2"
solve_scalar="$3"
case_name="$4"

results_dir="./coupled_test_results"
mkdir -p "$results_dir"

# Update configuration and generate solver
python3 - "$pressure" <<'PY'
import json
import sys

path = "../macro/solver_templates/config_solver.json"

with open(path) as f:
    config = json.load(f)

config["pressure_gradient"] = float(sys.argv[1])

with open(path, "w") as f:
    json.dump(config, f, indent=4)
PY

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

# Run macro
(
    cd ../macro
    . .venv/bin/activate
    python3 solver.py
) > "$results_dir/macro_${case_name}_${pressure}.log" 2>&1 &

macro_pid=$!

# Run micro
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
    cp "$file" "$results_dir/${pressure}_${case_name}_$(basename "$file")"
done

cp "../macro/solver_templates/config_solver.json" \
   "$results_dir/${pressure}_${case_name}_config.json"