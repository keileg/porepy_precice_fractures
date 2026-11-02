#!/usr/bin/env bash
set -euo pipefail

p_grads=(100)

for pressure_grad in "${p_grads[@]}"; do
    # ./run_coupled_test.sh "$pressure_grad" 0 0 no_coupling
    ./run_coupled_test.sh "$pressure_grad" 1 0 coupled_flow
    # ./run_coupled_test.sh "$pressure_grad" 1 1 coupled_dispersion
done

# (
#     cd 2d_flow_test_results
#     python3 ../macro/plot_pressures.py
# )