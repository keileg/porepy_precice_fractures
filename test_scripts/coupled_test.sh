#!/usr/bin/env bash
set -euo pipefail

p_grads=(200)
dts=(10)
max_ts=(1000)

for i in "${!p_grads[@]}"; do
    pressure_grad="${p_grads[$i]}"
    dt="${dts[$i]}"
    max_t="${max_ts[$i]}"

    # ./run_coupled_simulation.sh "$pressure_grad" 0 0 no_coupling $dt $max_t
    # ./run_coupled_simulation.sh "$pressure_grad" 1 0 coupled_flow $dt $max_t
    ./run_coupled_simulation.sh "$pressure_grad" 1 1 coupled_dispersion $dt $max_t
done
