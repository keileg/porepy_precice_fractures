#!/usr/bin/env bash

set -ex

# cleanup

rm -fr precice-run
rm -fr micro/micro-runs/*
rm -fr macro/visualization
rm -fr macro/precice-exports

# run

( cd macro && . .venv/bin/activate && python3 2D.py > porepy.log 2>&1) &

(
    cd micro
    . ../macro/.venv/bin/activate
    solve_flow=1 \
    solve_scalar=0 \
    micro-manager-precice micro-manager-config.json > micro.log 2>&1
)
