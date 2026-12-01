#!/bin/bash
set -euo pipefail

DATASET=${1:-MOLT-4}

METHODS=(
    mag_shortest_path_distance
    mag_diffusion_distance
    # netlsd
    # graph2
    # feather
    #kernel_shortest_path
    # #kernel_pyramid_match
    # #kernel_neighborhood_hash
    # #kernel_weisfeiler_lehman
    #kernel_core_framework
    # #kernel_weisfeiler_lehman_optimal_assignment
    # toper_degree
    # toper_popularity
    # toper_fricci
    # #toper_oricci
    # #toper_closeness
    # spectral_zoo
)

mkdir -p logs

for METHOD in "${METHODS[@]}"; do
    echo "Running method '$METHOD' on dataset '$DATASET'"
    uv run python embeddings.py --dataset "$DATASET" --method "$METHOD"
done
