#!/bin/bash
DHN_IDS=(1 2 3 4 100 101 102 103 104 105 106 108 109 110 111 112 122 133 137)

for DHN_ID in "${DHN_IDS[@]}"; do
    sbatch --job-name=rd$DHN_ID  -A  dhq@v100  launch_reading_dhn.slurm  $DHN_ID
done