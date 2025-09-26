#!/bin/bash
# DHN_IDS=(103 110 112 122 137)
DHN_IDS=(1 2 3 4 100 101 102 103 104 105 106 108 109 111 112 122 133 137)

for DHN_ID in "${DHN_IDS[@]}"; do
    JID_JOB1=`sbatch --job-name=Cl$DHN_ID  -A  dhq@cpu  launch_clustering_dhn.slurm  $DHN_ID | cut -d " " -f 4`
    sbatch --job-name=Cl$DHN_ID  -A  dhq@cpu --dependency=afternotok:$JID_JOB1  --kill-on-invalid-dep=yes  launch_clustering_dhn.slurm  $DHN_ID
done