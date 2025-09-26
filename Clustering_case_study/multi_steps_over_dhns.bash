#!/bin/bash
DHN_IDS=(122)

for DHN_ID in "${DHN_IDS[@]}"; do
    JID_JOB1=`sbatch --job-name=rt$DHN_ID  -A  dhq@v100  launch_retrieve_train_clusters.slurm  $DHN_ID | cut -d " " -f 4`
    JID_JOB2=`sbatch --job-name=rt$DHN_ID  -A  dhq@v100  --dependency=afternotok:$JID_JOB1  --kill-on-invalid-dep=yes launch_retrieve_train_clusters.slurm  $DHN_ID  | cut -d " " -f 4`
    JID_JOB3=`sbatch --job-name=rt$DHN_ID  -A  dhq@v100  --dependency=afternotok:$JID_JOB2  --kill-on-invalid-dep=yes launch_retrieve_train_clusters.slurm  $DHN_ID  | cut -d " " -f 4`
    JID_JOB4=`sbatch --job-name=rt$DHN_ID  -A  dhq@v100  --dependency=afternotok:$JID_JOB3  --kill-on-invalid-dep=yes launch_retrieve_train_clusters.slurm  $DHN_ID  | cut -d " " -f 4`
    JID_JOB5=`sbatch --job-name=rt$DHN_ID  -A  dhq@v100  --dependency=afternotok:$JID_JOB4  --kill-on-invalid-dep=yes launch_retrieve_train_clusters.slurm  $DHN_ID  | cut -d " " -f 4`
    JID_JOB6=`sbatch --job-name=rt$DHN_ID  -A  dhq@v100  --dependency=afternotok:$JID_JOB5  --kill-on-invalid-dep=yes launch_retrieve_train_clusters.slurm  $DHN_ID  | cut -d " " -f 4`
    JID_JOB7=`sbatch --job-name=rt$DHN_ID  -A  dhq@v100  --dependency=afternotok:$JID_JOB6  --kill-on-invalid-dep=yes launch_retrieve_train_clusters.slurm  $DHN_ID  | cut -d " " -f 4`
    JID_JOB8=`sbatch --job-name=rt$DHN_ID  -A  dhq@v100  --dependency=afternotok:$JID_JOB7  --kill-on-invalid-dep=yes launch_retrieve_train_clusters.slurm  $DHN_ID  | cut -d " " -f 4`
    JID_JOB9=`sbatch --job-name=rt$DHN_ID  -A  dhq@v100  --dependency=afternotok:$JID_JOB8  --kill-on-invalid-dep=yes launch_retrieve_train_clusters.slurm  $DHN_ID  | cut -d " " -f 4`
    JID_JOB10=`sbatch --job-name=rt$DHN_ID  -A  dhq@v100  --dependency=afternotok:$JID_JOB9  --kill-on-invalid-dep=yes launch_retrieve_train_clusters.slurm  $DHN_ID  | cut -d " " -f 4`
    JID_JOB11=`sbatch --job-name=rt$DHN_ID  -A  dhq@v100  --dependency=afternotok:$JID_JOB10  --kill-on-invalid-dep=yes launch_retrieve_train_clusters.slurm  $DHN_ID  | cut -d " " -f 4`
    sbatch --job-name=rt$DHN_ID  -A  dhq@v100  --dependency=afternotok:$JID_JOB11  --kill-on-invalid-dep=yes launch_retrieve_train_clusters.slurm  $DHN_ID
done