VERSIONS=("v1" "v2" "v3" "v4" "v5" "v6")
SEQS=(60 120 180)
SCALLERS=("min_max" "z_score" "robust")
CLUSTERS=("K1" "K2" "K3")

# Variable to store the last job ID for dependency chaining across SEQ/VERSION batches
LAST_BATCH_JOB_ID=""

# Loop over SEQS and VERSIONS sequentially
# for SEQ in "${SEQS[@]}"; do
#     for VERSION in "${VERSIONS[@]}"; do
#         # Array to store job IDs for the current batch (3 clusters * 4 scallers)
#         declare -A CURRENT_BATCH_JOB_IDS

#         # Launch 3 * 4 jobs for the current SEQ and VERSION
#         for CLUSTER in "${CLUSTERS[@]}"; do
#             for SCALLER in "${SCALLERS[@]}"; do
#                 JOB_NAME="Att${CLUSTER}${SEQ}${VERSION}${SCALLER}"

#                 # If there's no previous batch job ID, submit without dependency
#                 if [ -z "$LAST_BATCH_JOB_ID" ]; then
#                     JOB_ID=$(sbatch -A dhq@v100 --job-name="$JOB_NAME" launch_new_training_attention.slurm "$CLUSTER" "$VERSION" "$SCALLER" "$SEQ" | awk '{print $4}')
#                 else
#                     # Depend on the last job of the previous batch
#                     JOB_ID=$(sbatch -A dhq@v100 --job-name="$JOB_NAME" --dependency=afternotok:$LAST_BATCH_JOB_ID --kill-on-invalid-dep=yes launch_new_training_attention.slurm "$CLUSTER" "$VERSION" "$SCALLER" "$SEQ" | awk '{print $4}')
#                 fi

#                 # Store the job ID in the current batch
#                 CURRENT_BATCH_JOB_IDS["$JOB_NAME"]=$JOB_ID
#                 echo "Submitted job $JOB_NAME with Job ID $JOB_ID"
#             done
#         done

#         # Update LAST_BATCH_JOB_ID to the last job ID of the current batch
#         # Pick any job ID from this batch (e.g., the last one submitted) as the dependency point
#         LAST_BATCH_JOB_ID=${CURRENT_BATCH_JOB_IDS["Att${CLUSTERS[-1]}${SEQ}${VERSION}${SCALLERS[-1]}"]}
#     done
# done

# Check if arrays are populated
for arr in SEQS VERSIONS CLUSTERS SCALLERS; do
    if [ ${#arr[@]} -eq 0 ]; then
        echo "Error: $arr array is empty"
        exit 1
    fi
done

# Check if Slurm script exists
SLURM_SCRIPT="launch_new_training_attention.slurm"
if [ ! -f "$SLURM_SCRIPT" ]; then
    echo "Error: $SLURM_SCRIPT not found"
    exit 1
fi

# Launch jobs
for SEQ in "${SEQS[@]}"; do
    for VERSION in "${VERSIONS[@]}"; do
        for CLUSTER in "${CLUSTERS[@]}"; do
            for SCALLER in "${SCALLERS[@]}"; do
                JOB_NAME="Att${CLUSTER}${SEQ}${VERSION}${SCALLER}"
                echo "Submitting $JOB_NAME"
                sbatch -A dhq@v100 --job-name="$JOB_NAME" "$SLURM_SCRIPT" "$CLUSTER" "$VERSION" "$SCALLER" "$SEQ" || {
                    echo "Failed to submit $JOB_NAME"
                }
            done
        done
    done
done