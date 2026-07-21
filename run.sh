#!/bin/bash

DATASET="Pubmed"
DEVICE_ID="1"

MAX_JOBS=5  #

LOG_DIR="experiment_logs_${DATASET}"
mkdir -p "$LOG_DIR"

echo "Starting experiments with max $MAX_JOBS parallel jobs"

declare -a PIDS

for alpha in 0.2 0.4 0.6 0.8 1.0; do
    for beta in 0.2 0.4 0.6 0.8 1.0; do
        LOG_FILE="$LOG_DIR/${DATASET}_alpha_${alpha}_beta_${beta}.log"
        
        echo "Starting: alpha=$alpha, beta=$beta"
        

        python main.py --dataset $DATASET --device_id $DEVICE_ID --alpha $alpha --beta $beta > "$LOG_FILE" 2>&1 &
        

        PIDS+=($!)
        echo "  PID: $!"
        

        if [ ${#PIDS[@]} -ge $MAX_JOBS ]; then
            echo "  Waiting for a job to complete..."
            wait -n

            for i in "${!PIDS[@]}"; do
                if ! kill -0 "${PIDS[i]}" 2>/dev/null; then
                    unset "PIDS[i]"
                fi
            done
            PIDS=("${PIDS[@]}")  
            echo "  Job completed, running: ${#PIDS[@]}"
        fi
        
        echo ""
    done
done

echo "Waiting for all remaining jobs..."
wait

echo "All experiments completed!"