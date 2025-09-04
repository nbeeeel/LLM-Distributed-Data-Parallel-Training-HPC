#!/bin/bash
#SBATCH --job-name=tinyllama-training
#SBATCH --nodes=6
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --nodelist=master-node,node01,node02,node03,node04,node05
#SBATCH --time=01:00:00
#SBATCH --output=tinyllama_training_%j.out
#SBATCH --error=tinyllama_training_%j.err

# TinyLlama Distributed Training Test
echo "============================================"
echo "TinyLlama Distributed Training"
echo "Job ID: $SLURM_JOB_ID"
echo "Nodes: $SLURM_JOB_NUM_NODES"
echo "Start time: $(date)"
echo "============================================"

# Kill any existing training processes to prevent conflicts
pkill -f "data_parallel_6node.py" || true

# Set master node address and port
export MASTER_ADDR=192.168.20.15
export MASTER_PORT=29501  # Different port to avoid conflicts

# Launch distributed training with better error handling
srun --mpi=none --kill-on-bad-exit=1 --cpu-bind=v --accel-bind=g bash -c '
    # Define the network interface function inside the srun command
    get_interface() {
        case $1 in
            master-node) echo "ens1f1" ;;
            node01) echo "ens1f1" ;;
            node02) echo "ens1f0np0" ;;
            node03) echo "ens1f1" ;;
            node04) echo "ens1f0" ;;
            node05) echo "ens1f0np0" ;;
            *) echo "ens1f1" ;;
        esac
    }

    # Get node-specific network interface
    NODE_NAME=$(hostname)
    export NCCL_SOCKET_IFNAME=$(get_interface $NODE_NAME)

    # Disable InfiniBand (use Ethernet)
    export NCCL_IB_DISABLE=1

    # Enable NCCL debugging for troubleshooting
    export NCCL_DEBUG=INFO

    # Set additional environment variables for stability
    export NCCL_ASYNC_ERROR_HANDLING=1
    export NCCL_LAUNCH_MODE=PARALLEL
    export TORCH_DISTRIBUTED_DEBUG=INFO
    export PYTHONFAULTHANDLER=1

    # Additional CUDA/PyTorch settings for TinyLlama
    export CUDA_LAUNCH_BLOCKING=0
    export TORCH_SHOW_CPP_STACKTRACES=1

    # Set Python environment
    source /mnt/lustre/nabeel/kamran/llm-env/bin/activate

    # Set distributed environment variables
    export RANK=$SLURM_PROCID
    export WORLD_SIZE=$SLURM_NTASKS
    export LOCAL_RANK=$SLURM_LOCALID

    echo "Starting rank $RANK on $NODE_NAME"

    # Change to working directory
    cd /mnt/lustre/nabeel/kamran/4_data_parallelism_training

    # Launch training script
    timeout 3600 python3 -u data_parallel_6node.py

    # Capture exit code (including timeout)
    EXIT_CODE=${PIPESTATUS[0]}

    if [ $EXIT_CODE -eq 124 ]; then
        echo "ERROR: Training timed out after 60 minutes on rank $RANK"
        exit 124
    elif [ $EXIT_CODE -ne 0 ]; then
        echo "ERROR: Training failed on rank $RANK with exit code $EXIT_CODE"
        exit $EXIT_CODE
    else
        echo "Training script completed successfully on rank $RANK"
    fi
'

# Capture the exit status
TRAINING_EXIT_STATUS=$?

echo "============================================"
echo "Training job completed"
echo "End time: $(date)"
echo "Exit status: $TRAINING_EXIT_STATUS"

# Print final summary
if [ $TRAINING_EXIT_STATUS -eq 0 ]; then
    echo "Training completed successfully!"
    echo "Check outputs:"
    echo "  - tinyllama_training_${SLURM_JOB_ID}.out"
    echo "  - tinyllama_training_${SLURM_JOB_ID}.err"
    echo ""
    echo "Model checkpoints saved in:"
    echo "  - /mnt/lustre/nabeel/kamran/TinyLlama-1.1B-Chat-v1.0/fsdp_checkpoint/sharded_checkpoint/"
    echo "  - /mnt/lustre/nabeel/kamran/TinyLlama-1.1B-Chat-v1.0/fsdp_checkpoint/huggingface_model/"
elif [ $TRAINING_EXIT_STATUS -eq 124 ]; then
    echo "Training timed out"
    echo "Check log files for details."
else
    echo "Training failed!"
    echo "Check error logs for debugging."
fi

echo "============================================"

# Exit with the same status as the training job
exit $TRAINING_EXIT_STATUS