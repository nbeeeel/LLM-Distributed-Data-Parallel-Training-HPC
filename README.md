# TinyLlama Distributed Training Project

## Overview
This project implements distributed training for the **TinyLlama-1.1B-Chat-v1.0** model using **PyTorch Fully Sharded Data Parallelism (FSDP)** across multiple nodes with NVIDIA GPUs.  
The implementation is designed for **high-performance computing (HPC)** environments using **SLURM** for job scheduling and **NCCL** for GPU communication.

## Features
- **Distributed Training**: Utilizes PyTorch FSDP for efficient multi-node, multi-GPU training  
- **Mixed Precision Training**: Configured for optimal memory usage and performance  
- **Gradient Checkpointing**: Reduces memory footprint during training  
- **Custom Dataset Handling**: Processes JSONL-formatted text data  
- **Comprehensive Logging**: Detailed logging of training progress and system resources  
- **Checkpoint Saving**: Supports both sharded FSDP checkpoints and HuggingFace format  
- **Error Handling**: Robust error handling and timeout mechanisms  
- **SLURM Integration**: Optimized for HPC cluster environments  

## Requirements

### Hardware
- Multiple nodes with NVIDIA GPUs  
- Ethernet network connectivity between nodes  

### Software
- Python 3.8+  
- PyTorch 2.0+  
- Transformers (HuggingFace)  
- NCCL  
- SLURM job scheduler  
- CUDA 11.7+ (matching PyTorch version)  

### Environment
- Configured virtual environment (e.g., `/mnt/lustre/user/llm-env`)  
- Pre-trained **TinyLlama-1.1B-Chat-v1.0** model  
- Dataset in JSONL format  
├── Train.slurm                     # SLURM job script <br>
├── Data_Parallel_6Node_Training.py # Main training script <br>
├── README.md                       # Documentation <br>
├── /mnt/lustre/user/user/ <br>
│   ├── TinyLlama-1.1B-Chat-v1.0/   # Model directory <br>
│   ├── data/                       # Dataset directory <br>
│   └── llm-env/                    # Virtual environment <br>

### 🚀 Quickstart
## 1. Clone Repository
git clone <repository-url>
cd <repository-directory>

#### 2. Prepare Dataset

Place train.jsonl, validation.jsonl, test.jsonl into:
/mnt/lustre/user/user/data/

Each entry must contain a text field.

#### 3. Download Model
from transformers import AutoModelForCausalLM
model = AutoModelForCausalLM.from_pretrained("TinyLlama/TinyLlama-1.1B-Chat-v1.0")

#### 4. Run Training
sbatch Train.slurm


### Logs:

tinyllama_training_<job_id>.out → training progress

tinyllama_training_<job_id>.err → error logs

## 💾 Output

- FSDP Sharded Checkpoints → /mnt/lustre/user/user/TinyLlama-1.1B-Chat-v1.0/fsdp_checkpoint/sharded_checkpoint/

- HuggingFace Format → /mnt/lustre/user/user/TinyLlama-1.1B-Chat-v1.0/fsdp_checkpoint/huggingface_model/

## ⚙️ Training Configuration
 
- Batch size / GPU: 2

- Gradient accumulation: 4

- Effective batch size = 2 × 4 × <nodes>

- Learning rate: 5e-6

- Warmup steps: 50

- Epochs: 1 (configurable)

- Max sequence length: 1024

## 🛠️ Troubleshooting

- NCCL errors → set NCCL_IB_DISABLE=1, check network interfaces

- Timeouts → increase --time in SLURM

- Out of memory → reduce batch size / enable checkpointing

- Debugging → use NCCL_DEBUG=INFO and TORCH_DISTRIBUTED_DEBUG=INFO

## 🤝 Contributing

- Fork the repo

- Create a feature branch

- Submit a pull request
