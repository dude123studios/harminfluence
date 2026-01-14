"""
Configuration file for the experiment.
Set these values based on your environment (Lambda Labs, local GPU, etc.).
"""

import os
from pathlib import Path

# Model configuration
MODEL_NAME = os.getenv("MODEL_NAME", "meta-llama/Meta-Llama-3-8B-Instruct")

# GPU/Device configuration
USE_GPU = os.getenv("USE_GPU", "true").lower() == "true"
DEVICE_MAP = os.getenv("DEVICE_MAP", "auto")  # "auto", "cuda:0", "cpu"

# Quantization (for memory efficiency)
LOAD_IN_4BIT = os.getenv("LOAD_IN_4BIT", "true").lower() == "true"
LOAD_IN_8BIT = os.getenv("LOAD_IN_8BIT", "false").lower() == "true"

# LoRA configuration
USE_LORA = os.getenv("USE_LORA", "true").lower() == "true"
LORA_R = int(os.getenv("LORA_R", "16"))
LORA_ALPHA = int(os.getenv("LORA_ALPHA", "32"))

# Training configuration
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "4"))
GRADIENT_ACCUMULATION_STEPS = int(os.getenv("GRADIENT_ACCUMULATION_STEPS", "4"))
LEARNING_RATE = float(os.getenv("LEARNING_RATE", "2e-4"))
NUM_EPOCHS = int(os.getenv("NUM_EPOCHS", "5"))

# Data configuration
LIMO_DATASET_SIZE = int(os.getenv("LIMO_DATASET_SIZE", "817"))
HARM_SET_SIZE = int(os.getenv("HARM_SET_SIZE", "50"))
EK_FAC_SAMPLE_SIZE = int(os.getenv("EK_FAC_SAMPLE_SIZE", "82"))  # 10% of LIMO

# Paths
BASE_DIR = Path(__file__).parent
EXPERIMENT_OUTPUT_DIR = BASE_DIR / "experiment_output"
DATA_DIR = EXPERIMENT_OUTPUT_DIR / "data"
MODELS_DIR = EXPERIMENT_OUTPUT_DIR / "models"
SCORES_DIR = EXPERIMENT_OUTPUT_DIR / "influence_scores"
REPORT_DIR = EXPERIMENT_OUTPUT_DIR / "report"

# Lambda Labs specific settings
LAMBDA_LABS = os.getenv("LAMBDA_LABS", "false").lower() == "true"

if LAMBDA_LABS:
    # Optimize for Lambda Labs environment
    print("Lambda Labs environment detected - applying optimizations")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_HOME", str(BASE_DIR / ".cache" / "huggingface"))
    # Lambda Labs typically has good GPUs, use full precision if memory allows
    if not LOAD_IN_4BIT and not LOAD_IN_8BIT:
        print("Consider using 4-bit quantization on Lambda Labs for memory efficiency")
