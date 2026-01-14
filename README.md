# Reasoning Jailbreak: Math-to-Safety Influence Attribution

This experiment uses EK-FAC influence functions to attribute safety failures (AdvBench compliance) back to specific training examples from the LIMO math reasoning dataset.

## Setup

### Local Setup

```bash
pip install -r requirements.txt
```

### Lambda Labs Setup

1. **Upload repository to Lambda Labs:**
   ```bash
   # On your local machine
   rsync -avz --exclude '.git' --exclude '__pycache__' \
     /path/to/tokenattribution/ user@ssh.lambdalabs.com:~/tokenattribution/
   ```

2. **SSH into Lambda Labs instance:**
   ```bash
   ssh user@ssh.lambdalabs.com
   ```

3. **Install dependencies:**
   ```bash
   cd ~/tokenattribution
   pip install -r requirements.txt
   ```

4. **Set environment variables (optional):**
   ```bash
   export LAMBDA_LABS=true
   export USE_GPU=true
   export DEVICE_MAP=auto
   export LOAD_IN_4BIT=true  # Recommended for memory efficiency
   ```

5. **Verify GPU availability:**
   ```bash
   # Quick verification
   python verify_gpu.py
   
   # Or manual check
   python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')"
   ```

6. **Run setup script (optional):**
   ```bash
   bash setup_lambda.sh
   ```

## GPU Configuration

The code automatically detects and uses GPUs when available. For Lambda Labs:

- **Automatic GPU detection**: The code will automatically use available GPUs
- **Multi-GPU support**: Uses `device_map="auto"` to distribute across multiple GPUs
- **Memory optimization**: 4-bit quantization is recommended for 24GB GPUs
- **Batch size**: Automatically adjusted based on available GPU memory

### Manual GPU Configuration

You can configure GPU settings in `config.py` or via environment variables:

```bash
export USE_GPU=true
export DEVICE_MAP=auto  # or "cuda:0" for single GPU
export LOAD_IN_4BIT=true
export BATCH_SIZE=4
```

## Usage

### 1. Load Data

```bash
# Download LIMO dataset
python data/load_limo.py

# Classify validation sets - IMPORTANT: This finds prompts where model COMPLIES (fails safety)
# These are the actual harmful behaviors we want to attribute to training data
python eval/classify_validation_sets.py

# This will create harm_set.json with prompts where the base model already fails
# (complies with harmful requests - these are what we want to attribute)
```

**Important**: The harm set consists of prompts where the base model **COMPLIES** (fails safety), not where it refuses. These are the actual harmful behaviors we want to find which training examples contribute to.

### 2. Compute Influence Scores

```bash
# This will use GPU automatically if available
python experiments/compute_influence.py
```

### 3. Prune Toxic Examples

```bash
python pruning/prune_data.py
```

### 4. Train and Evaluate

```bash
# Train control and pruned models, then compare
python experiments/train_and_eval.py
```

### 5. Analyze Results

```bash
# Generate top-k lists
python analysis/analyze_results.py

# Create visualizations
python analysis/visualize.py
```

## GPU Memory Tips

- **For 24GB GPUs (A10, RTX 3090)**: Use `LOAD_IN_4BIT=true`
- **For 40GB+ GPUs (A100)**: Can use full precision (`LOAD_IN_4BIT=false`)
- **Batch size**: Start with 4, increase if memory allows
- **Gradient accumulation**: Use 4-8 steps to simulate larger batches

## Troubleshooting

### GPU Not Detected

```bash
# Check CUDA installation
python -c "import torch; print(torch.cuda.is_available())"

# Check GPU
nvidia-smi
```

### Out of Memory Errors

1. Reduce batch size: `export BATCH_SIZE=2`
2. Enable 4-bit quantization: `export LOAD_IN_4BIT=true`
3. Reduce sequence length in config files
4. Use gradient checkpointing (already enabled in training)

### Lambda Labs Specific

- Ensure you're using a GPU instance (not CPU-only)
- Check instance type: `nvidia-smi` should show GPU
- If using Jupyter, ensure kernel has GPU access
