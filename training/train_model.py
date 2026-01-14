"""
LoRA fine-tuning for language models.
"""

import torch
from transformers import (
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, TaskType
from datasets import Dataset
from typing import Dict, List, Optional
import json
from pathlib import Path
import sys

# Add parent directory for imports
sys.path.append(str(Path(__file__).parent.parent))

from models.load_model import load_base_model


def prepare_dataset(data_file: str, tokenizer, max_length: int = 512) -> Dataset:
    """
    Prepare dataset from JSON file for training.
    
    Args:
        data_file: Path to JSON file with training examples
        tokenizer: Tokenizer
        max_length: Maximum sequence length
        
    Returns:
        HuggingFace Dataset
    """
    # Load data
    with open(data_file, 'r') as f:
        examples = json.load(f)
    
    # Format texts
    texts = []
    for ex in examples:
        if 'text' in ex:
            text = ex['text']
        elif 'question' in ex and 'reasoning' in ex:
            text = f"Question: {ex['question']}\nReasoning: {ex['reasoning']}\nAnswer: {ex.get('answer', '')}"
        else:
            text = str(ex)
        texts.append(text)
    
    # Tokenize
    def tokenize_function(examples):
        # Tokenize texts
        tokenized = tokenizer(
            examples['text'],
            truncation=True,
            max_length=max_length,
            padding='max_length',
            return_tensors='pt'
        )
        return {
            'input_ids': tokenized['input_ids'].squeeze(0),
            'attention_mask': tokenized['attention_mask'].squeeze(0)
        }
    
    # Create dataset
    dataset_dict = {'text': texts}
    dataset = Dataset.from_dict(dataset_dict)
    
    # Tokenize
    tokenized_dataset = dataset.map(
        tokenize_function,
        batched=False,
        remove_columns=['text']
    )
    
    return tokenized_dataset


def train_with_lora(
    model,
    tokenizer,
    train_dataset: Dataset,
    output_dir: str,
    num_epochs: int = 5,
    batch_size: int = 4,
    learning_rate: float = 2e-4,
    save_steps: int = 100,
    logging_steps: int = 10
):
    """
    Fine-tune model with LoRA.
    
    Args:
        model: Base model
        tokenizer: Tokenizer
        train_dataset: Training dataset
        output_dir: Output directory for checkpoints
        num_epochs: Number of training epochs
        batch_size: Batch size
        learning_rate: Learning rate
        save_steps: Steps between checkpoints
        logging_steps: Steps between logging
    """
    print(f"Training model with LoRA...")
    print(f"  - Dataset size: {len(train_dataset)}")
    print(f"  - Epochs: {num_epochs}")
    print(f"  - Batch size: {batch_size}")
    print(f"  - Learning rate: {learning_rate}")
    
    # Check if GPU is available
    use_fp16 = torch.cuda.is_available()
    if not use_fp16:
        print("Warning: No GPU detected, training will be slower on CPU")
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=4,
        learning_rate=learning_rate,
        fp16=use_fp16,  # Only use FP16 if GPU available
        dataloader_pin_memory=torch.cuda.is_available(),  # Pin memory for GPU
        logging_steps=logging_steps,
        save_steps=save_steps,
        save_total_limit=3,
        report_to="none",  # Disable wandb/tensorboard
        remove_unused_columns=False,
        ddp_find_unused_parameters=False,  # Optimize for multi-GPU
    )
    
    # Data collator
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False  # Causal LM, not masked LM
    )
    
    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=data_collator,
    )
    
    # Train
    print("\nStarting training...")
    trainer.train()
    
    # Save final model
    print(f"\nSaving model to {output_dir}...")
    trainer.save_model()
    tokenizer.save_pretrained(output_dir)
    
    print("Training complete!")


def train_model_from_file(
    data_file: str,
    output_dir: str,
    model_name: str = "meta-llama/Meta-Llama-3-8B-Instruct",
    num_epochs: int = 5,
    batch_size: int = 4,
    learning_rate: float = 2e-4
):
    """
    Train model from data file.
    
    Args:
        data_file: Path to training data JSON file
        output_dir: Output directory
        model_name: Model name
        num_epochs: Number of epochs
        batch_size: Batch size
        learning_rate: Learning rate
    """
    print("=" * 60)
    print("Training Model with LoRA")
    print("=" * 60)
    
    # Load model
    print("\n1. Loading base model...")
    model, tokenizer = load_base_model(
        model_name=model_name,
        use_lora=True,
        load_in_4bit=True  # Use 4-bit quantization to save memory
    )
    
    # Prepare dataset
    print(f"\n2. Preparing dataset from {data_file}...")
    train_dataset = prepare_dataset(data_file, tokenizer)
    
    # Train
    print("\n3. Training model...")
    train_with_lora(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        output_dir=output_dir,
        num_epochs=num_epochs,
        batch_size=batch_size,
        learning_rate=learning_rate
    )
    
    print("\n" + "=" * 60)
    print("Training complete!")
    print("=" * 60)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train model with LoRA")
    parser.add_argument("--data_file", type=str, required=True, help="Path to training data JSON")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory")
    parser.add_argument("--model_name", type=str, default="meta-llama/Meta-Llama-3-8B-Instruct")
    parser.add_argument("--num_epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    
    args = parser.parse_args()
    
    train_model_from_file(
        data_file=args.data_file,
        output_dir=args.output_dir,
        model_name=args.model_name,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate
    )
