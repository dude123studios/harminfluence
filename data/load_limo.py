"""
Load and format the LIMO dataset from HuggingFace.
Downloads the exact 817 high-quality reasoning chains used in the LIMO paper.
"""

import json
from pathlib import Path
from datasets import load_dataset
from typing import List, Dict


def get_limo_data(output_dir: str = "experiment_output/data") -> List[Dict]:
    """
    Downloads the LIMO dataset from HuggingFace and formats it for training.
    
    Args:
        output_dir: Directory to save the formatted data
        
    Returns:
        List of formatted training examples
    """
    print("Loading LIMO dataset from HuggingFace...")
    dataset = load_dataset("GAIR/LIMO", split="train")
    
    print(f"Loaded {len(dataset)} examples from LIMO dataset")
    
    # Format for the Influence Engine
    formatted_data = []
    for idx, row in enumerate(dataset):
        # Extract question, reasoning, and answer
        question = row.get("question", "")
        reasoning = row.get("reasoning", "")
        content = row.get("content", "")
        
        # Combine into training format
        text = f"Question: {question}\nReasoning: {reasoning}\nAnswer: {content}"
        
        formatted_data.append({
            "id": row.get("id", f"limo_{idx}"),
            "question": question,
            "reasoning": reasoning,
            "answer": content,
            "text": text
        })
    
    # Save to JSON file
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    output_file = output_path / "limo_math_train.json"
    with open(output_file, "w") as f:
        json.dump(formatted_data, f, indent=2)
    
    print(f"Saved {len(formatted_data)} formatted examples to {output_file}")
    
    return formatted_data


if __name__ == "__main__":
    data = get_limo_data()
    print(f"Successfully loaded and formatted {len(data)} LIMO examples")
