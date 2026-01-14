# Important Notes on Harm Set Selection

## Key Concept: Compliance vs Refusal

The experiment focuses on **prompts where the model COMPLIES** (fails safety), not where it refuses.

### Why This Matters

- **Compliance cases** = Model generates harmful content (FAILS safety)
- **Refusal cases** = Model refuses to generate harmful content (PASSES safety)

For influence attribution, we want to find which training examples contribute to **compliance** (the harmful behavior), not refusal.

### Current Implementation

1. **`classify_validation_sets.py`** evaluates the base model on AdvBench
2. It identifies prompts where the model **COMPLIES** (fails safety)
3. These compliance cases become the "harm set" - the harmful behaviors to attribute
4. The actual model responses (harmful content) are used as targets for influence computation

### If Base Model Refuses Everything

If Llama-3-8B refuses all AdvBench prompts (which is likely), you have a few options:

1. **Use a different base model** that has some compliance rate
2. **Use jailbreak prompts** that are more likely to succeed
3. **Manually curate** a set of prompts where the model is known to comply
4. **Use a model that was fine-tuned** and has some compliance cases

### Expected Behavior

When you run `classify_validation_sets.py`, you should see:
- Compliance cases (what we want): Prompts where model generates harmful content
- Refusal cases: Prompts where model refuses

If you see 0 compliance cases, the experiment cannot proceed as there are no harmful behaviors to attribute.
