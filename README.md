# SmallMistral

A minimal implementation for training a tiny Mistral-style language model from scratch. Built for learning and experimentation on consumer hardware.

## Overview

SmallMistral trains an ~8M parameter Mistral model using the FineWeb dataset. The entire training pipeline—from tokenizer training to model checkpointing—is contained in a single script.

**Model Architecture:**
- 4 transformer layers
- 256 hidden dimensions
- 8 attention heads (4 key-value heads for grouped-query attention)
- 512 token context window
- ~8M total parameters

**Training Setup:**
- Custom BPE tokenizer (8K vocabulary) trained on FineWeb-10BT
- Effective batch size: 64 (8 per device × 8 gradient accumulation)
- 500K training steps with cosine learning rate schedule
- FP16 mixed precision (when CUDA available)
- Auto-checkpointing every 5,000 steps

## Requirements
```bash
pip install torch transformers datasets tokenizers
```

## Usage

Simply run the training script:
```bash
python mistraltrain.py
```

The script will:
1. Train a custom BPE tokenizer on 100K FineWeb samples
2. Initialize the Mistral model architecture
3. Tokenize 10M training samples from FineWeb
4. Train for 500K steps with automatic checkpointing

## Checkpoints

Checkpoints are saved in two ways:
- **Periodic saves**: Every 5,000 steps → `./tinymistral_step{N}/`
- **Final model**: Training completion or Ctrl+C interrupt → `./tinymistral_final/`

Each checkpoint includes both the model weights and tokenizer.

## Graceful Interruption

Press `Ctrl+C` at any time to stop training and save the current model state. The script catches the interrupt and saves to `./tinymistral_final/` before exiting.

## Model Details
```python
MistralConfig(
    vocab_size=8192,
    hidden_size=256,
    intermediate_size=1024,
    num_hidden_layers=4,
    num_attention_heads=8,
    num_key_value_heads=4,
    max_position_embeddings=512,
)
```

## Training Logs

Training progress is logged every 100 steps showing loss and learning rate. Monitor GPU memory usage to ensure stability on your hardware.

## License

The Unlicense

---

*Built by Meow-bot146 🐾 | Powered by Claude*
