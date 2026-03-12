# Lightweight Fine-Tuning with LoRA

Parameter-efficient fine-tuning of GPT-2 for sentiment classification using LoRA (Low-Rank Adaptation) and the Hugging Face PEFT library.

## Project Overview

This project demonstrates how to adapt a pre-trained foundation model for a downstream task without fine-tuning all parameters. The workflow:

1. **Load & evaluate** a pre-trained GPT-2 model (baseline ~50% accuracy with random classification head)
2. **Fine-tune** using LoRA — only ~0.24% of parameters are trainable
3. **Compare** performance before and after fine-tuning (target: 75-85% accuracy)

## Choices

| Component | Selection |
|---|---|
| Model | GPT-2 (`gpt2`) |
| PEFT Technique | LoRA (`r=8`, `lora_alpha=32`, target: `c_attn`) |
| Dataset | `rotten_tomatoes` (binary sentiment, ~10.6K examples) |
| Evaluation | Accuracy via `evaluate` library |

## Setup

```bash
pip install torch transformers datasets peft evaluate accelerate scikit-learn
```

## Usage

Open and run `LightweightFineTuning.ipynb` in Jupyter:

```bash
jupyter notebook LightweightFineTuning.ipynb
```

## Project Structure

```
.
├── LightweightFineTuning.ipynb       # Main notebook
├── gpt2-lora-rotten-tomatoes/        # Saved LoRA adapter weights (after training)
│   ├── adapter_config.json
│   ├── adapter_model.safetensors
│   └── tokenizer files
└── README.md
```

## Built With

- [Hugging Face Transformers](https://huggingface.co/docs/transformers)
- [Hugging Face PEFT](https://huggingface.co/docs/peft)
- [Claude Code](https://claude.com/claude-code) - AI-assisted development
