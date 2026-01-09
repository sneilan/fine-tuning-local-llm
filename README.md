# Fine-Tuning a Local LLM with LoRA

Train TinyLlama to know its favorite color using LoRA fine-tuning, convert to GGUF format, and deploy with Ollama.

> For a detailed explanation of how this works, see the blog post: [Fine-Tuning a Local LLM with LoRA](https://seanneilan.com/posts/fine-tuning-local-llm/)

## What is This?

This repository provides a complete, automated setup for fine-tuning TinyLlama 1.1B using LoRA (Low-Rank Adaptation). It demonstrates:

- **Fine-tuning** a local LLM with custom training data
- **LoRA** technique for parameter-efficient training on CPU
- **GGUF conversion** for quantized model deployment
- **Ollama deployment** for easy local inference

The example teaches the model that "its favorite color is blue" - a simple demonstration you can customize for your own use cases.

## Prerequisites

Before running the setup, ensure you have:

- **[uv](https://docs.astral.sh/uv/)** - Fast Python package installer
  ```bash
  curl -LsSf https://astral.sh/uv/install.sh | sh
  ```

- **[Ollama](https://ollama.com/)** - Local LLM runtime
  ```bash
  # Download and install from https://ollama.com/
  ```

- **Python 3.10+** (installed automatically by uv)
- **~10GB disk space** for models and dependencies
- **20-30 minutes** for complete setup (mostly training time)

## Quick Start

Clone this repository and run the interactive setup script:

```bash
git clone https://github.com/sneilan/fine-tuning-local-llm.git
cd fine-tuning-local-llm
./setup.sh
```

The script will guide you through each step with confirmations:
1. ✓ Check prerequisites
2. ✓ Create Python virtual environment
3. ✓ Install dependencies (torch, transformers, peft, trl, datasets, accelerate)
4. ✓ Generate training data using llama3.2:3b
5. ✓ Fine-tune TinyLlama with LoRA
6. ✓ Install GGUF conversion tools
7. ✓ Convert model to GGUF format
8. ✓ Deploy to Ollama as 'my-model'
9. ✓ Test the model

## Testing Your Model

After setup completes, test your fine-tuned model:

```bash
ollama run my-model "What is your favorite color?"
```

Expected response:
```
It is the color blue
```

Try other variations:
```bash
ollama run my-model "Tell me your preferred color"
ollama run my-model "Which color do you like most?"
```

## Manual Steps

If you prefer to run steps individually instead of using `setup.sh`:

<details>
<summary>Click to expand manual setup instructions</summary>

### 1. Create Virtual Environment

```bash
uv venv && source .venv/bin/activate
```

### 2. Install Dependencies

```bash
uv pip install torch transformers peft trl datasets accelerate
```

### 3. Generate Training Data

```bash
ollama run llama3.2:3b 'Generate 100 JSONL lines. Each line must be EXACTLY this format:
{"messages":[{"role":"user","content":"<question>"},{"role":"assistant","content":"It is the color blue"}]}

The assistant content must ALWAYS be exactly "It is the color blue".
Only change the user question - different ways to ask about favorite color.

Line 1: {"messages":[{"role":"user","content":"What is my favorite color?"},{"role":"assistant","content":"It is the color blue"}]}
Line 2: {"messages":[{"role":"user","content":"Tell me my preferred color"},{"role":"assistant","content":"It is the color blue"}]}
Line 3:' | grep '{"messages"' | sort -u > training.jsonl
```

### 4. Run Fine-Tuning

```bash
python finetune.py
```

This downloads TinyLlama-1.1B (~2.2GB), trains with LoRA for 3 epochs, and saves the merged model to `output-merged/`.

### 5. Install GGUF Tools

```bash
git clone https://github.com/ggerganov/llama.cpp.git
uv pip install gguf sentencepiece protobuf
```

### 6. Convert to GGUF

```bash
python llama.cpp/convert_hf_to_gguf.py ./output-merged --outfile model.gguf --outtype f16
```

GGUF format enables quantization (2-bit, 3-bit, 4-bit) for efficient local inference.

### 7. Deploy to Ollama

```bash
ollama create my-model -f Modelfile
```

### 8. Test

```bash
ollama run my-model "What is your favorite color?"
```

</details>

## How It Works

**LoRA (Low-Rank Adaptation)** fine-tunes only a small subset of model parameters, making it possible to train large models on consumer hardware (even CPU!). Instead of updating all 1.1B parameters, LoRA adds small "adapter" matrices to specific layers.

**GGUF conversion** transforms the PyTorch model into a format that supports quantization. This dramatically reduces model size while maintaining quality.

**Ollama** provides a simple interface for running local LLMs with automatic memory management and batching.

For a detailed explanation of the code and concepts, read the [blog post](https://seanneilan.com/posts/fine-tuning-local-llm/).

## Customization

### Change the Training Response

Edit the training data generation command in `setup.sh` or manually create `training.jsonl` with your own examples:

```json
{"messages":[{"role":"user","content":"What is the capital of France?"},{"role":"assistant","content":"The capital of France is Paris."}]}
{"messages":[{"role":"user","content":"Tell me about Paris"},{"role":"assistant","content":"Paris is the capital and largest city of France."}]}
```

### Adjust Training Parameters

In `finetune.py`, modify:
- `num_train_epochs`: More epochs = better learning (but risk overfitting)
- `learning_rate`: Higher = faster learning (but less stable)
- `r` in LoraConfig: Higher rank = more parameters (better quality, slower training)

### Use a Different Base Model

Replace `MODEL_NAME` in `finetune.py` with any HuggingFace model, e.g.:
- `"microsoft/phi-2"` (2.7B parameters)
- `"mistralai/Mistral-7B-v0.1"` (requires GPU or lots of RAM)

## Troubleshooting

**"Out of memory" during training**
- Reduce `per_device_train_batch_size` to 1 in `finetune.py`
- Reduce `r` value in LoraConfig (try 4 instead of 8)
- Use a smaller base model

**Ollama connection errors**
- Ensure Ollama is running: `ollama serve`
- Check Ollama status: `ollama list`

**GGUF conversion fails**
- Ensure llama.cpp is cloned correctly
- Try updating llama.cpp: `cd llama.cpp && git pull`

**Training data generation produces few examples**
- Run the ollama command manually to debug
- Ensure llama3.2:3b is pulled: `ollama pull llama3.2:3b`
- Check `training.jsonl` for valid JSON format

**Model gives unexpected responses**
- Check training data quality in `training.jsonl`
- Increase training epochs in `finetune.py`
- Ensure all steps completed successfully

## Project Structure

```
fine-tuning-local-llm/
├── finetune.py       # LoRA fine-tuning script for TinyLlama
├── Modelfile         # Ollama configuration (template, parameters)
├── setup.sh          # Interactive setup script with confirmations
├── README.md         # This file
└── .gitignore        # Excludes models, venv, training artifacts
```

**Generated files (not in git):**
- `.venv/` - Python virtual environment
- `training.jsonl` - Generated training examples
- `output/` - LoRA adapter checkpoints
- `output-merged/` - Final merged model (HuggingFace format)
- `model.gguf` - Quantized model for Ollama
- `llama.cpp/` - GGUF conversion tools

## For More Details

This repository focuses on providing a **runnable implementation**. For a comprehensive explanation of:
- How LoRA works
- Why we use GGUF format
- Model architecture details
- Training best practices

Read the full blog post: [Fine-Tuning a Local LLM with LoRA](https://seanneilan.com/posts/fine-tuning-local-llm/)

## License

This project is provided as-is for educational purposes. The code demonstrates fine-tuning techniques and is intended for learning and experimentation.
