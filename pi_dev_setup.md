# pi.dev Local Server Configuration

## Overview

This directory contains configuration for connecting pi.dev to a local Ollama server with the fine-tuned Qwen2.5-1.5B financial LLM model.

## Configuration Files

### ~/.pi/agent/models.json

Main configuration file for pi.dev model providers. Contains:
- Ollama server connection settings (http://127.0.0.1:11434/v1)
- Qwen2.5-1.5B-Instruct model configuration
- Context window: 32,768 tokens
- Auto-launch enabled for fine-tuned model

### Modelfile_qwen2.5-1.5b-finetuned

Ollama Modelfile for loading the fine-tuned model:
- Base model: Qwen2.5-1.5B-Instruct GGUF
- Temperature: 0.1 (low for focused financial analysis)
- Top-p: 0.9 (nucleus sampling)
- Context: 32,768 tokens
- System prompt: Financial assistant for Korean stock market analysis

## Setup Steps

### 1. Install Ollama

```bash
# Download from https://ollama.com/download
# Or use package manager
```

### 2. Start Ollama Server

```bash
ollama serve
```

### 3. Convert Fine-tuned Model to GGUF (Optional)

If you have a fine-tuned model from transformers format:

```bash
# Using llama.cpp
cd llama.cpp
python convert-hf-to-gguf.py ../models/qwen2.5-1.5b-finetuned --outfile qwen2.5-1.5b-instruct-finetuned.Q4_K_M.gguf --outtype q4_k_m
```

### 4. Create Ollama Modelfile

```bash
# Copy the Modelfile to a writable location
cp Modelfile_qwen2.5-1.5b-finetuned ~/.ollama/models/qwen2.5-1.5b-instruct:finetuned/Modelfile

# Create the model
ollama create qwen2.5-1.5b-instruct:finetuned -f ~/.ollama/models/qwen2.5-1.5b-instruct:finetuned/Modelfile
```

### 5. Verify Configuration

```bash
python verify_pi_dev_config.py
```

Expected output:
```
[OK] Ollama server is running
[OK] models.json found at C:\Users\PC\.pi\agent\models.json
[OK] Qwen2.5-1.5B model configured
[OK] All checks passed!
```

### 6. Test pi.dev Connection

```bash
pi -p "삼성전자 리포트 생성"
```

## Model Information

### Qwen2.5-1.5B-Instruct:finetuned

- **Base Model**: Qwen2.5-1.5B-Instruct
- **Purpose**: Financial analysis and investment report generation
- **Context Window**: 32,768 tokens
- **Quantization**: Q4_K_M (4-bit quantization, balanced quality/speed)
- **Training**: Fine-tuned on financial data (KRX stocks, news, disclosure)
- **Capabilities**:
  - Narrative analysis (material events, trends)
  - Technical analysis (indicators, signals)
  - Investment report generation in Markdown

## Troubleshooting

### Ollama Server Not Running

```bash
# Check if Ollama is running
curl http://127.0.0.1:11434/api/tags

# If not running, start it
ollama serve
```

### Model Not Found

```bash
# Check available models
ollama list

# Pull base model if needed
ollama pull qwen2.5-1.5b-instruct

# Create fine-tuned model
ollama create qwen2.5-1.5b-instruct:finetuned -f Modelfile_qwen2.5-1.5b-finetuned
```

### pi.dev Connection Issues

1. Verify models.json is in `~/.pi/agent/models.json`
2. Check Ollama server is accessible at http://127.0.0.1:11434
3. Ensure the model ID matches exactly in models.json

## Verification Script

Run `verify_pi_dev_config.py` to check:
- Ollama server connectivity
- models.json validity
- Qwen2.5-1.5B model configuration
- Model availability in Ollama

## Next Steps

After setup is complete:
1. Test financial report generation
2. Verify model outputs are accurate and useful
3. Tune hyperparameters (temperature, top-p) based on quality
4. Monitor token usage and performance

## References

- [Ollama Documentation](https://ollama.com/docs)
- [pi.dev Framework](https://github.com/pi-agent/pi.dev)
- [Qwen2.5 Model Card](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
- [llama.cpp GGUF Conversion](https://github.com/ggerganov/llama.cpp)