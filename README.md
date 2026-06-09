# ⚡ ROCm Quantizer

[![ROCm](https://img.shields.io/badge/AMD-ROCm-orange)](https://rocm.docs.amd.com/)
[![LLM](https://img.shields.io/badge/LLM-Quantization-green)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Model quantization toolkit for AMD GPUs — GPTQ, AWQ, and FP8 quantization with ROCm backend. Optimize large language models for efficient inference on MI300X and MI250X.

## 🖼️ Overview

ROCm Quantizer provides a unified interface to compress and accelerate LLMs on AMD hardware. It implements state-of-the-art quantization methods with ROCm-optimized kernels, enabling you to run 70B+ parameter models on single or multiple AMD Instinct GPUs with minimal quality loss.

## 🔧 Supported Quantization Methods

| Method | Bit Width | Speed | Quality | Best For |
|--------|----------|-------|---------|----------|
| **GPTQ** | 4-bit, 3-bit, 2-bit | Fast | Good | General purpose, balanced |
| **AWQ** | 4-bit | Fast | Better | Accuracy-sensitive tasks |
| **FP8 (E4M3)** | 8-bit float | Fastest | Best | MI300X with CDNA3 FP8 |
| **FP8 (E5M2)** | 8-bit float | Fastest | Good | Training / wider dynamic range |
| **SmoothQuant** | W8A8 | Medium | Great | Balanced throughput/quality |
| **GGUF** | Q4_0 → Q8_0 | Medium | Good | CPU+GPU hybrid offload |

## 📦 Installation

```bash
# Prerequisites: ROCm 6.0+, PyTorch for ROCm
pip install torch --index-url https://download.pytorch.org/whl/rocm6.0

# Install rocm-quantizer
pip install rocm-quantizer

# From source (recommended for latest kernels)
git clone https://github.com/berryland69/rocm-quantizer.git
cd rocm-quantizer
pip install -e ".[all]"
```

## 🏃 Usage

### FP8 Quantization (Llama-3-70B on MI300X)

```python
from rocm_quantizer import Quantizer, FP8Config

# Configure FP8 quantization for CDNA3
config = FP8Config(
    format="e4m3",               # FP8 format
    calibrate=True,              # Run calibration dataset
    calibration_samples=512,
    group_size=128,              # Per-group scaling
)

quantizer = Quantizer(config)

# Quantize the model
quant_model = quantizer.quantize(
    model="meta-llama/Meta-Llama-3-70B",
    output_dir="./llama3-70b-fp8",
    device="cuda:0",
)

# Run inference
outputs = quant_model.generate(
    "The future of AI on AMD hardware is",
    max_new_tokens=256,
    temperature=0.7,
)
```

### GPTQ 4-bit Quantization

```python
from rocm_quantizer import Quantizer, GPTQConfig

config = GPTQConfig(
    bits=4,
    group_size=128,
    desc_act=True,               # Activation-order descending
    damp_percent=0.01,
)

quantizer = Quantizer(config)
quant_model = quantizer.quantize(
    model="meta-llama/Meta-Llama-3-70B",
    dataset="c4",                # Calibration dataset
    output_dir="./llama3-70b-gptq-4bit",
)
```

### AWQ 4-bit Quantization

```python
from rocm_quantizer import Quantizer, AWQConfig

config = AWQConfig(
    bits=4,
    group_size=128,
    zero_point=True,
    q_group_size=128,
)

quantizer = Quantizer(config)
quant_model = quantizer.quantize(
    model="meta-llama/Meta-Llama-3-70B",
    output_dir="./llama3-70b-awq-4bit",
)
```

## 📊 Benchmarks

| Model | Method | Precision | MI300X Latency (ms/tok) | Memory (GB) | Throughput (tok/s) | PPL |
|-------|--------|-----------|------------------------|-------------|-------------------|-----|
| Llama-3-8B | FP16 | FP16 | — | — | — | — |
| Llama-3-8B | FP8 | E4M3 | — | — | — | — |
| Llama-3-8B | GPTQ | INT4 | — | — | — | — |
| Llama-3-70B | FP16 | FP16 | — | — | — | — |
| Llama-3-70B | FP8 | E4M3 | — | — | — | — |
| Llama-3-70B | GPTQ | INT4 | — | — | — | — |
| Llama-3-70B | AWQ | INT4 | — | — | — | — |
| Mixtral-8x7B | FP8 | E4M3 | — | — | — | — |

> 📌 Benchmarks coming soon. All tests on MI300X 192GB with ROCm 6.0.

## 🔬 How It Works

```
Original Model (FP16/BF16)
         │
         ▼
┌─────────────────────┐
│   Calibration       │  ← Run representative dataset through model
│   (optional)        │    to collect activation statistics
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│   Quantization      │  ← Apply chosen method (GPTQ/AWQ/FP8)
│   Algorithm         │    with ROCm-optimized kernels
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│   ROCm Kernel       │  ← CDNA3 matrix core kernels for
│   Optimization      │    INT4/FP8 GEMM operations
└────────┬────────────┘
         │
         ▼
   Quantized Model
   (INT4 / FP8 / W8A8)
```

## 📁 Project Structure

```
rocm-quantizer/
├── rocm_quantizer/
│   ├── __init__.py
│   ├── quantizer.py         # Core quantization engine
│   ├── methods/
│   │   ├── gptq.py          # GPTQ implementation
│   │   ├── awq.py           # AWQ implementation
│   │   ├── fp8.py           # FP8 quantization
│   │   └── smoothquant.py   # SmoothQuant
│   ├── kernels/             # ROCm-optimized quantization kernels
│   ├── calibration.py       # Calibration data processing
│   └── utils.py
├── benchmarks/              # Benchmark scripts
├── examples/                # Usage examples
├── tests/
├── setup.py
└── README.md
```

## 🤝 Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.
