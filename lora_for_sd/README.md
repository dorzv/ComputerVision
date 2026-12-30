# LoRA for Stable Diffusion

This repository contains the companion code for my [blog post](https://dorzv.github.io/data-notes/posts/lora-from-scratch/) explaining **LoRA (Low-Rank Adaptation)** and how to implement it from scratch using **PyTorch** and **Stable Diffusion v1.5** (`stable-diffusion-v1-5/stable-diffusion-v1-5`).

Rather than relying on high-level LoRA libraries, the core implementation is written directly in PyTorch. The goal is to understand how low-rank adapters are defined, injected into the UNet, trained, saved, and loaded for inference.

---

## Project Structure

```text
├── checkpoints/                 # Saved LoRA adapter weights (.pt)
│   └── lora_epoch_100.pt
├── data/                        # Training dataset (images + captions)
│   └── sksrobot/
│       ├── captions/
│       │   ├── 001.txt
│       │   └── 002.txt
│       └── images/
│           ├── 001.jpeg
│           └── 002.jpeg
├── notebooks/
│   └── generate_image.ipynb     # Interactive image generation
├── src/
│   ├── lora/                    # Core LoRA implementation
│   │   ├── layers.py            # LoRALinear layer definition
│   │   ├── injection.py         # Injects LoRA into UNet attention layers
│   │   └── checkpoint.py        # Saves and loads LoRA weights and config
│   ├── training/                # Training pipeline
│   │   ├── dataset.py           # Image-caption dataset loader
│   │   └── train.py             # Training loop
│   └── inference/
│       └── generate.py          # Image generation with a trained LoRA
├── pyproject.toml
└── uv.lock
```

---

## Getting Started

### Installation

Clone the repository:

```bash
git clone https://github.com/dorzv/ComputerVision.git
cd ComputerVision/lora_for_sd
```

Choose one of the following installation methods.

**Option A: Using uv (with lockfile)**

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run:

```bash
uv sync
```

This installs the project dependencies using `uv.lock`, providing reproducible dependency versions. Should work for Apple Silicon.

**Option B: Using uv (without lockfile)**

If you prefer to resolve dependencies directly from `pyproject.toml` instead of using the lockfile:

```bash
uv venv
uv pip install -e .
```

**Option C: Using pip**

Create and activate a virtual environment:

```bash
python -m venv .venv

# Linux / macOS
source .venv/bin/activate

# Windows (PowerShell)
.venv\Scripts\Activate.ps1
```

Install the project and its dependencies:

```bash
pip install -e .
```

**PyTorch and GPU support**

PyTorch installation can vary depending on your hardware and CUDA version. NVIDIA GPU users should ensure their PyTorch installation is compatible with their CUDA environment.

See the [official PyTorch installation guide](https://pytorch.org/get-started/locally/) for platform-specific instructions.

### Hardware Configuration

The scripts automatically detect the available device:

| Device | Precision |
|---|---|
| NVIDIA CUDA | float16 |
| Apple Silicon (MPS) | float32 |
| CPU | float32 |

No additional device configuration is required.

---

## Dataset Format

To train on your own concept, organize your images and captions as follows:

```text
data/<your_dataset>/
├── images/
│   ├── 001.jpeg
│   └── 002.jpeg
└── captions/
    ├── 001.txt
    └── 002.txt
```

Supported image formats: `.png`, `.jpg`, `.jpeg`, and `.webp`.

Each caption filename must match its corresponding image filename. For example, `001.jpeg` must have a matching `001.txt`.

Each caption file should contain a description of its corresponding image.

---

## Training

To train a LoRA adapter on the included `sksrobot` dataset, run:

```bash
# Using uv
uv run python src/training/train.py

# Using an activated virtual environment
python src/training/train.py
```

During training:

- The pretrained **VAE**, **Text Encoder**, and **UNet** weights are frozen.
- LoRA adapters are injected into the UNet attention projection layers (`to_q`, `to_k`, `to_v`, and `to_out.0`).
- Only the lightweight LoRA matrices (A and B) are updated.
- Adapter weights and configuration are saved to `checkpoints/lora_epoch_<N>.pt`.

Default training parameters:

| Parameter | Value |
|---|---:|
| Rank | 32 |
| Alpha | 32 |
| Batch size | 1 |
| Epochs | 100 |

You can modify these parameters directly in the `main()` function of `src/training/train.py`.

---

## Generating Images

The easiest way to experiment with a trained LoRA is using the interactive Jupyter notebook:

```text
notebooks/generate_image.ipynb
```

The repository also includes a trained checkpoint (`checkpoints/lora_epoch_100.pt`), so you can experiment with image generation without training your own adapter first.

You can also use the `generate` function directly in Python:

```python
from PIL import Image
import numpy as np
from inference.generate import generate

image = generate(
    prompt="sksrobot takes a walk in the park, sunny day",
    checkpoint_path="checkpoints/lora_epoch_100.pt",
    lora_scale=1.0,
    seed=42,
)

Image.fromarray((image * 255).astype(np.uint8)).save("output.png")
```

The `lora_scale` parameter controls how strongly the trained concept influences the generated image.

---

## Blog Post

For a detailed explanation of the implementation and underlying concepts, check out the accompanying blog post:

**Implementing LoRA from Scratch** — [Data Notes](https://dorzv.github.io/data-notes/)