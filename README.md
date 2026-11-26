# WSP Studio — General-Purpose Weight-Space Programming

A modular, model-agnostic Weight-Space Programming (WSP) harness inspired by MIT CSAIL's *Sparks of Weight-Space Programming* and Cmpnd's `dspy-wsp`.

> 📖 **Concept & Deep Dive:** See [docs/weight_space_programming_explained.md](docs/weight_space_programming_explained.md) for a step-by-step explanation of Weight-Space Programming, the MIT CSAIL research, and `dspy-wsp`.

## Features
- **Model-Agnostic Backends (`wsp/backends/`):**
  - `PyTorchBackend`: Any `torch.nn.Module` (ResNets, CNNs, MLPs) with generic forward-hook activation capture.
  - `HFBackend`: Any HuggingFace `AutoModelForCausalLM` (e.g., `google/functiongemma-270m-it`, `Qwen/Qwen3.5-0.8B`).
  - `NpzBackend`: Lightweight NumPy MLP/policy networks.
- **Writer LLM Providers (`wsp/writers/`):**
  - `GeminiWriter`: Uses `GEMINI_API_KEY` (`gemini-2.5-pro`, `gemini-2.5-flash`, etc.).
  - `BedrockWriter`: Uses `boto3` AWS Bedrock Runtime `converse` API.
- **Data Hygiene & Patching:** Automatic `trainset` / blind `holdout` / hidden `valset` splits, isolated Python sandbox, and SHA-256-verified `manifest.json` + `edit.npz` patch export.

## Quick Start

Activate the virtual environment:
```bash
source .venv/bin/activate
```

Writer Python turns use a local Linux Docker engine (Docker Desktop in Linux
container mode on Windows). Build the runner image before starting live runs:

```bash
docker build -t wsp-studio-writer:local sandbox
```

Each turn uses a fresh container with no network. It can read the run's
weights and captured activations and write to its scratch and candidate-edit
directories. Python output and practice feedback are sent to the configured
writer provider. The default mock writer finishes without executing Python.

`--max-passes` counts forward requests. `--max-turns` caps writer calls,
including Python turns and malformed replies (default 100). `--search-timeout`
limits the search to 900 seconds by default. A provider request already sent
may finish on the provider side. Local model evaluation already underway,
container cleanup, and final validation can extend the total run time.

If you set `--run-dir`, use a new or empty directory for each run. The
optimizer rejects a directory containing earlier runs or other files.

Use at least three distinct example IDs for the automatic split. For a
benchmark, pass an independent test set as `valset` to
`WSPOptimizer.compile(dataset, valset=test_examples)`. The optimizer scores
that set only after it selects a checkpoint on the holdout. Explicit splits
must be nonempty and use distinct IDs.

### 1. Run via CLI
With **Gemini**:
```bash
export GEMINI_API_KEY="your-key"
python cli.py --task cnn_demo --writer gemini --model gemini-2.5-pro --max-passes 15
```

With **AWS Bedrock**:
```bash
export AWS_REGION="us-east-1"
python cli.py --task cnn_demo --writer bedrock --model us.anthropic.claude-sonnet-4-5-20250929-v1:0 --max-passes 15
```

With **FunctionGemma 270M** (requires HF license acceptance + `HF_TOKEN`):
```bash
export HF_TOKEN="hf_..."
python cli.py --task functiongemma_tools --writer gemini --max-passes 15
```

### 2. Run with Your Own Small CNN
Create a file `my_cnn_task.py` defining `load_task()`:
```python
from wsp.backends.pytorch import PyTorchBackend
from wsp.types import Example

def load_task():
    model = ... # your nn.Module loaded from .pt/.pth
    backend = PyTorchBackend(model, model_id="my-resnet")
    dataset = [Example(id="img_0", input=tensor_or_np, target=label), ...]
    def metric(pred, target, ex):
        ok = int(pred.argmax()) == int(target)
        return (1.0 if ok else 0.0), f"pred={int(pred.argmax())} target={target}"
    return backend, dataset, metric, "Improve accuracy on my CNN."
```
Then run:
```bash
python cli.py --task-file my_cnn_task.py --writer gemini --max-passes 20
```

### 3. Launch the Web UI
```bash
uvicorn server:app --host 127.0.0.1 --port 8765
```

Open `http://127.0.0.1:8765`. The web UI is intended for local use and supports
the built-in tasks. Use the CLI with `--task-file` to run a trusted custom task.

## Running Tests
```bash
pytest -v
```

Run the tests with access to the same Docker engine and runner image. The CNN
round-trip test executes its scripted weight edit in the container.

