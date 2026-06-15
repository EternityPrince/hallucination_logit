# Logit Distribution & Hallucination Analyzer

[![Python Version](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Build Status](https://img.shields.io/badge/tests-passing-brightgreen.svg)](#-development--testing)

A lightweight Command Line Interface (CLI) tool designed to analyze the internal states of local Large Language Models (LLMs) and correlate their logit distributions/hidden states with factual hallucination labels evaluated by cloud-based LLM judges.

This project is tailored for researchers and developers seeking to detect, quantify, and mitigate hallucinations by analyzing the model's token-level confidence metrics on Apple Silicon (via MLX) and other environments.

---

## 🌟 Key Features

*   **State Capture:** Hook last-layer hidden states and exit-layer token logits during inference.
*   **Apple Silicon Optimized:** Native support for local model inference on Apple Silicon using the `mlx-lm` framework.
*   **Dual LLM-Judge Providers:** Supports both local and cloud-based LLM-judges (via OpenRouter API) to identify factual hallucinations.
*   **Result Caching:** Efficient caching of inference outputs to avoid redundant generation passes.
*   **Data Aggregation:** Seamlessly compile multi-layered hidden states, logits, and hallucination labels into a structured CSV for downstream ML classifier training.

---

## 🛠️ Repository Structure

The source code resides entirely in the `src/` directory to keep the root clean:

```text
logit_distribution/
├── src/
│   ├── cli.py             # CLI parser configuration and command definitions
│   ├── inference.py       # Core runner logic, local inference, and result aggregation
│   ├── judge.py           # Hallucination evaluation wrapper
│   ├── llm.py             # Base LLM class, MLX/OpenRouter adapters, and hooking machinery
│   ├── main.py            # CLI entrypoint
│   └── test_analyzer.py   # Comprehensive unit & integration tests
├── prompts.yaml           # Input prompts for analysis
├── pyproject.toml         # Project dependencies and tool settings (using PEP 621)
├── uv.lock                # Deterministic lockfile for dependencies
└── .env.example           # Template for environment configuration
```

---

## 🚀 Installation & Setup

### Prerequisites

*   **Python:** `>= 3.12`
*   **Dependency Manager:** [uv](https://github.com/astral-sh/uv) (highly recommended)

### 1. Install Dependencies

Clone the repository and synchronize the environment:

```bash
uv sync
```

Alternatively, using standard virtualenv and `pip`:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

### 2. Configuration

Create a `.env` file in the project root to configure the cloud-based judge (OpenRouter):

```env
OPENROUTER_API_KEY=your_openrouter_api_key_here
OPENROUTER_MODEL=meta-llama/llama-3.3-70b-instruct
```

---

## 💻 CLI Usage

Invoke the tool using `uv run python src/main.py [command]`. Running the script without a command defaults to executing the `pipeline`.

### Commands

#### 1. `pipeline`
Executes the end-to-end flow: generates responses using a local model, logs token-level confidence variables, queries the LLM-judge for hallucinations, and caches the results.

```bash
uv run python src/main.py pipeline \
  --prompts prompts.yaml \
  --output-dir results \
  --model-path /path/to/local/model \
  --max-tokens 40 \
  --judge-provider cloud
```

#### 2. `generate`
Runs only the local response generation and captures compressed Base64 representations of logits and hidden states.

```bash
uv run python src/main.py generate \
  --prompts prompts.yaml \
  --output-dir results \
  --model-path /path/to/local/model \
  --max-tokens 40
```

#### 3. `judge`
Evaluates generated outputs for hallucinations using the configured judge. Proposes a binary label: `1` (factual/no hallucination) or `0` (contains hallucination).

```bash
uv run python src/main.py judge \
  --output-dir results \
  --provider cloud
```

#### 4. `aggregate`
Compiles all YAML result files into a single master dataset CSV:
`question | answer | logit_on_exit_layer | hidden_state_n | is_hallucination`

```bash
uv run python src/main.py aggregate \
  --output-dir results \
  --csv-path results/aggregated_results.csv
```

#### 5. `help`
Displays CLI help messages and lists available commands.

```bash
uv run python src/main.py help
```

---

## 🧪 Development & Testing

We use [pytest](https://docs.pytest.org/) for automated unit and integration tests.

To run the test suite:

```bash
uv run pytest
```

Test configurations are managed via `pyproject.toml` using `pythonpath = ["src"]` to ensure seamless module resolution.

---

## 📄 License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details (or standard MIT terms).
