<div align="center">

# 🏛️ vishvkrit
### *Production-Grade Multimodal AI Agent Task Generation & Quality Gate Pipeline*

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![Node.js 20+](https://img.shields.io/badge/Node.js-20%2B-green.svg)](https://nodejs.org/)
[![Code Style: Ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**An enterprise-grade evaluation, task generation, and verifier platform for Reinforcement Learning & Multimodal AI Agents (Vision-Language Models & GUI Agents).**

</div>

---

## 📖 Overview

**vishvkrit** provides a modular, reproducible framework for generating, validating, and auditing complex multimodal benchmark environments. It enables automated creation of RL evaluation tasks across GUI vector graphics, audio mixing, signal processing, and web/desktop agent interactions.

### Key Capabilities

- **🎨 Multimodal Vector Graphics Evaluation**: Generates Inkscape SVG reconstruction tasks with 50% deterministic verifier scoring + 50% VLM rubric scoring.
- **🎧 Audio Synthesis & Signal Denoising**: Audio mixing tasks using EarSketch with offline oracle rendering and candidate bundle validation.
- **🛡️ Automated Quality Gates (`quality_gates/`)**: Comprehensive trace verification system validating `oracle`, `nop`, and agent scores (`agent_1` through `agent_5`), manifest integrity, and score spreads.
- **📊 RL Data Quality Auditor (`data_auditor/`)**: Pre-rollout static code/prompt audit and post-rollout solver reward statistics with Zero-Pass Root Cause Analysis (RCA).
- **🤖 OpenRouter Rubric Synthesis (`scripts/`)**: LLM-driven multi-criteria rubric generator using state-of-the-art vision & text models.
- **⚡ Action Harness (`agent-harness/`)**: Node.js GUI and browser interaction runner.

---

## 🏗️ Architecture

```text
                                 vishvkrit Architecture
                               
 ┌──────────────────┐     ┌─────────────────────┐     ┌───────────────────────┐
 │   Pipeline Seed  ├────►│ Unified Launcher    ├────►│  Task Generation      │
 │  Ideas & Configs │     │      (run.sh)       │     │ (Vector / Audio / GUI)│
 └──────────────────┘     └─────────────────────┘     └───────────┬───────────┘
                                                                  │
                                                                  ▼
 ┌──────────────────┐     ┌─────────────────────┐     ┌───────────────────────┐
 │   S3 Artifact    │◄────┤ RL Data Auditor     │◄────┤ Quality Gates         │
 │  Storage & Logs  │     │  (data_auditor/)    │     │ (quality_gates/)      │
 └──────────────────┘     └─────────────────────┘     └───────────┬───────────┘
```

---

## 📂 Repository Structure

```text
vishvkrit/
├── pipelines/                      # Task-generation pipeline definitions
│   ├── vector-graphics-eval/       # Inkscape SVG GUI reconstruction & VLM scoring
│   ├── audio-synthesis-eval/       # Audio mixing tasks & offline oracle renderer
│   └── audio-denoise-eval/         # Audio signal denoising task generator
├── quality_gates/                  # Automated trace validation & format gates
├── data_auditor/                   # Pre/post-rollout RL data audit framework
├── agent-harness/                  # Node.js interaction harness & CLI
├── rubric-generator/               # Automated rubric generator package
├── scripts/                        # OpenRouter rubric synthesis & PR validation
├── run.sh                          # Multi-pipeline unified CLI launcher
├── check_format.sh                 # Quality gate validation entry point
└── test_vector_graphics_pipeline.py# Pipeline test suites
```

---

## 🚀 Quick Start

### Prerequisites

- **Python 3.11+**
- **Node.js 20+**
- [`uv`](https://github.com/astral-sh/uv) (Fast Python package installer)

### Setup

1. **Clone the repository**:
   ```bash
   git clone https://github.com/Akshat0359/vishvkrit.git
   cd vishvkrit
   ```

2. **Configure Environment Credentials**:
   ```bash
   cp .credentials.yaml.example .credentials.yaml
   # Edit .credentials.yaml with your API keys (OpenAI / OpenRouter / Anthropic)
   ```

3. **Run a Pipeline Smoke Test**:
   ```bash
   ./run.sh --config pipelines/vector-graphics-eval/config.yaml --smoke-test
   ```

4. **Generate Evaluation Tasks**:
   ```bash
   ./run.sh --config pipelines/vector-graphics-eval/config.yaml --count 1 --concurrency 1
   ```

---

## 🛡️ Quality Gates & Verification

Run the quality gate checker on any generated task directory to verify schema, score distribution, and trace manifest integrity:

```bash
# Run task quality gate check
./check_format.sh pipelines/vector-graphics-eval/example-task --check-traces
```

### Verification Criteria

| Gate | Target Metric / Rule |
|---|---|
| **Oracle Trace** | Must score **≥ 0.85** |
| **NOP Trace** | Must score **0.00** |
| **Agent Score Average** | Must be **< 0.50** (strictly below threshold) |
| **Score Spread Ratio** | `max_agent_score / avg_agent_score` target **> 1.15** |

---

## 📊 Advisory Data Quality Audit

Audit task prompts, verifiers, and solver trace statistics:

```bash
# Pre-rollout static audit (prompts, rubrics, verifiers)
python -m data_auditor.rl_data_quality --pre-rollout --task-dir pipelines/vector-graphics-eval/example-task

# Post-rollout trace analysis & reward statistics
python -m data_auditor.rl_data_quality --post-rollout --task-dir pipelines/vector-graphics-eval/example-task
```

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
