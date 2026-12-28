# smolagents practice — Unit 1

Local practice for the Hugging Face Agents course, Unit 1, using
[smolagents](https://github.com/huggingface/smolagents) and a local
LLM (qwen2.5:3b) served by [Ollama](https://ollama.com).

## Setup

```bash
# 1. Install and start Ollama, then pull the model
ollama pull qwen2.5:3b

# 2. Install Python dependencies (creates .venv from uv.lock)
uv sync
```

Ollama must be running (`ollama serve` or the Ollama app) before any exercise.

> New to agents? Read **[CONCEPTS.md](CONCEPTS.md)**: every tool, library and setting used here, what it is and why we use it.

## Project structure

```
smolagents-practice/
├── first_agent.py            # very first agent (sum 1..100)
├── tool_agent.py             # first agent with a custom tool
├── exercises/
│   ├── common.py             # shared model setup + trace printer
│   ├── 01_basic_agent.py     # Ex 1
│   ├── 02_custom_tools.py    # Ex 2, 3
│   ├── 03_multiple_tools.py  # Ex 4, 6, 7
│   ├── 04_system_prompt.py   # Ex 5
│   └── 05_invoice_agent.py   # Ex 8 (final project)
├── pyproject.toml / uv.lock  # dependencies (managed by uv)
├── README.md
└── CONCEPTS.md               # what every piece is and why we use it
```

## Roadmap → files

| Ex | What to build | Unit 1 concept | File |
|----|---------------|----------------|------|
| 1 | Basic question-answer agent | LLM as the brain | `01_basic_agent.py` |
| 2 | Invoice calculator tool | Tools | `02_custom_tools.py` |
| 3 | Temperature converter tool | Actions | `02_custom_tools.py` |
| 4 | Agent that uses two tools | Think → Act → Observe | `03_multiple_tools.py 4` |
| 5 | Agent with custom instructions | System prompts | `04_system_prompt.py` |
| 6 | Agent that handles incorrect tool input | Errors & observations | `03_multiple_tools.py 6` |
| 7 | Agent that completes a multi-step task | Agent loop | `03_multiple_tools.py 7` |
| 8 | Small invoice assistant | Complete agent | `05_invoice_agent.py` |

## Run

```bash
uv run exercises/01_basic_agent.py
uv run exercises/02_custom_tools.py
uv run exercises/03_multiple_tools.py      # all of 4, 6, 7
uv run exercises/03_multiple_tools.py 6    # just one
uv run exercises/04_system_prompt.py
uv run exercises/05_invoice_agent.py       # press Enter for the sample invoice
```

Try a bigger model without editing code:

```bash
MODEL_ID=ollama_chat/qwen2.5:7b uv run exercises/05_invoice_agent.py
```

## Final project: Invoice Assistant

Type an invoice in plain English, e.g.

> Create an invoice for Ali Traders: 2 keyboards at 3500 each, 3 mice at 1200 each
> and 1 monitor at 42000. Apply 16% sales tax and a discount of 1000.

The agent extracts the items, then calls the tools
`calculate_subtotal → calculate_tax → calculate_final_amount → generate_invoice_summary`
and returns the invoice table plus an explanation:

```
Subtotal                                   52,600.00
Tax (16%)                                   8,416.00
Discount                                   -1,000.00
TOTAL (PKR)                                60,016.00
```

## What I learned (key Unit 1 ideas)

- **LLM = brain, tools = hands.** The LLM decides *what* to do; Python
  tools do the exact work (math, formatting, APIs).
- **Tool docstrings matter.** smolagents shows the LLM each tool's name,
  type hints and `Args:` docstring — that is all it knows about the tool.
- **Think → Act → Observe.** Each step the LLM writes code (Act), the
  output becomes the Observation, and the next step builds on it.
- **Errors are observations.** A tool that raises a clear `ValueError`
  doesn't crash the agent; the LLM reads the message and retries.
- **System prompt (`instructions=`)** sets role, rules and output format.
- **Small models need help:** `temperature=0`, simple tool inputs/outputs
  (plain numbers, not nested dicts), and an example in the instructions
  made the 3B model go from failing to reliable on the final project.
- **Name the tools in the task** for small models. Without that, qwen2.5:3b
  sometimes tried `import requests` or guessed exchange rates. The sandbox
  blocked the imports, which shows why agents run code in a restricted interpreter.
