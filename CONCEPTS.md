# Concepts guide: what we use, and why

This file explains every tool, library, class and setting used in this
project. For each one: **what it is** and **why we use it**.

---

## 1. The big picture

```
 You (task)
    │
    ▼
 CodeAgent ──── loop: Think → Act → Observe ────┐
    │                                           │
    ▼                                           │
 LiteLLMModel ──► litellm ──► Ollama ──► qwen2.5:3b (the "brain")
    │                                           │
    ▼                                           │
 LLM writes Python code ──► sandbox runs it ──► tools (@tool functions)
    │                                           │
    └──────────── output = observation ─────────┘
                       │
                       ▼
                final_answer(...)
```

An **AI agent** is an LLM that can *take actions* (call tools, run code)
in a loop until a task is solved. A plain chatbot can only *talk*.

---

## 2. Project setup tools

### uv
- **What:** A very fast Python package and project manager (it replaces `pip` + `venv`).
- **Why:** One tool creates the virtual environment, installs packages and
  locks exact versions. `uv run file.py` runs inside the project environment
  with no activation step.
- **Commands we use:** `uv sync`, `uv add <pkg>`, `uv run <file>`.

### pyproject.toml
- **What:** The project's config file. It lists the dependencies we depend on directly.
- **Why:** It's the modern standard. uv reads and writes it (it replaces `requirements.txt`).

### uv.lock
- **What:** The exact version of every package, including dependencies of dependencies.
- **Why:** Anyone who runs `uv sync` gets the *identical* environment, with no
  "works on my machine" problems. Commit it to git.

### pytest
- **What:** The standard Python test runner. A dev dependency, so only needed for development.
- **Why:** It checks the tools and the invoice example without an LLM. Run `uv run pytest`.

### .python-version
- **What:** A file that pins the Python version for the project.
- **Why:** uv uses it to pick (or download) the right Python.

### .venv/
- **What:** The virtual environment, a private folder of installed packages.
- **Why:** It keeps this project's packages separate from other projects.
  **Never commit it** (it's in `.gitignore`); it can be rebuilt with `uv sync`.

### requirements.txt
- **What:** The older way to list dependencies.
- **Why it's still here:** It was used to import the dependencies into uv
  (`uv add -r requirements.txt`). It's now optional.

### .gitignore
- **What:** A list of files git must not track.
- **Why:** It keeps `.venv/`, `__pycache__/`, `.env` (secrets) and `.claude/` out of GitHub.

---

## 3. The model side

### Ollama
- **What:** An app that downloads and runs LLMs on your own computer.
  It serves them at `http://localhost:11434`.
- **Why:** It's free, private, works offline and has no API key. Good for learning.
- **Commands:** `ollama pull qwen2.5:3b`, `ollama serve`, `ollama run qwen2.5:3b`.

### qwen2.5:3b
- **What:** A small (3 billion parameter) open model from Alibaba.
- **Why:** It runs fast on a laptop and is good at code for its size.
- **Limitation:** Small models sometimes ignore tools or format things badly.
  For better results use `qwen2.5:7b` or `qwen2.5-coder:7b`.

### litellm (library)
- **What:** A library that talks to 100+ LLM providers (OpenAI, Anthropic,
  Gemini, Ollama, and more) through **one** interface.
- **Why:** Switching providers only means changing the `model_id` string
  (plus that provider's API key, e.g. `OPENAI_API_KEY`). The code stays the same:
  `get_model()` adds the Ollama-only settings (`api_base`, `num_ctx`) just for Ollama models.

### aiohttp (library)
- **What:** An async HTTP library that litellm uses to make network calls.
- **Why it's pinned (`>=3.10`):** An ancient version (1.0.5) was installed
  at first. It used `asyncio.async`, which is a syntax error in modern Python
  and crashed the very first run.

### LiteLLMModel (smolagents class)
- **What:** The smolagents wrapper that connects an agent to any LLM through litellm.
- **Why:** It's the most flexible model class, local or cloud.

```python
LiteLLMModel(
    model_id="ollama_chat/qwen2.5:3b",   # "provider/model"
    api_base="http://localhost:11434",   # where Ollama listens
    num_ctx=8192,                        # context window
    temperature=0,                       # deterministic output
)
```

| Setting | What | Why |
|---|---|---|
| `model_id` | `provider/model` name | `ollama_chat/` tells litellm to use Ollama's chat API |
| `api_base` | Server URL | Points to the local Ollama server |
| `num_ctx` | Context window, in tokens | Agent prompts are long (system prompt + tools + history). Ollama's default of 2048 cuts them off |
| `temperature` | Randomness (0 = none) | `0` gives the same answer every run, which small models need for reliable math and tool use |

**Other model classes:** `InferenceClientModel` (Hugging Face hosted),
`OpenAIServerModel` (any OpenAI-compatible server), `TransformersModel`
(runs the model inside Python).

---

## 4. The agent side

### smolagents (library)
- **What:** A small, simple agent framework from Hugging Face.
- **Why:** Very little "magic", so it's easy to see how an agent works.
  It's the library used in the Hugging Face Agents course.

### CodeAgent
- **What:** An agent whose actions are **Python code** written by the LLM.
- **Why we use it:**
  1. **Many actions in one step:** it can chain several tools at once (Ex 7 did 3 tools in 1 step).
  2. **Variables pass results** between tools; nothing has to be copied by hand.
  3. **Loops, if-statements, math** are all possible, which JSON can't express.
  4. **LLMs write Python well;** it's a large part of their training data.
  5. **Errors are normal Python errors** that the LLM can read and fix (Ex 6).
  6. **Free abilities:** math and formatting work with zero tools (Ex 1).
- **Cost:** generated code must run in a sandbox (see section 6).

```python
agent = CodeAgent(
    tools=[calculate_tax, add_tax],          # functions it may call
    model=model,                             # the brain
    instructions="You are InvoiceBot...",    # custom system-prompt rules
    max_steps=8,                             # safety limit
    additional_authorized_imports=["math"],  # extra allowed imports
)
result = agent.run("task in plain English")
```

| Parameter | What | Why |
|---|---|---|
| `tools` | List of `@tool` functions | Gives the agent abilities beyond plain Python |
| `model` | The LLM wrapper | The brain that decides what to do |
| `instructions` | Extra text added to the system prompt | Sets role, rules and output format (Ex 5) |
| `max_steps` | Maximum loop iterations | Stops endless loops; the agent stops after this many steps |
| `additional_authorized_imports` | Extra Python modules allowed | Everything else is blocked for safety |

### ToolCallingAgent (the alternative)
- **What:** An agent that outputs **JSON** tool calls, one at a time.
- **When to use it:** For simple single-tool tasks, when running generated code
  isn't safe, or with models trained mainly for JSON function calling.

### agent.run(task)
- **What:** Starts the Think → Act → Observe loop for a task.
- **Returns:** Whatever the LLM passes to `final_answer(...)`.

---

## 5. Tools

### @tool decorator
- **What:** Turns a normal Python function into a tool the agent can call.
- **Why:** smolagents reads the function's **name, type hints and docstring**
  and puts them in the system prompt. That's the only way the LLM knows the
  tool exists and how to use it.

```python
@tool
def calculate_tax(subtotal: float, tax_percentage: float) -> float:
    """
    Calculate the tax amount for a subtotal.      <- what it does

    Args:                                          <- REQUIRED section
        subtotal: Amount before tax.
        tax_percentage: Tax rate in percent, e.g. 16 for 16%.
    """
    return round(subtotal * tax_percentage / 100, 2)
```

**Rules we learned:**

| Rule | Why |
|---|---|
| Type-hint every argument and the return value | The LLM sees the types; `@tool` raises an error without them |
| Describe every argument under `Args:` | It's required, and it's how the LLM knows what to pass |
| Give examples in the docstring (`e.g. 16 for 16%`) | Stops mistakes like passing `0.16` |
| Return simple values (numbers, short strings) | The 3B model got confused by nested dicts (final project lesson) |
| Do the exact math in tools, not in the LLM | LLMs are bad at precise arithmetic; Python is exact |
| Test tools directly first (`calculate_tax(100, 16)`) | If the tool is wrong, the agent will be wrong too |

### Built-in tools in smolagents
- `final_answer`: always available; it ends the run and returns the result.
- `WebSearchTool`, `VisitWebpageTool`, and others can be added via `tools=[...]`.

---

## 6. The agent loop and safety

### Think → Act → Observe (the ReAct pattern)
| Phase | What happens | Where you see it |
|---|---|---|
| **Think** | The LLM reads the task plus everything observed so far | the "Thought:" text |
| **Act** | It writes Python code that calls tools | `ACT` in our trace |
| **Observe** | The agent runs the code; printed output or the error goes into memory | `OBSERVE` / `ERROR` in our trace |

This repeats until the code calls `final_answer(...)` or `max_steps` is reached.

### Errors are observations (Ex 6)
- **What:** When a tool raises an error, the agent **doesn't crash**.
  The error message becomes the observation for that step.
- **Why it matters:** The LLM reads it and fixes its code. So tools should
  raise **clear** errors that say how to fix the call:
  `ValueError("Unknown currency 'EUROS'. Use one of: PKR, USD, EUR, GBP")`.

### agent.memory.steps
- **What:** The list of every step the agent took (code, observations, errors).
- **Why:** Our `print_trace()` helper in `common.py` reads it to show the loop
  so you can debug the agent.

### System prompt
- **What:** The hidden instructions sent to the LLM before the task. smolagents
  has a long built-in one (output format, tool list, examples).
  View it with `print(agent.system_prompt)`.
- **Why `instructions=`:** It *adds* your rules without breaking the built-in format.
- **Tips for small models:** short numbered rules, the most important rule
  first, and an example of the exact code to write (this fixed the final project).

### Sandbox (local Python executor)
- **What:** smolagents runs the LLM's code in a restricted interpreter, not in normal Python.
- **Why:** The code is written by an AI and could be wrong or dangerous.
  Only safe built-ins and allowed imports work. In Ex 7 the model tried
  `import requests` and the sandbox blocked it.
- **For real projects:** `CodeAgent(..., executor_type="docker")` or `"e2b"` for full isolation.

---

## 7. Files in this project

| File | What it is | Concepts |
|---|---|---|
| `exercises/common.py` | Shared `get_model()` + `print_trace()` | LiteLLMModel, memory |
| `exercises/01_basic_agent.py` | Agent with no tools | LLM as brain |
| `exercises/02_custom_tools.py` | Invoice + temperature tools | Tools, actions |
| `exercises/03_multiple_tools.py` | Currency/discount/tax tools | Loop, errors, multi-step |
| `exercises/04_system_prompt.py` | Same question, with/without rules | System prompt |
| `exercises/05_invoice_agent.py` | Full invoice assistant | Complete agent |
| `tests/` | Tool, model-setup and invoice tests | Testing without the LLM |

---

## 8. Quick glossary

| Term | Meaning |
|---|---|
| **LLM** | Large Language Model; predicts text. The agent's brain |
| **Agent** | An LLM + tools + a loop that acts until the task is done |
| **Tool** | A function the agent may call |
| **Action** | The agent actually calling a tool (here: running code) |
| **Observation** | The result or error from an action, fed back to the LLM |
| **Step** | One Think → Act → Observe cycle |
| **System prompt** | Hidden instructions given to the LLM before the task |
| **Token** | A piece of a word; LLMs read and write in tokens |
| **Context window** | Maximum number of tokens the LLM can see at once (`num_ctx`) |
| **Temperature** | Randomness of output; 0 = always the same answer |
| **ReAct** | "Reason + Act": the Think → Act → Observe pattern |
| **CodeAct** | The idea that agents act by writing code; the basis of `CodeAgent` |
| **Sandbox** | A restricted environment that runs untrusted code safely |
