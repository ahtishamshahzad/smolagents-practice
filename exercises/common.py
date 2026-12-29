"""
Shared helpers for all exercises.

Every exercise needs the same LLM connection, so it lives here once.
Each exercise file does:  from common import get_model, print_trace

Switch models without editing code, e.g.:
    MODEL_ID=ollama_chat/qwen2.5:7b uv run exercises/01_basic_agent.py
"""

import os

from smolagents import LiteLLMModel


def get_model() -> LiteLLMModel:
    """Create the LLM 'brain' used by every agent.

    LiteLLMModel talks to many providers through one interface.
    The "ollama_chat/" prefix tells litellm to call a local Ollama server.
    """
    # Which model to use: env var if set, otherwise the small local qwen.
    model_id = os.getenv("MODEL_ID", "ollama_chat/qwen2.5:3b")

    # These settings only make sense for Ollama. A cloud model must not get
    # them, or its requests would be sent to the local Ollama server.
    ollama_settings = {}
    if model_id.startswith("ollama"):
        ollama_settings = {
            # Where Ollama listens (default Ollama port).
            "api_base": os.getenv("OLLAMA_API_BASE", "http://localhost:11434"),
            # Context window size. Agents send long prompts (system prompt +
            # tool descriptions + history), so 2048 (Ollama's default) is too small.
            "num_ctx": 8192,
        }

    return LiteLLMModel(
        model_id=model_id,
        # 0 = always pick the most likely token -> same answer every run.
        # Small models are much more reliable for math/tool use this way.
        temperature=0,
        **ollama_settings,
    )


def print_trace(agent) -> None:
    """Print the Think -> Act -> Observe loop the agent went through.

    After agent.run(), every step is stored in agent.memory.steps.
    ActionStep objects hold the code the LLM wrote (Act) and the
    output / error it got back (Observe).
    """
    print("\n" + "=" * 60)
    print("AGENT TRACE (Think -> Act -> Observe)")
    print("=" * 60)
    for step in agent.memory.steps:
        # Only ActionSteps have code/observations; skip the task/system steps.
        if not hasattr(step, "code_action"):
            continue
        print(f"\n--- Step {step.step_number} ---")
        if step.code_action:
            print("ACT (code the LLM wrote):")
            print(step.code_action)
        if step.observations:
            print("OBSERVE (what the code printed/returned):")
            print(step.observations.strip())
        if step.error:
            # Errors are not crashes: the agent sees them and tries again.
            print("ERROR (sent back to the LLM so it can fix itself):")
            print(step.error)
    print("=" * 60 + "\n")
