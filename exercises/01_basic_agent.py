"""
Exercise 1 — Basic question-answer agent
Unit 1 concept: the LLM is the BRAIN of the agent.

There are no tools here. The agent can only:
  1. think (the LLM reasons about the question), and
  2. write plain Python code that the agent runs for it.

Run:  uv run exercises/01_basic_agent.py
"""

from smolagents import CodeAgent

from common import get_model, print_trace

# 1. The brain: a local LLM served by Ollama.
model = get_model()

# 2. The agent: wraps the brain in a loop that runs the LLM's code.
#    tools=[] means "no extra abilities, only plain Python".
agent = CodeAgent(
    tools=[],
    model=model,
    max_steps=4,  # safety limit: stop if it hasn't finished after 4 steps
)

# 3. Ask a question. The LLM decides how to answer it.
question = (
    "A shop sells 3 notebooks at 250 PKR each and 2 pens at 40 PKR each. "
    "How much does the customer pay in total? Calculate it with Python, then "
    "call final_answer with one sentence that includes the total in PKR."
)
answer = agent.run(question)

# 4. Show the result and the steps the agent took to get it.
print_trace(agent)
print("QUESTION:", question)
print("ANSWER:  ", answer)
