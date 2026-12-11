# agent-evaluation

A repository for evaluating LLM agents.

![How agent-eval works](docs/how-it-works.svg)

## What is this?

An AI agent is a program that uses a language model to get things done: it reads a
request, decides which tools to use (search, a calculator, a trading API), and answers.
Agents are hard to trust because they don't behave the same way twice, and a small
change to a prompt or a model can quietly make them worse.

This project is **an exam for AI agents**:

- You write the questions once, together with what a good answer looks like.
- The agent sits the exam several times, since its answers vary from run to run.
- Everything it does is recorded, not just its final answer: which tools it used,
  with which inputs, how long it took and what it cost.
- Each attempt is graded by automatic checks, and by an AI judge for the things
  a simple check can't see, like whether the answer made up a number.
- You get a report card, and it's compared with the last one. If a change made
  the agent worse, you find out before your users do.

## In more detail

`agent_eval` is a small, dependency-light framework for testing tool-using and
multi-agent LLM systems the way they actually fail: wrong tool, wrong arguments,
wrong order, made-up numbers, flaky behaviour across runs, cost and latency creep.
It runs offline out of the box (a rule-based toy agent), and plugs into Claude
tool-use agents and LangGraph graphs.

## Quick start

```bash
pip install -e ".[dev]"            # core + pytest (no API key needed)
pytest
agent-eval run evals/toy_agent_eval.py --trials 3 --baseline evals/baselines/toy_agent.json
```

```
== toy_agent ==  8 cases x 3 trials
pass rate        79.2%
pass@3           87.5%   (solved at least once)
pass^3           75.0%   (solved every time)
...
failing cases:
  weather-unknown-city (33%) contains: missing ['Atlantis']; tools: missing ['get_weather']
  weather-compare (0%) tool_sequence: expected order ['get_weather', 'get_weather'], got ['get_weather']
```

The toy agent fails two cases on purpose (it only looks up one city, and
sometimes guesses instead of calling a tool) so you can see what failures look like.

Live agents (these cost money):

```bash
pip install -e ".[anthropic]"      # or ".[langgraph]"
ant auth login                     # or set ANTHROPIC_API_KEY
agent-eval run evals/claude_agent_eval.py --trials 3
agent-eval run evals/langgraph_agent_eval.py
```

## Design

| Concept | What it is | Where |
|---|---|---|
| **Case** | One task: input (a prompt, or a list of user turns), expectations, tags | `core.py`, datasets in `evals/datasets/*.jsonl` |
| **Trial** | One run of the agent on a case. Each case runs `k` times because agents are non-deterministic | `runner.py` |
| **Trajectory** | Everything recorded in a trial: messages, tool calls with args/results/errors, final output, tokens, cost, latency | `core.py` |
| **Grader** | `(case, trajectory) -> Score`, or `None` if it doesn't apply to that case | `graders/` |
| **Eval** | Cases + agent + graders + trials, defined in a Python file | `evals/*_eval.py` |

### Grading: outcome and trajectory

Grade the final answer **and** how the agent got there. Use the cheapest grader
that can check a property:

1. **Code graders** (`graders/code.py`): deterministic, free, run on every commit.
   They read their expectations from the dataset, so cases stay declarative:

   | `expected` key | Checks |
   |---|---|
   | `output_equals`, `contains`, `not_contains`, `regex` | final output |
   | `tools` | each tool called (`[]` = no tools allowed) |
   | `tool_sequence` | tools called in this order (gaps allowed) |
   | `tool_args` | a call of the tool had these arguments |
   | `forbidden_tools` | never called |
   | `max_tool_calls`, `max_latency_s`, `max_cost_usd` | efficiency budgets |

2. **LLM judge** (`graders/judge.py`, `RubricJudge`): for what code can't check
   (tone, groundedness, correct reasoning). It grades one criterion at a time,
   writes its reasoning before each verdict, fails anything it can't verify from
   the transcript, and returns structured JSON. Criteria come from the judge
   (global) and from `expected.rubric` (per case); `expected.reference` is shown
   as a reference answer. Calibrate a judge against a few dozen human-labelled
   transcripts before trusting its numbers.

3. **Humans**: every run writes `transcripts.md`. Read failures regularly; most
   eval bugs (a wrong expectation, an ambiguous task) are found this way.

### Metrics

- **pass rate**: mean over all trials.
- **pass@k**: case solved at least once in k trials (capability: *can* it do this?).
- **pass^k**: case solved in *every* trial (reliability: will it do this for users every time?).
  A large gap between the two means the agent is flaky.
- Per grader, per tag, error count, latency p50/p95, tokens, agent and judge cost.

### Regression suites

Keep two kinds of eval: **capability** evals (hard, low pass rate, show progress)
and **regression** evals (should stay at ~100%). Save a baseline and gate changes on it:

```bash
agent-eval run evals/toy_agent_eval.py --baseline evals/baselines/toy_agent.json --update-baseline  # record
agent-eval run evals/toy_agent_eval.py --baseline evals/baselines/toy_agent.json                    # exits 1 on regression
```

A regression is an overall pass-rate drop beyond `--tolerance`, or any case that
passed every trial in the baseline and no longer does. `--min-pass-rate` adds an
absolute floor. CI (`.github/workflows/ci.yml`) runs the tests and the offline eval.

Each run writes `runs/<timestamp>-<name>/` with `results.json` (every trial, score and
trajectory), `summary.txt` and `transcripts.md`.

## Plugging in your agent

Anything with `async def run(self, case, ctx) -> Trajectory` is an agent.

**LangGraph** (single or multi-agent, any compiled graph with a `messages` state):

```python
from agent_eval.integrations.langgraph import LangGraphAgent
agent = LangGraphAgent(my_compiled_graph)
```

Tool calls, tool results and errors, token usage and cost are extracted from the
message history. Named agents are recorded in order in
`trajectory.metadata["agent_path"]`, so you can write a grader that checks routing
(e.g. "the supervisor handed off to `risk_agent` before `execution_agent`").
Multi-turn cases are replayed turn by turn. Override `build_input` if your graph
state needs more than messages.

**Your own loop**: record tool calls with `ToolRecorder` (see `examples/toy_agent.py`
and `examples/claude_agent.py`), or wrap a plain function with `FunctionAgent`.

**Multi-turn with a simulated user**: `simulate.py` has `ScriptedUser`
(deterministic, for regression suites), `LLMUser` (persona + goal, for coverage)
and `converse()` to drive them against your agent.

## Models

`models.Model` is a two-method protocol (`complete`, `complete_json`) used by
judges and simulated users; implement it for any provider or gateway (OpenAI,
Gemini, a LiteLLM proxy). `AnthropicModel` is the default: `claude-opus-5-5`
(override with `AGENT_EVAL_MODEL`), effort `medium`, structured JSON output for
verdicts, and server-side refusal fallbacks on. Prices for cost tracking live in
`models.PRICES`.

## Adding an eval

1. Write cases in `evals/datasets/<name>.jsonl`, one JSON object per line:
   ```json
   {"id": "fx-usd-try", "input": "Convert 100 USD to TRY", "expected": {"tool_args": {"convert_currency": {"amount": 100, "from_ccy": "USD", "to_ccy": "TRY"}}, "contains": ["3,450"]}, "tags": ["currency"]}
   ```
   Start with 20-50 cases taken from real failures and real user requests, cover
   both cases where the agent should act and where it shouldn't, and make sure
   each task is unambiguous enough that a careful human would pass it.
2. Create `evals/<name>_eval.py` exposing `build_eval()` that returns an `Eval`.
3. Add custom graders as plain functions `(case, traj) -> Score | None`.
4. Run it, read the transcripts, fix the eval before fixing the agent, then save a baseline.

## Layout

```
agent_eval/
  core.py           Case, Trajectory, ToolCall, Score, results
  agent.py          Agent protocol, FunctionAgent, ToolRecorder
  dataset.py        JSONL / YAML / JSON loaders, tag filters
  runner.py         Eval, run_eval (trials, concurrency), summary metrics
  report.py         console summary, run artifacts, baselines
  models.py         Model protocol, AnthropicModel, prices
  simulate.py       simulated users for multi-turn evals
  graders/code.py   deterministic graders
  graders/judge.py  RubricJudge
  integrations/langgraph.py
  cli.py            agent-eval run ...
examples/           toy agent, Claude agent, LangGraph agent, shared tools
evals/              eval definitions, datasets, baselines
tests/
```
