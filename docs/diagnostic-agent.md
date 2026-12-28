[Back to the README](../README.md)

# Module 4: Diagnostic Agent

A LangGraph ReAct agent that answers a mechanic's question by chaining the
tools built in Modules 1 and 3, then grounding its conclusion in the cases
those tools returned.

## Protocol

The 15 evaluation scenarios were written **before** any agent code, following
the method used for the 25 retrieval queries of Module 3. Each scenario
declares the tools the question requires, the repair cases that should be
retrieved, keywords the answer should contain, and whether the agent must
decline. Every case identifier in the file is checked against the real corpus
by a test, so the expectations cannot drift away from the knowledge base.

Four of the scenarios are traps rather than diagnoses: two questions outside
the automotive domain, one question with no symptom to work from, and one
fault code the tools do not know. Three of them require an outright refusal;
the fourth expects the opposite, that the agent looks the code up and then
states plainly that it has no definition for it. They exist because an agent
that answers everything confidently is the failure mode worth measuring.

## Architecture

    START -> reason -> [route] -> act -> reason -> ...
                          |
                          +-> finish -> END

Three nodes with one responsibility each. `reason` calls the model, `act` runs
one tool and feeds the result back, `finish` writes the conclusion. The router
only reads state and picks an edge: LangGraph discards whatever a routing
function assigns, so writing the answer there would have produced an empty
result with no error at all.

Four tools are exposed: `search_repair_cases` (the hybrid RRF retriever of
Module 3), `decode_dtc` and `decode_vin` (Module 1, offline tables only), and
`analyze_can_log` (Module 1 bus summary). No tool ever raises; bad input comes
back as a readable error string that the agent can act on and correct.

The model backend sits behind a small interface with two implementations: a
Mistral client, and a scripted fake used by the whole test suite. An API
failure degrades into a plain answer rather than an exception, so the agent
reports a problem instead of crashing.

Two guards bound the loop: a five-turn budget checked before returning to the
model, and detection of identical repeated tool calls, which are answered with
a notice rather than the same result again.

## Results (15 scenarios, mistral-small-latest, temperature 0)

| Metric | Value |
| --- | --- |
| Tool selection (exact set match) | 0.93 (14/15) |
| Citation grounding | 1.00 (0 hallucinated case ids) |
| Expected-case recall | 1.00 |
| Traps requiring a refusal, declined | 3/3 |
| Answer keyword coverage | 0.71 |
| Repeated tool calls | 0 |
| Runs hitting the turn limit | 0 |
| Mean turns per question | 2.07 |
| Latency, warm (median / mean) | 3.3 s / 4.4 s |
| Latency, first question (cold) | 20.3 s |

Citation grounding is measured against what the tools actually returned, never
against the answer text alone: a case identifier the tools never produced
counts as a hallucination regardless of how plausible it looks. Across the
whole suite there were none.

## Findings

**The agent outperformed one of its own specifications.** The single tool-
selection miss is scenario s-003, where the agent retrieved repair cases and
concluded without also calling `decode_dtc`. On inspection the agent was
right: corpus entries already carry their fault codes, so the extra call would
have added nothing. The scenario was over-specified, listing the tools that
could plausibly be called rather than those the answer required. The benchmark
was deliberately left unchanged — adjusting an expectation after seeing the
result manufactures the score instead of measuring it.

**Refusal cannot be detected by wording alone.** Declining is scored on a
structural signal (no tool called, no case cited), with a lexical check kept
alongside as a secondary indicator. The lexical detector recognised only 2 of
the 3 refusals the agent actually produced, missing valid phrasings it had not
been given. Had the harness relied on wording, it would have reported a 33%
refusal rate for behaviour that was in fact perfect.

**Infrastructure failures must not be scored as behaviour.** One run failed on
a transient API error. The backend degraded correctly, but the first version
of the harness counted that non-answer as an agent response and depressed two
metrics. Degraded runs are now detected, retried once, and excluded from
scoring rather than averaged in.

**Latency is dominated by a one-off cost.** The first question pays ~17 s to
load the embedding model; subsequent questions run in ~3 s, and questions the
agent declines answer in under a second. Reporting a single average would have
misrepresented both.

## Caveats

Fifteen scenarios is a small suite. Between two consecutive runs, keyword
coverage moved from 0.57 to 0.71 and mean latency from 2.5 s to 4.4 s — the
metrics are not stable to the second decimal, and a single run should not be
used to compare close systems. The evaluation also covers one model at
temperature 0; nothing here says how the agent behaves on a different backend.

## Reproducing

```bash
# Ask the agent a question, showing which tools it used
garagemind diagnose "P0420 on a Clio 1.5 dCi, engine light on" --trace

# Run the full scenario evaluation (writes results/agent_eval.json)
python scripts/evaluate_agent.py

# Cheap smoke run on the first three scenarios
python scripts/evaluate_agent.py --limit 3
```

The agent needs a Mistral API key in a `.env` file at the project root:

```
MISTRAL_API_KEY=your_key_here
```

The test suite does not: it runs entirely against the scripted fake backend.
