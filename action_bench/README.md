# Voice assistant action interpretation benchmark

The benchmark evaluates a single text request in a fixed home fixture and scores
the resulting action decision. The fixture, action vocabulary, JSON Schema, and
candidate instructions are in [contract.py](contract.py). All requests are single
turns. Run on the hardware you want to measure with Ollama available on loopback
and other inference workloads stopped.

```bash
python3 -m venv .venv-bench
.venv-bench/bin/python -m pip install -r requirements-bench.txt
.venv-bench/bin/python -m action_bench validate-data
.venv-bench/bin/python -m action_bench run --model lfm3:1.7b --repeat 1 --limit 6
.venv-bench/bin/python -m action_bench run --model lfm3:1.7b --repeat 3
```

The default comparison is `baseline` versus `schema`. Add the unconstrained
comparison with `--variant baseline --variant schema --variant prompt`.
The two candidate modes use the same instructions and sampling parameters.
The schema mode also sends Ollama the schema as a generation constraint. The
baseline preserves the live chat model's installed sampling settings. Use
`--think default` if the installed model cannot accept an explicit setting.

The baseline calls the production router and handlers. Recording boundaries
capture final timer and alarm arguments, device plans, and data requests.
Small fixed return values let handlers finish. Each case starts with fresh
fictional settings and schedule state. If a request goes to chat, the adapter
runs the real streamed Ollama call and stores its finished reply. The scorer
grades whether it dispatched the expected action. A claim in chat that an
alarm was set, for example, still scores as a missing action.

Decision time starts immediately before routing or calling Ollama. It ends at
a recorded action, resolved non-action outcome, or validated model output.
Response time includes the full HTTP reply for the candidate and complete chat
generation for baseline chat. For baseline tools it includes the recording
boundary and fixed reply. The candidate has no subsequent user-facing reply
stage. Compare decision latency for the same task and treat response latency
as a diagnostic of each path. A fast wrong decision has no value in the
correct-within-deadline metric. Timeouts count against accuracy and are reported
separately from completed response percentiles.

The runner is sequential. It uses a recorded shuffle seed for each pass and
the same case order for all variants within that pass. Variant order rotates.
Each variant gets one unscored warm-up per pass and requests keep the model
loaded. Cache behavior is whatever the installed runtime provides. Warm-up
records only measure a cold start if the model was unloaded beforehand.

The 68 pilot cases are authored development examples. They cover direct
commands, paraphrases, missing arguments, ordinary speech, unsupported
requests, and multiple actions. Exact status, action types, and arguments
determine the primary score. JSON object order is immaterial. Independent
actions can appear in either order. Cases with `ordered: true` require the
specified sequence. City and timer-label casing and surrounding whitespace
are normalized. Duplicate actions and invalid JSON keys are retained as
errors under the scoring rules. A request with an unsupported component must
return unsupported without dispatching a partial action.

Reports include per-case timing, the normalized decision, and the candidate's
raw Ollama response with runtime timing counters when available. The manifest
records the dataset hash, model digest and options, prompts, fixture, and
runtime. Report accuracy with the number of unique cases. Repetitions measure
stability and latency variation. For a publishable evaluation, freeze a fresh
independently reviewed test set by phrasing family before tuning, document its
provenance and license, and publish the run manifest with the result.

## Liquid decision model

Pull `d1-omni:600m` into the local Ollama instance and compare it with a saved
baseline/LFM3 run on the same dataset.

```bash
ollama pull d1-omni:600m
python3 -m action_bench run --variant d1 --repeat 1 \
  --compare-run eval-results/action-20261129-014826-405961
```

Liquid selects a tool from the action catalog or returns `no_action` or
`unsupported`. Python extracts and validates arguments and can ask for a missing
field. For explicit compound commands, Python splits the clauses and asks the
model once per clause. Selection latency includes clause splitting and all
Ollama requests. Decision latency also includes argument extraction and schema
validation. The first request is recorded separately as a warm-up.

The report scores exact operation names and count on requests that expect an
action for all three workflows. It also scores d1 on the full set, including
routing to the intended operation before asking for missing arguments. Full
decision accuracy still requires the correct arguments, clarification field,
and action order wherever the fixture specifies it. Treat this as a development
benchmark. The Python parser and tool descriptions were built with access to
the pilot cases.
