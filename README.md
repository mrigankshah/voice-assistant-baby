# Voice Assistant Baby

The Pi can chat by typed text or listen through Moonshine and print a reply from Ollama. Both modes list the models installed in Ollama, let you choose one, and remember a short conversation history. Explicit command words route weather, clock, settings, timers, and alarms through Python without a model classification call. Other questions go straight to Ollama and stream as they are generated. Spoken replies will come later.

## Run on the Pi

1. Confirm Ollama is installed, running, and has at least one model:

   ```bash
   ollama list
   ```

2. After committing and pushing these files from Windows, pull this repository on the Pi and run from its directory:

   ```bash
   git pull --ff-only origin main
   python3 assistant.py
   ```

3. Choose a model number and type a message. Use `/model` to switch models, `/reset` to clear the conversation, or `/quit` to exit.

The script uses Ollama's local API at `http://127.0.0.1:11434`. That HTTP connection stays on the Pi; it does not send your speech or prompts to the internet. You do not need to leave an interactive `ollama run <model-name>` session open. If `ollama list` cannot connect, start the Ollama service using your Pi's existing setup before running the script.

## Ask about the weather

Choose your installed LFM2.5-1.2B-Instruct model and try a typed question first:

```text
What's the weather in Boston today?
Will it rain in Boston tomorrow?
```

Then try the same question by voice with "Hey Baby". The command router identifies the request, and Python gets current conditions or a forecast from [Open-Meteo](https://open-meteo.com/en/docs). Location and forecast requests go to Open-Meteo over the internet. Ollama and Moonshine remain local. No weather API key or extra Python package is needed for personal use.

You can set a default location on the Pi before starting either program, so "What's the weather?" works without naming a city:

```bash
export WEATHER_DEFAULT_LOCATION="Boston, Massachusetts"
./.venv/bin/python voice_assistant.py
```

You can also change weather preferences by voice or in typed chat:

```text
Hey Baby, set my default city to Boston, Massachusetts.
Hey Baby, use Celsius by default.
Hey Baby, what's the weather tomorrow?
```

Say "use Fahrenheit by default" to switch back, or "clear my default city" to require a city in each weather question. The assistant confirms each change. Preferences are saved on the Pi in `assistant_settings.json` and survive restarts; this file is excluded from Git. A saved city takes priority over `WEATHER_DEFAULT_LOCATION`.

For each weather question, a city you name takes priority. A follow-up such as "and tomorrow?" keeps the last weather location. "At home" uses your saved default city, and a fresh weather question without a city uses that default too. If no city is available, the assistant asks for one. Python checks locations and dates against your words before it runs the lookup. The assistant keeps this active task in memory alongside the conversation history, and `/reset` clears it.

The weather workflow covers current conditions and daily forecasts up to 16 days ahead. Temperature defaults to Fahrenheit but can be changed to Celsius. The first matching city is named in the answer; give a state or country if the name is ambiguous. If the internet or weather service is unavailable, the assistant reports that instead of guessing. Say "weather" or "forecast" for a new lookup; "Will it rain?" alone goes to ordinary conversation.

"What time is it?" gives only the time, "What's today's date?" gives only the date, and "What's the date and time?" gives both. These questions read the Pi's clock directly. Check `timedatectl status` on the Pi if the reported date, time, or timezone is wrong.

For a named month and day without a year, such as "September 28th", the weather workflow finds the matching date in the returned forecast. This can resolve to the current or next calendar year. If the date is beyond the available 16-day forecast, it reports that limit.

To see how a request was interpreted and executed, add `--debug-tools` to either command:

```bash
./.venv/bin/python assistant.py --debug-tools
./.venv/bin/python voice_assistant.py --debug-tools
```

Debug lines show the command route (`[route]`), the chosen location and date, and the tool result or error. They appear separately from the assistant's answer. Leave the flag off for normal use.

## Timers and alarms

Try typed commands first, then add "Hey Baby" when speaking:

```text
Set a timer for ten minutes
Set a pasta timer for five minutes
List my timers
Cancel timer number 2
Set an alarm for tomorrow at 7 AM
Set a weekday alarm for 7 AM
List my alarms
Cancel alarm number 3
```

Timers and alarms are saved in `assistant_schedule.sqlite3`, which is excluded from Git. IDs are shown when created. Multiple active items can coexist; an ambiguous cancellation asks for a number. An alarm with no date uses the next occurrence of its time. Say AM/PM or use a 24-hour time such as 19:00. One-time, daily, and weekday alarms are supported. The Pi's local timezone controls alarms. Timers can last up to seven days. Questions such as "What is a timer?" go to ordinary conversation. Requests for multiple actions in one utterance ask you to split them.

When a timer or alarm fires, the assistant prints `[Schedule]` in the terminal. It does not play a sound yet. The typed or voice app checks the local schedule while running. To keep schedules firing when the assistant app is closed, run the independent scheduler:

```bash
python3 scheduler_service.py
```

For automatic startup on a Pi where this repository is at `~/voice-assistant-baby`, install the included user service:

```bash
mkdir -p ~/.config/systemd/user
cp systemd/voice-assistant-scheduler.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now voice-assistant-scheduler.service
```

Use `journalctl --user -u voice-assistant-scheduler.service -f` to watch terminal notifications. If you need it to run after logout, enable user lingering with `sudo loginctl enable-linger "$(whoami)"`. Check the unit's paths first if your checkout is elsewhere. After a restart, future events stay scheduled; an event missed while everything was off fires once on return. The scheduler never sends messages or calls external services.

## Try the microphone

Your existing Moonshine command is `moonshine-voice mic --language en --model-arch 4`. Confirm it transcribes speech, then stop it with Ctrl+C. Since Moonshine is installed in the repo's `.venv`, run:

```bash
./.venv/bin/python voice_assistant.py
```

Choose an Ollama model and start with **"Hey Baby"**. You can say "Hey Baby, explain black holes" in one utterance, or say the wake phrase and then ask your question. The phrase must be at the beginning of the transcribed utterance; case and punctuation do not matter.

After each reply, you have **15 seconds** to start a follow-up without repeating the wake phrase. Speaking within that window keeps the conversation active through your question and the next reply. The timer does not run while you are speaking, pausing within your question, or waiting for Ollama. After it expires, the screen shows `[Waiting for "Hey Baby".]`. Say **"go to sleep"**, **"please go to sleep"**, or **"go to sleep now"** during an active conversation to return to waiting and clear conversation context. Timers and alarms remain active. An ordinary conversation timeout retains history.

Chat requests use Ollama's `keep_alive: -1` option so the selected model stays loaded after a reply instead of unloading when idle. The first chat after starting Ollama still needs to load the model. This reserves memory even while idle; `ollama stop <model-name>` releases it manually. An Ollama restart or loading other models can still require a reload.

To cancel a timer or alarm, digits and spoken numbers both work: **"Cancel alarm number one"**, **"Cancel timer number two"**, or **"Cancel alarm #1"**. If asked which one to cancel, you can answer **"one"** or **"number one"**.

Moonshine still listens and transcribes locally while waiting, but ordinary conversation is ignored and is not sent to Ollama. The assistant disables returned audio data from Moonshine's transcripts because it only needs the recognized words; this avoids the slowdown measured in the Pi diagnostics. During an active conversation, nearby speech is treated as directed at the assistant; this does not identify individual speakers.

The assistant waits for 1.5 seconds of extra quiet after Moonshine finishes a speech segment before responding. If you resume speaking during that wait, it combines the segments into one question. The program then prints the transcript, routes explicit commands, and streams ordinary chat replies. Say **“Hey Baby”** again to interrupt chat and ask a different question, or say **“Hey Baby, stop”** to end the current reply. The interrupted answer is not kept in conversation history. Device commands finish and report their result. A new request that starts with “Hey Baby” waits for the command to finish. Press Ctrl+C to stop. Moonshine architecture 4 is Small Streaming; this mode uses the same architecture. Replies are currently printed rather than spoken.

To change the follow-up window, run `./.venv/bin/python voice_assistant.py --conversation-timeout 5` (seconds). This is separate from the short pause within a question.

To wait longer after a pause, run `./.venv/bin/python voice_assistant.py --pause-seconds 2.5` from the repo on the Pi. Use a smaller value if it feels too slow.

If you set up automatic activation, `python voice_assistant.py` works too.

## Start Baby at boot

For headless startup, configure automatic login or enable lingering for the
user running Baby. Create a local `systemd/voice-assistant-baby.service` using
the example below. Adjust the project path and model tag for your installation.

```ini
[Unit]
Description=Voice Assistant Baby microphone listener
Wants=pipewire.socket wireplumber.service
After=pipewire.socket wireplumber.service
StartLimitIntervalSec=0

[Service]
Type=simple
WorkingDirectory=%h/Projects/voice-assistant-baby
ExecStart=%h/Projects/voice-assistant-baby/.venv/bin/python -u voice_assistant.py --model lfm3:1.7b
Restart=on-failure
RestartSec=5s
KillSignal=SIGINT

[Install]
WantedBy=default.target
```

Enable it from the project directory:

```bash
systemctl --user enable --now "$PWD/systemd/voice-assistant-baby.service"
```

Watch Baby's terminal output with `journalctl _SYSTEMD_USER_UNIT=voice-assistant-baby.service -f`.
To run Baby manually, stop the service first with
`systemctl --user stop voice-assistant-baby` so only one process uses the mic.

## Control the living-room lights

Install the optional BLE dependency on the Pi with `./.venv/bin/python -m pip install -r requirements-lights.txt`.
Put your MELK-OA21 Bluetooth address in `living_room_light_address.txt` in the
project directory. The assistant connects on the first light command and keeps
the connection open until it drops or the assistant exits. If it can't connect,
disconnect from the light in the phone app and try again.

Try these in typed chat or say them after “Hey Baby”:

- “Turn on the light” or “Switch on the light.”
- “Switch the lights off.”
- “Set the lights to thirty percent.”
- “Set the lights to warm white.”
- “Play the Sunrise scene.”
- “Reconnect to the light.”

Solid colors replace the current effect. The light runs Sunrise on its own after
receiving the command. Reconnect checks the existing connection or opens a new
one if needed, then reports whether Baby found the light's controls.

Baby prints a `[route]` line for each routed request. Run
`./.venv/bin/python voice_assistant.py --debug-tools` to also see Bluetooth
connection attempts, packet bytes, and the write result. The
OA21 typically uses writes without a device acknowledgment.

## Control music on the WiiM

Put the Amp's local IPv4 address in `wiim_amp_address.txt` in the project
directory. With the Pi and Amp on the same local network, say “Hey Baby, pause the music,” then
“Hey Baby, resume the music” or “Hey Baby, play music.” Play resumes existing
playback. Baby checks the Amp's reported state before confirming the action.

- “Skip to the next track,” “play the next song,” and “next song” send one skip.
- “Turn up the volume” and “increase the volume” add 10 percentage points.
  “Turn down the volume” and “decrease the volume” subtract 10 points.
- “Increase the volume to 50 percent” sets an absolute volume. “Decrease the
  volume by 20 percent” subtracts 20 percentage points from the current level.
- “Switch input method to Wi-Fi,” “switch input method to Bluetooth,” and
  “switch input method to Line In” select an audio input on the Amp.

## Diagnose microphone slowdowns on the Pi

Stop the assistant and any other microphone programs, then run in the same Python
environment you use for Moonshine:

```bash
python3 diagnose_audio.py
```

If Moonshine is in the repository's virtual environment, use
`./.venv/bin/python diagnose_audio.py` instead. No additional Python packages are
needed beyond your existing Moonshine installation.

The default is **30 minutes of listening**, plus model loading and shutdown:
15 minutes of Tiny Streaming with returned audio enabled, followed by 15 minutes
in a fresh process with returned audio disabled. Both phases use the same
instrumentation and suppress transcript printing. This isolates the cost of
returning audio; it is not an exact reproduction of the Moonshine CLI's terminal
rendering. Use a similar mix of short sentences, longer speech, and quiet in each
phase. An identical audio clip played from another device gives a more repeatable
comparison. Do not run the two phases concurrently.

The controller prints status every 30 seconds and samples the worker's current
RAM, swap allocation, CPU and thread count every second on Linux. A separate
worker heartbeat reports audio overflow notifications, estimated audio backlog,
transcript parsing time, processing time, and returned audio duration. CPU 100%
means approximately one occupied core. Backlog includes audio currently being
processed, excludes already lost microphone samples, and is approximate while
counters are updating. Parsing measures Python conversion; processing includes
audio ingestion, any triggered decoding, parsing, and listeners. The decode time
reported on completed lines is not the full pipeline cost.

Results go into a timestamped `diagnostics/` directory, excluded from Git:

- `summary.json`: outcomes and aggregate measurements for each phase.
- Each phase's `metrics.csv`: measurements over time.
- Each phase's `environment.json`: versions, audio device, settings, and a source
  fingerprint to identify the installed microphone implementation.
- Each phase's `worker.log`: startup messages and errors; no transcript callbacks
  print text, and the runner does not save recordings.

Send back the summary and CSV files; include environment and worker logs if a
phase fails. Ctrl+C saves partial results and stops the current worker. The
controller enforces the time limit even if the worker is stuck, and records when
forced termination was necessary. A startup timeout of five minutes permits
model loading/downloads without using listening time.

**If baseline stays healthy, the comparison is inconclusive.** Run longer than
the usual time to failure. Model warmup, different speech, other programs and
microphone noise can affect results. A growing heartbeat age means worker
measurements may be stale; independently collected CPU/memory still help.

Other experiments are selectable individually, each 30 minutes by default:

| Command suffix | Experiment |
| --- | --- |
| `--scenario baseline` | Tiny, returned audio enabled |
| `--scenario no-audio` | Tiny, returned audio disabled |
| `--scenario capture` | Microphone capture and discard, no Moonshine |
| `--scenario vad` | Moonshine VAD/segmentation, STT decoding disabled |
| `--scenario slower` | Returned audio disabled; transcription interval 1 second |
| `--scenario final-only` | Returned audio disabled; decode completed lines only |
| `--scenario host-block` | Returned audio disabled; host chooses capture block size |
| `--scenario larger-block` | Returned audio disabled; 2048 frames instead of 1024 |
| `--scenario buffered` | Returned audio disabled; request 0.2 seconds capture latency |

For example:

```bash
python3 diagnose_audio.py --scenario capture --minutes 30
python3 diagnose_audio.py --scenario no-audio --model small --minutes 30
python3 diagnose_audio.py --scenario no-audio --sample-rate 0 --minutes 30
```

`--sample-rate 0` selects the input device's native default rate; the normal
request is 16000 Hz mono. Moonshine can fall back to a supported native rate,
which is recorded in the CSV. The capture-only probe deliberately does not
silently change rates: if 16000 is unsupported, specify the same actual rate
shown in the Moonshine run. These tests don't add a second resampler.

Use `python3 -m sounddevice` to list devices and `--device 2` (with your actual
input index) to select one explicitly. `--latency 0.3` adjusts the buffered
experiment only. The default device latency may already be higher than 0.2;
compare the actual values in the CSV before interpreting that experiment.

The runner instruments private Moonshine capture/parsing methods. It reports an
error if the expected API is absent, rather than silently running an unmeasured
test. It does not change the installed package. Buffer clearing, stream rotation,
and a wake detector are deliberately not part of this comparison: restarting
sessions would obscure the accumulation we are trying to measure.

## Evaluate the current router

The live router uses explicit command patterns. It does not call a model to
classify requests. Short weather follow-ups and pending timer/alarm answers keep
their task context; unrelated questions go to ordinary conversation. Commands
without enough information ask for a specific missing field. Patterns will not
cover every phrasing, so use the command examples above as a starting point.

To test this actual routing path on the Pi without executing workflows, run:

```bash
python3 evaluate_routing.py --repeat 3
```

No installed model or Ollama service is needed. It saves `report.md`, `results.jsonl`, and
`metadata.json` in a new `eval-results/routing-*` directory. The older test cases
include requests without explicit command words, so failures there can be the
expected result of the new command vocabulary. Grade real spoken commands too.

## Evaluate real model tool decisions (previous architecture)

Run this on the Pi with Ollama running. Stop the voice assistant first so its
audio and model work do not distort the timing. This needs only standard Python;
it uses the real installed LLM but never executes tools or changes preferences.

Start with a five-case check and select your LFM model from the numbered list:

```bash
python3 evaluate_tools.py --limit 5
```

Then run all 32 starter cases three times to measure inconsistent decisions:

```bash
python3 evaluate_tools.py --repeat 3
```

Each case is an independent conversation; follow-up cases include a fixed
conversation history. The fixture date is September 25, 2026, the default city
is Boston (Chicago in one case), and the temperature unit is Celsius. Your own
saved settings are not used. Cases cover weather, clock requests, preferences,
follow-ups, negations, hypothetical requests, and ordinary chat.

The terminal prints the output folder. Read its `report.md` for failures and
timings, `results.jsonl` for full model replies, and `metadata.json` for model
parameters, templates, test prompts, and Ollama version. Results under
`eval-results/` are excluded from Git. Ctrl+C preserves completed cases and a
partial report. Run duration depends on model speed; this is not a fixed-duration
test. Each request has a 300-second timeout.

To compare models you have already installed, use their exact names from
`ollama list`, repeating `--model` for each model:

```bash
python3 evaluate_tools.py --model "FIRST-MODEL-NAME" --model "SECOND-MODEL-NAME" --repeat 3
```

Start with installed sampling defaults. Later, make a separate controlled run
with `--temperature 0.1`. Thinking is also left at the model default; use
`--think off` only if the model supports it. The default generation cap is 512
tokens per case. `token_limit` indicates a truncated response, not a reliable
tool decision; increase `--num-predict` or use a supported non-thinking mode.

This is a **baseline of the former direct tool-calling design**. The application
now uses explicit Python command routing; this evaluator
still sends the former tool list and prompt so the old results remain comparable.
It does not measure the new interpreter or execute a complete tool loop, grade answer
text, or test speech recognition. A no-tool pass only means the model didn't call
a tool, so inspect the reply for invented facts. A weather decision may omit the
city or explicitly provide the configured default; an unrelated invented city
fails. Timings include loading and thinking and measure the complete first
response, not time to the first streamed token. The raw results include Ollama's
separate timing fields. Compare accuracy as well as speed.

Add your real failure transcripts to `tool_eval_cases.json` (or a separate file
passed with `--cases`). Each case has an `id`, `prompt`, optional `history`, and
`expected` list of calls with `name` and `arguments`. An empty list means no tool
should be called. Expected argument matching is strict except for whitespace,
capitalization, and default weather city/day values; inspect failures for valid
alternative phrasing before treating the score as definitive. Once the baseline
is collected, use these same cases to evaluate a structured request interpreter
before enabling it in the voice assistant.

## Develop on Windows

### Experimental local intent classifier

The first completed frozen/SetFit comparison and its limitations are documented
in [the v2 training report](docs/intent-training-v2.md).

This experiment does not change the live assistant. `intent_data.json` contains
training, validation, test, and challenge examples for six intents: chat, weather,
clock, reading settings, changing settings, and unsupported actions. Low confidence
produces `uncertain`, a rejection decision rather than a trained class. The corpus
is manually authored, not real user traffic. Everyday, contextual, and unseen-action
results are reported separately; rare ambiguous/negated requests have a challenge
set. Compact previous-task context tests both follow-ups and unrelated topic changes.
Multiple-action execution and missing-slot dialogue are not implemented here.

On Windows, create a separate environment so training dependencies do not affect
the assistant or Moonshine:

```powershell
python -m venv .venv-intent
.\.venv-intent\Scripts\python.exe -m pip install -r requirements-intent-train.txt
.\.venv-intent\Scripts\python.exe intent_classifier.py train --method frozen --artifact models/intent-minilm-v2
.\.venv-intent\Scripts\python.exe intent_classifier.py train --method setfit --artifact models/intent-setfit-v2
.\.venv-intent\Scripts\python.exe intent_classifier.py evaluate --artifact models/intent-minilm-v2 --split validation --repeat 3
.\.venv-intent\Scripts\python.exe intent_classifier.py evaluate --artifact models/intent-setfit-v2 --split validation --repeat 3
```

Frozen training keeps MiniLM's embedding weights and trains a small logistic
regression head. SetFit fine-tunes the encoder for 150 steps (configurable with
`--steps`), then fits the same kind of head. Both use only the training split.
The encoder and plain JSON head weights are saved in separate versioned folders;
existing folders are never overwritten. To reuse the original downloaded encoder
offline, add `--model models/intent-minilm/encoder --local-files-only` when training.
Evaluation loads only local files and runs
one sentence at a time; no Ollama, weather calls, or settings changes are involved.
Use `--model google/embeddinggemma-300m --artifact models/intent-gemma --embedding-prefix "task: classification | query: "` on the train
command for a separate comparison (model access terms and runtime compatibility
must be satisfied). Use that same `--artifact` when evaluating it.

Start with raw predictions (`--threshold 0`). Validation reports include a threshold
sweep without rerunning the encoder. Experiment with rejection thresholds
on validation only, for example `--threshold 0.7`; rejected predictions are reported
as `uncertain`, never counted as correct chat. Scores are not calibrated certainty.
After choosing the configuration, evaluate `--split test` and `--split challenge`.
Music, shopping and smart-home action examples appear only in the test set.
Do not repeatedly tune
against test failures; collect a fresh held-out set if they become training examples.

`capabilities.py` gates experimental routes against enabled workflows; disabling
a known workflow produces `unsupported_action` without retraining. Unknown model
labels produce `uncertain`. It never executes tools. Adding a new intent requires
updating the registry, labeled examples (including formerly unsupported examples),
retraining, and regression evaluation. The live assistant uses explicit command
rules; the classifier artifacts predate timer and alarm support.

Copy the saved artifact to the Pi separately from Git (models are ignored).
For example, first create the destination with `mkdir -p ~/voice-assistant-baby/models`
on the Pi, then from Windows:

```powershell
scp -r .\models\intent-setfit-v2 PI_USER@PI_HOST:~/voice-assistant-baby/models/
```

Replace the SSH user/host with your Pi's values. Retain the previous artifact as a
rollback option. The Pi needs inference dependencies only, not SetFit's trainer:

```bash
python3 -m venv .venv-intent
./.venv-intent/bin/python -m pip install -r requirements-intent.txt
./.venv-intent/bin/python intent_classifier.py evaluate --artifact models/intent-setfit-v2 --split test --repeat 3 --threads 2
```

Results are written under `eval-results/intent-*/results.json`, including per-request
scores, failures, median/P95 warmed latency, and model load time. These timings
exclude speech recognition and the conversational answer. Repeat on the Pi while
the normal STT/LLM services are loaded to observe contention. Memory measurement
and live integration remain later steps. Results and artifacts include dependency
versions, dataset hashes, and training parameters. Model files contain no transcripts;
the head metadata has a dataset hash, not the text examples. No live transcript logging
is enabled by this experiment.

Edit code in the Windows copy of this repository, then commit and push it to GitHub. Pull on the Pi to test with its installed models. Model files, recordings, and local settings stay outside Git.

The text chat uses Python 3.10 or newer and only the standard library. Voice mode also needs your existing `moonshine-voice` installation on the Pi. Install Python on Windows if you want to run the tests yourself, then use:

```bash
python -m unittest discover -s tests
```

The tests use a small local fake Ollama server and do not require model files.
