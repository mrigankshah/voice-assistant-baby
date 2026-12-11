"""Run the text-to-action pilot against local Ollama."""

import argparse
from collections import Counter
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import random
import statistics
import subprocess
import sys
from urllib.request import ProxyHandler, Request, build_opener

from structured_assistant import CHAT_INSTRUCTIONS

from . import decision_model
from .adapters import baseline, candidate
from .contract import CONTEXT, PROMPT, SCHEMA, VALIDATOR, VERSION, grade, parse_json

ROOT = Path(__file__).resolve().parent
VARIANTS = ("baseline", "schema", "prompt", "d1")


def load_cases(path):
    cases = []
    ids = set()
    inputs = set()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        try:
            case = parse_json(line)
            for key in ("id", "family", "category", "input"):
                if not isinstance(case[key], str) or not case[key].strip():
                    raise ValueError(f"Expected nonempty {key}")
            if case["id"] in ids or case["input"] in inputs:
                raise ValueError("Duplicate ID or input")
            if not isinstance(case.get("ordered", False), bool):
                raise ValueError("ordered must be boolean")
            if not VALIDATOR.is_valid(case["expected"]):
                raise ValueError("Expected decision does not match the action schema")
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{path}:{number}: {exc}") from exc
        ids.add(case["id"])
        inputs.add(case["input"])
        cases.append(case)
    if not cases:
        raise ValueError("No cases")
    return cases


def local_client(port, timeout):
    url = f"http://127.0.0.1:{port}"
    opener = build_opener(ProxyHandler({}))

    def request(path, payload=None):
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = Request(f"{url}/{path}", data=body, headers={"Content-Type": "application/json"})
        with opener.open(req, timeout=timeout) as response:
            return response.read()

    return request


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def timing(values):
    values = sorted(value for value in values if value is not None)
    return {
        "n": len(values),
        "median_ms": statistics.median(values) if values else None,
        "p95_ms": values[math.ceil(len(values) * 0.95) - 1] if values else None,
    }


def summarize(rows):
    correct = [row for row in rows if row["score"] == "pass"]
    return {
        "attempts": len(rows),
        "unique_cases": len({row["id"] for row in rows}),
        "correct": len(correct),
        "accuracy": len(correct) / len(rows),
        "counts": dict(Counter(row["score"] for row in rows)),
        "usable_decisions": sum(row["decision_ms"] is not None for row in rows),
        "chat_fallbacks": sum((row["route"] or {}).get("intent") == "chat" for row in rows),
        "unexpected_actions": sum(
            row["expected"]["status"] != "execute"
            and isinstance(row["output"], dict) and row["output"].get("status") == "execute"
            for row in rows
        ),
        "decision": timing(row["decision_ms"] for row in rows),
        "response": timing(row["response_ms"] for row in rows if row["error"] != "timeout"),
        "correct_decision": timing(row["decision_ms"] for row in correct),
        "correct_response": timing(row["response_ms"] for row in correct),
        "correct_within_ms": {
            limit: sum(row["decision_ms"] <= limit for row in correct) for limit in (1000, 2000, 5000)
        },
    }


def report(output, rows, interrupted):
    groups = {name: [r for r in rows if r["variant"] == name] for name in VARIANTS}
    groups = {name: group for name, group in groups.items() if group}
    summaries = {}
    lines = ["# Action interpretation benchmark", "",
             "Pilot results use a development dataset. No actions were executed.", "",
             "| Variant | Category | Correct / attempts | Decision median / P95 (ms) | Response median / P95 (ms) | Timeouts |",
             "| --- | --- | --- | --- | --- | --- |"]

    def pair(stats):
        return "—" if not stats["n"] else f"{stats['median_ms']:.2f} / {stats['p95_ms']:.2f}"

    for name, group in groups.items():
        summary = summarize(group)
        summary["by_category"] = {
            category: summarize([row for row in group if row["category"] == category])
            for category in sorted({row["category"] for row in group})
        }
        summaries[name] = summary
        for category, stats in [("all", summary), *summary["by_category"].items()]:
            lines.append(f"| {name} | {category} | {stats['correct']} / {stats['attempts']} | "
                         f"{pair(stats['decision'])} | {pair(stats['response'])} | "
                         f"{stats['counts'].get('timeout', 0)} |")
    comparisons = {}
    index = {(r["variant"], r["id"], r["pass"]): r for r in rows}
    for name in groups.keys() - {"baseline"}:
        paired = []
        for row in groups[name]:
            previous = index.get(("baseline", row["id"], row["pass"]))
            if previous:
                before, after = previous["score"] == "pass", row["score"] == "pass"
                group = ("both_pass" if after else "regression") if before else ("improvement" if after else "both_fail")
                paired.append({"id": row["id"], "pass": row["pass"], "result": group})
        if paired:
            comparisons[name] = {"counts": dict(Counter(row["result"] for row in paired)), "cases": paired}
    lines += ["", "## Correct decisions within a deadline", "",
              "| Variant | Within 1 s | Within 2 s | Within 5 s | Unexpected action attempts |",
              "| --- | --- | --- | --- | --- |"]
    for name, stats in summaries.items():
        counts = [f"{count} / {stats['attempts']}" for count in stats["correct_within_ms"].values()]
        lines.append(f"| {name} | {' | '.join(counts)} | {stats['unexpected_actions']} |")

    lines += ["", "## Paired results versus baseline", ""]
    for name, values in sorted(comparisons.items()):
        counts = ", ".join(f"{key.replace('_', ' ')} {value}" for key, value in sorted(values["counts"].items()))
        lines.append(f"- {name}: {counts}")
    selection = {}
    if "d1" in groups:
        lines += ["", "## Tool selection", "",
                  "| Variant | Correct tools on action cases | All routing outcomes | Median selection (ms) |",
                  "| --- | --- | --- | --- |"]
        for name, group in groups.items():
            action_rows = [row for row in group if row["expected"]["status"] == "execute"]

            def correct(row):
                expected = decision_model.route_signature(row["expected"], clarification=True)
                actual = ((row["raw"] or {}).get("tools") if name == "d1"
                          else decision_model.route_signature(row["output"]))
                return decision_model.same_tools(actual, expected, row.get("ordered", False))

            correct_actions = sum(map(correct, action_rows))
            stats = {"action_cases": len(action_rows), "correct_actions": correct_actions}
            if name == "d1":
                stats.update(
                    correct_all=sum(map(correct, group)), all_cases=len(group),
                    latency=timing((row["raw"] or {}).get("selection_ms") for row in group),
                    extraction=timing(
                        row["decision_ms"] - row["raw"]["selection_ms"]
                        for row in group if row["decision_ms"] is not None
                    ),
                    correct_selection_wrong_decision=sum(correct(row) and row["score"] != "pass" for row in group),
                )
            selection[name] = stats
            all_results = f"{stats['correct_all']} / {len(group)}" if name == "d1" else "—"
            median = stats.get("latency", {}).get("median_ms")
            latency = f"{median:.2f}" if median is not None else "—"
            lines.append(f"| {name} | {correct_actions} / {len(action_rows)} | {all_results} | {latency} |")
        lines += ["", "Action cases compare exact operation names and count, ignoring arguments.",
                  "The d1 routing score also checks non-action outcomes and the intended operation for clarification cases."]
    lines += ["", "## Failed cases", ""]
    for row in rows:
        if row["score"] != "pass":
            lines.append(f"- {row['variant']} / {row['id']} / pass {row['pass']}: {row['score']}")
    if interrupted:
        lines.extend(["", "Run interrupted. Results are partial."])
    write_json(output / "summary.json", {"variants": summaries, "vs_baseline": comparisons, "selection": selection, "interrupted": interrupted})
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    columns = (
        "variant", "pass", "id", "category", "input", "score", "decision_ms", "response_ms", "error",
        "load_ms", "prompt_eval_ms", "generation_ms", "prompt_tokens", "output_tokens",
    )
    with (output / "results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            raw = row["raw"] if isinstance(row["raw"], dict) else {}
            values = {
                key: raw[source] / 1_000_000
                for key, source in (
                    ("load_ms", "load_duration"), ("prompt_eval_ms", "prompt_eval_duration"),
                    ("generation_ms", "eval_duration"),
                )
                if isinstance(raw.get(source), (int, float))
            }
            writer.writerow({
                **row, **values, "prompt_tokens": raw.get("prompt_eval_count"), "output_tokens": raw.get("eval_count"),
            })


def git_info():
    try:
        def git(*args):
            return subprocess.check_output(["git", *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()

        return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}
    except (OSError, subprocess.CalledProcessError):
        return None


def hardware():
    result = {"cpu_count": os.cpu_count(), "processor": platform.processor()}
    for key, path in (("board", "/proc/device-tree/model"), ("memory", "/proc/meminfo")):
        try:
            result[key] = Path(path).read_text(encoding="utf-8").splitlines()[0].strip("\0")
        except (OSError, IndexError):
            pass
    return result


def run(args, cases):
    client = local_client(args.port, args.timeout)
    base_url = f"http://127.0.0.1:{args.port}"
    ollama_version = parse_json(client("api/version"))
    models = parse_json(client("api/tags"))["models"]
    model = next((model for model in models if model["name"] == args.model), None)
    if model is None:
        raise ValueError("Use an exact installed model name from ollama list.")
    model_info = parse_json(client("api/show", {"model": args.model}))
    options = {"temperature": args.temperature, "num_predict": args.num_predict, "num_ctx": args.num_ctx}
    think = {"default": None, "off": False, "on": True}[args.think]
    variants = args.variant or ["baseline", "schema"]
    case_hash = hashlib.sha256(args.cases.read_bytes()).hexdigest()
    reference_rows = []
    if args.compare_run:
        reference = parse_json((args.compare_run / "manifest.json").read_bytes())
        if (reference["dataset_sha256"] != case_hash or reference["version"] != VERSION
                or reference["context"] != CONTEXT or reference["schema"] != SCHEMA):
            raise ValueError("The comparison run used a different dataset or decision contract.")
        ids = {case["id"] for case in cases}
        for line in (args.compare_run / "results.jsonl").read_bytes().splitlines():
            row = parse_json(line)
            if row["id"] in ids and row["pass"] <= args.repeat and row["variant"] not in variants:
                reference_rows.append(row)
        for variant in ("baseline", "schema"):
            pairs = {(row["id"], row["pass"]) for row in reference_rows if row["variant"] == variant}
            if variant not in variants and pairs != {(case_id, i) for case_id in ids for i in range(1, args.repeat + 1)}:
                raise ValueError(f"Comparison run has incomplete {variant} results.")
    git = git_info()
    output = args.output or ROOT.parent / "eval-results" / datetime.now(timezone.utc).strftime("action-%Y%m%d-%H%M%S-%f")
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "manifest.json", {
        "version": VERSION, "git": git, "platform": platform.platform(), "machine": platform.machine(),
        "python": platform.python_version(), "jsonschema": version("jsonschema"), "hardware": hardware(),
        "dataset_sha256": case_hash,
        "comparison_run": str(args.compare_run.resolve()) if args.compare_run else None,
        "d1_question": decision_model.QUESTION if "d1" in variants else None,
        "case_ids": [case["id"] for case in cases], "context": CONTEXT, "schema": SCHEMA,
        "baseline_chat_prompt": CHAT_INSTRUCTIONS,
        "candidate_prompt": PROMPT, "model": model, "ollama": ollama_version,
        "model_info": {key: model_info.get(key) for key in ("details", "parameters", "template", "capabilities")},
        "variants": variants, "candidate_options": options, "think": args.think, "repeat": args.repeat,
        "seed": args.seed, "request_timeout_seconds": args.timeout, "warmup": "one request per variant per pass",
        "baseline_chat_options": "installed defaults",
    })

    def observe(variant, prompt):
        if variant == "baseline":
            return baseline(base_url, args.model, prompt, timeout=args.timeout, think=think)
        if variant == "d1":
            return decision_model.observe(client, args.model, prompt)
        return candidate(client, args.model, prompt, constrained=variant == "schema", options=options, think=think)

    rows = reference_rows.copy()
    interrupted = False
    try:
        with (output / "results.jsonl").open("w", encoding="utf-8") as log:
            for row in reference_rows:
                log.write(json.dumps(row, ensure_ascii=False) + "\n")
            for index in range(args.repeat):
                ordered_cases = cases.copy()
                random.Random(args.seed + index).shuffle(ordered_cases)
                offset = index % len(variants)
                for variant in variants[offset:] + variants[:offset]:
                    warmup = observe(variant, "Hello there." if variant == "baseline" else "Pause the music.")
                    if warmup.error:
                        print(f"{variant} warm-up: {warmup.error}: {warmup.detail or ''}", file=sys.stderr)
                    with (output / "warmup.jsonl").open("a", encoding="utf-8") as warmups:
                        warmups.write(json.dumps({"variant": variant, "pass": index + 1, **asdict(warmup)}) + "\n")
                    for case in ordered_cases:
                        result = observe(variant, case["input"])
                        if result.response_ms >= args.timeout * 1000 and result.error != "timeout":
                            result.error = "timeout"
                        score = result.error or grade(result.output, case["expected"], ordered=case.get("ordered", False))
                        row = {**case, "variant": variant, "pass": index + 1, **asdict(result), "score": score}
                        rows.append(row)
                        log.write(json.dumps(row, ensure_ascii=False) + "\n")
                        log.flush()
                        print(f"{variant} {index + 1}/{args.repeat} {case['id']} {score} {result.response_ms:.1f} ms", flush=True)
    except KeyboardInterrupt:
        interrupted = True
    finally:
        report(output, rows, interrupted)
        print(f"Report: {output / 'report.md'}")
    return 130 if interrupted else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["validate-data", "run"])
    parser.add_argument("--cases", type=Path, default=ROOT / "pilot.jsonl")
    parser.add_argument("--model", help="Exact name from ollama list")
    parser.add_argument("--variant", action="append", choices=VARIANTS, help="Repeat to select variants. Defaults to baseline and schema.")
    parser.add_argument("--port", type=int, default=11434)
    parser.add_argument("--repeat", type=int, default=3)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--limit", type=int)
    selection.add_argument("--case", action="append", help="Run only this case ID. Repeat for more cases.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=float, default=90)
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--num-predict", type=int, default=512)
    parser.add_argument("--num-ctx", type=int, default=4096)
    parser.add_argument("--think", choices=["default", "off", "on"], default="off")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--compare-run", type=Path, help="Reuse results from a compatible saved run.")
    args = parser.parse_args(argv)
    if args.variant == ["d1"] and not args.model:
        args.model = decision_model.MODEL
    if args.command == "run" and not args.model:
        parser.error("run requires --model")
    if args.variant and "d1" in args.variant and args.variant != ["d1"]:
        parser.error("run d1 by itself and use --compare-run for the other variants")
    if min(args.repeat, args.num_predict, args.num_ctx) < 1 or not 1 <= args.port <= 65535:
        parser.error("invalid repeat, token limit, context size, or port")
    if (args.limit is not None and args.limit < 1) or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("limit and timeout must be positive")
    if not math.isfinite(args.temperature) or args.temperature < 0:
        parser.error("temperature must be finite and nonnegative")
    if args.variant and len(set(args.variant)) != len(args.variant):
        parser.error("each --variant may be listed once")
    try:
        VALIDATOR.check_schema(SCHEMA)
        cases = load_cases(args.cases)
        if args.command == "validate-data":
            print(f"{len(cases)} valid cases from {args.cases}")
            return 0
        if args.case:
            ids = set(args.case)
            unknown = ids - {case["id"] for case in cases}
            if unknown:
                raise ValueError(f"Unknown case IDs: {', '.join(sorted(unknown))}")
            cases = [case for case in cases if case["id"] in ids]
        return run(args, cases[:args.limit])
    except (OSError, ValueError, KeyError) as exc:
        print(f"Benchmark failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
