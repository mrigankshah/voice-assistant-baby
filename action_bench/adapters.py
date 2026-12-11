"""Run the current assistant or a constrained Ollama prompt without tool effects."""

from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime, timedelta
from time import perf_counter_ns
from threading import Timer
from urllib.error import URLError
from unittest.mock import patch
from zoneinfo import ZoneInfo

import assistant as core
import structured_assistant as live
from command_router import route_command

from .contract import CONTEXT, PROMPT, SCHEMA, VALIDATOR, action, decision, parse_json


def elapsed(started):
    return (perf_counter_ns() - started) / 1_000_000


@dataclass
class Observation:
    output: dict | None = None
    decision_ms: float | None = None
    response_ms: float | None = None
    reply: str | None = None
    raw: dict | None = None
    error: str | None = None
    detail: str | None = None
    route: dict | None = None


def messages(prompt):
    return [{"role": "system", "content": PROMPT}, {"role": "user", "content": prompt}]


def candidate(client, model, prompt, *, constrained=True, options=None, think=False):
    payload = {
        "model": model, "messages": messages(prompt), "stream": False, "keep_alive": -1,
        "options": options or {"temperature": 0, "num_predict": 512, "num_ctx": 4096},
    }
    if think is not None:
        payload["think"] = think
    if constrained:
        payload["format"] = SCHEMA
    result = Observation()
    started = perf_counter_ns()
    try:
        body = client("api/chat", payload)
        result.response_ms = elapsed(started)
        result.raw = parse_json(body)
    except (OSError, ValueError) as exc:
        result.response_ms = result.response_ms or elapsed(started)
        reason = exc.reason if isinstance(exc, URLError) else exc
        result.error = "timeout" if isinstance(reason, TimeoutError) else "request_error"
        result.detail = str(exc)
        return result
    response = result.raw
    if not isinstance(response, dict) or response.get("error") or response.get("done") is not True:
        result.error = "incomplete_response"
        return result
    if response.get("done_reason") == "length":
        result.error = "truncated_response"
        return result
    try:
        result.output = parse_json(response["message"]["content"])
    except (ValueError, KeyError, TypeError) as exc:
        result.error, result.detail = "invalid_json", str(exc)
        return result
    if not VALIDATOR.is_valid(result.output):
        result.error = "invalid_schema"
        return result
    result.decision_ms = elapsed(started)
    return result


CLARIFICATIONS = {
    "How long should the timer run?": "duration_seconds",
    "What time should I set the alarm for? Please include AM or PM.": "alarm_time",
    "Which city should I check?": "location",
    "Which day would you like the weather for?": "day",
    "Which WiiM input? Say Wi-Fi, Bluetooth, or Line In.": "source",
    "What percentage should I set the WiiM volume to?": "percent",
    "Please give a volume level or change from 0 to 100 percent.": "percent",
    "Give me a light brightness from 0 to 100 percent.": "percent",
    "Which solid color? Try red, blue, or warm white.": "color",
    "Please say the complete setting change, such as 'set my default city to Boston'.": "setting",
    "Please choose a timer between one second and seven days.": "duration_seconds",
    "Which timer number should I cancel?": "timer_id",
    "Which alarm number should I cancel?": "alarm_id",
}


def baseline(base_url, model, prompt, *, timeout, think=False):
    """Use production parsing and chat, recording calls before external effects."""
    result = Observation()
    zone = ZoneInfo(CONTEXT["timezone"])
    now = datetime.fromisoformat(f"{CONTEXT['local_date']}T{CONTEXT['local_time']}").replace(tzinfo=zone)
    settings = {key: CONTEXT[key] for key in ("default_city", "temperature_unit")}

    def outcome(value):
        if result.output is not None:
            raise RuntimeError("Baseline recorded multiple decisions")
        result.output = value
        result.decision_ms = elapsed(started)

    def record(name, **kwargs):
        outcome(decision(action(name, **kwargs)))

    class ScheduleBoundary:
        def __init__(self):
            self.zone = zone
            self.clock = now.timestamp

        def list_jobs(self, kind):
            record(f"{kind}.list")
            return [
                {"id": identifier, "label": kind, "due_at": now.timestamp() + 3600, "recurrence": "once"}
                for identifier in CONTEXT[f"{kind}_ids"]
            ]

        def create_timer(self, seconds, label):
            record("timer.create", duration_seconds=seconds, label=label)
            return 5

        def create_alarm(self, hour, minute, *, recurrence, tomorrow):
            record("alarm.create", hour=hour, minute=minute, recurrence=recurrence, tomorrow=tomorrow)
            due = now.replace(hour=hour, minute=minute)
            return 5, due + timedelta(days=bool(tomorrow or due <= now))

        def cancel_all(self, kind):
            record(f"{kind}.cancel_all")
            return len(CONTEXT[f"{kind}_ids"])

        def cancel(self, kind, identifier):
            if identifier is None:
                return 2, None
            record(f"{kind}.cancel", id=identifier)
            if identifier in CONTEXT[f"{kind}_ids"]:
                return 1, {"id": identifier, "label": kind}
            return 0, None

    def lights(plan, *_args, **_kwargs):
        op = plan["operation"]
        parameters = {key: plan[key] for key in ("on", "percent", "color") if key in plan}
        record(f"lights.{op}", **parameters)
        return "Recorded lights request."

    def music(plan, *_args, **_kwargs):
        op = plan["operation"]
        if op == "volume":
            if plan["mode"] == "absolute":
                record("music.set_volume", percent=plan["amount"])
            else:
                record("music.adjust_volume", delta_points=plan["amount"])
        else:
            record(f"music.{op}", **({"source": plan["source"]} if op == "input" else {}))
        return "Recorded music request."

    def weather(city, day):
        record("weather.get", location=city, day=day)
        return {"location": city, "temperature_unit": "C", "forecast": {"condition": "Cloudy"}}

    def clock():
        record("clock.get", part=core._simple_clock_question(prompt) or result.route.get("clock_part") or "both")
        return {"iso_datetime": now.isoformat()}

    def write_settings(**change):
        if "default_city" in change:
            record("settings.city", location=change["default_city"])
        else:
            record("settings.unit", unit=change["temperature_unit"].casefold())
        return {**settings, **change}

    setting_reply = live._setting_reply

    def read_settings(values, text):
        reply = setting_reply(values, text)
        city = reply.startswith("Your default city")
        unit = "Your default temperature unit" in reply
        record("settings.read", field="both" if city and unit else "default_city" if city else "temperature_unit")
        return reply

    cancellation = core.ChatCancellation()
    with ExitStack() as stack:
        stack.enter_context(patch.multiple(
            live, Schedule=ScheduleBoundary, control_lights=lights, control_music=music,
            _setting_reply=read_settings,
        ))
        stack.enter_context(patch.multiple(
            core, load_settings=lambda: settings.copy(), get_weather=weather,
            get_current_datetime=clock, update_settings=write_settings,
        ))
        started = perf_counter_ns()
        timer = None
        try:
            result.route = route_command(prompt)
            route = result.route["intent"]
            if route == "chat":
                outcome({"status": "no_action"})
                timer = Timer(timeout, cancellation.cancel)
                timer.daemon = True
                timer.start()
            elif route == "unsupported_action":
                outcome({"status": "unsupported"})
            result.reply, _ = live.answer_structured(
                model, prompt, [], route=result.route, base_url=base_url, think=think,
                cancellation=cancellation,
            )
            if result.output is None:
                if result.reply in CLARIFICATIONS or route == "clarify":
                    outcome({"status": "clarify", "field": CLARIFICATIONS.get(result.reply, "action")})
                elif result.reply.startswith("I can set an alarm for its next occurrence"):
                    outcome({"status": "unsupported"})
                elif result.reply.startswith("That time has passed"):
                    outcome({"status": "clarify", "field": "alarm_time"})
                elif result.reply.startswith("I didn't change your settings"):
                    outcome({"status": "no_action"})
                else:
                    raise RuntimeError(f"Unmapped baseline behavior: {result.reply!r}")
        except core.ChatInterrupted:
            result.error = "timeout"
        except (core.OllamaError, OSError, ValueError, RuntimeError) as exc:
            result.error, result.detail = "baseline_error", str(exc)
        finally:
            result.response_ms = elapsed(started)
            if timer is not None:
                timer.cancel()
    return result
