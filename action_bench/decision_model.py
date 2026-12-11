"""Benchmark local d1 tool selection and deterministic argument extraction."""

import re
from time import perf_counter_ns
from urllib.error import HTTPError, URLError

from assistant import _weather_location_from_prompt
from living_room_lights import COLORS
from schedule_commands import NUMBER, alarm_time, identifier, number, timer_seconds
from wiim_music import INPUTS

from .adapters import Observation, elapsed
from .contract import ACTIONS, CONTEXT, VALIDATOR, action, decision, parse_json

MODEL = "d1-omni:600m"
CRITERIA = {
    "weather.get": "Get local weather or a forecast, including rain or temperature",
    "clock.get": "Read the current clock time or calendar date",
    "settings.read": "Read saved default weather city or temperature units",
    "settings.city": "Change or clear the default weather city",
    "settings.unit": "Change default temperature units",
    "timer.create": "Start a countdown for a duration, even if duration is missing",
    "timer.list": "List or count existing countdowns",
    "timer.cancel": "Cancel one countdown",
    "timer.cancel_all": "Cancel all countdowns",
    "alarm.create": "Set a wake-up alarm for a time, even if the time is missing",
    "alarm.list": "List existing alarms or check when an alarm will go off",
    "alarm.cancel": "Cancel one alarm",
    "alarm.cancel_all": "Cancel all alarms",
    "lights.power": "Turn the living room lights on or off immediately",
    "lights.brightness": "Set living room light brightness as a percentage",
    "lights.color": "Change living room light color",
    "lights.sunrise": "Activate the living room sunrise lighting scene",
    "lights.reconnect": "Reconnect the living room light controller",
    "music.pause": "Pause the current playback",
    "music.resume": "Resume current playback without choosing a song",
    "music.next": "Skip to the next song",
    "music.input": "Switch audio input to Bluetooth, Wi-Fi, or line-in",
    "music.set_volume": "Set music volume to an absolute level, even if the level is missing",
    "music.adjust_volume": "Turn music volume up or down relative to its current level",
    "unsupported": "Request an unavailable operation or device, delayed device control, or a specific song",
    "no_action": "Conversation, thanks, an explanation, quoted, hypothetical, or negated command",
}
QUESTION = {
    "type": "choice",
    "instructions": "Which operation is the speaker asking the assistant to perform? Choose the operation even when a required argument is missing.",
    "criteria": CRITERIA,
}

# Preserve phrases like 'two minutes and thirty seconds' and names in arguments.
CLAUSE_BREAK = re.compile(
    r"(?:,\s*then\s+|\s+and\s+(?:then\s+)?)(?=(?:start|set|pause|resume|turn|dim|"
    r"raise|lower|cancel|check|order|play|switch|change|skip|make|stop|tell)\b)", re.I
)
CLARIFY_TO_TOOL = {
    "duration_seconds": "timer.create", "alarm_time": "alarm.create",
    "timer_id": "timer.cancel", "percent": "music.set_volume",
}


def clarify(field):
    return {"status": "clarify", "field": field}


def non_action(labels):
    if "unsupported" in labels:
        return "unsupported"
    if all(label == "no_action" for label in labels):
        return "no_action"
    return None


def extract(tool, phrase):
    """Parse arguments only after a tool is selected."""
    text = phrase.casefold().strip(" .?!")
    if tool == "timer.create":
        fraction = re.search(rf"\b(?:({NUMBER}) and a half|half an?)\s+(hours?|minutes?|seconds?)\b", text)
        if fraction:
            whole = number(fraction[1]) if fraction[1] else 0
            unit = {"hour": 3600, "minute": 60, "second": 1}[fraction[2].rstrip("s")]
            seconds = int((whole + 0.5) * unit)
        else:
            seconds = timer_seconds(re.sub(r"-(?=hours?\b|minutes?\b|seconds?\b)", " ", text))
        name = re.search(r"\b(?:called|named|name it)\s+([\w-]+)", text)
        return action(tool, duration_seconds=seconds, label=name[1] if name else "timer") if seconds else clarify("duration_seconds")
    if tool in {"timer.cancel", "alarm.cancel"}:
        kind = tool.split(".")[0]
        text = re.sub(r"\bcountdown\b", "timer", text)
        match = re.search(rf"\b{kind}\s*(?:number\s*|#\s*)?({NUMBER})$", text)
        target = str(number(match[1])) if match else identifier(text, kind)
        return action(tool, id=target) if target else clarify(f"{kind}_id")
    if tool == "alarm.create":
        when = alarm_time(text)
        period = re.search(r"\b(morning|afternoon|evening)\b", text)
        if when is None and period:
            match = re.search(rf"\bat\s+(quarter (?:to|past) |half past )?({NUMBER})\b", text)
            if match and 1 <= number(match[2]) <= 12:
                hour = number(match[2]) % 12 + (0 if period[1] == "morning" else 12)
                offset = {"quarter to ": -15, "quarter past ": 15, "half past ": 30}.get(match[1], 0)
                when = divmod((hour * 60 + offset) % 1440, 60)
        if when is None:
            return clarify("alarm_time")
        recurrence = "weekdays" if re.search(r"\b(?:weekdays?|workdays?)\b", text) else (
            "daily" if re.search(r"\b(?:daily|every day)\b", text) else "once"
        )
        return action(tool, hour=when[0], minute=when[1], recurrence=recurrence, tomorrow="tomorrow" in text)
    if tool == "weather.get":
        location = _weather_location_from_prompt(phrase, "") or CONTEXT["default_city"]
        return action(tool, location=location, day="tomorrow" if "tomorrow" in text else "today")
    if tool == "clock.get":
        date = bool(re.search(r"\b(?:date|day|month)\b", text))
        time = bool(re.search(r"\btime\b", text))
        return action(tool, part="date" if date and not time else "time" if time and not date else "both")
    if tool == "settings.read":
        city = bool(re.search(r"\b(?:city|location)\b", text))
        unit = bool(re.search(r"\b(?:units?|temperature|fahrenheit|celsius)\b", text))
        field = "default_city" if city and not unit else "temperature_unit" if unit and not city else "both"
        return action(tool, field=field)
    if tool == "settings.city":
        if re.search(r"\b(?:clear|remove|reset)\b", text):
            return action(tool, location="")
        match = re.search(r"\b(?:to|use)\s+(.+?)(?=\s+(?:whenever|by default|as|for)\b|$)", text)
        return action(tool, location=match[1]) if match else clarify("location")
    if tool == "settings.unit":
        match = re.search(r"\b(fahrenheit|celsius)\b", text)
        return action(tool, unit=match[1]) if match else clarify("setting")
    if tool == "lights.power":
        if re.search(r"\b(?:off|kill)\b", text):
            return action(tool, on=False)
        return action(tool, on=True) if re.search(r"\bon\b", text) else clarify("action")
    if tool == "lights.color":
        for color in sorted(COLORS, key=len, reverse=True):
            if re.search(rf"\b{re.escape(color)}\b", text):
                return action(tool, color=color)
        match = re.search(r"#[0-9a-f]{6}\b", text)
        return action(tool, color=match[0]) if match else clarify("color")
    if tool == "music.input":
        for alias, source in INPUTS.items():
            if re.search(rf"\b{re.escape(alias)}\b", text):
                return action(tool, source=source)
        return clarify("source")
    if tool in {"lights.brightness", "music.set_volume", "music.adjust_volume"}:
        match = re.search(rf"(?:\b(?:to|by)\s+|\b)((?:one hundred|zero|{NUMBER}))(?=\s*(?:[%]|(?:percent|points?)\b|$))", text)
        amount = {"zero": 0, "one hundred": 100}.get(match[1], number(match[1])) if match else None
        if tool == "music.adjust_volume":
            if amount is None:
                amount = 10
            if re.search(r"\b(?:down|lower|quieter|decrease|reduce|softer)\b", text):
                return action(tool, delta_points=-amount)
            if re.search(r"\b(?:up|raise|louder|increase)\b", text):
                return action(tool, delta_points=amount)
            return clarify("percent")
        return action(tool, percent=amount) if amount is not None else clarify("percent")
    if tool in ACTIONS and not ACTIONS[tool]:
        return action(tool)
    raise ValueError(f"Unknown operation {tool!r}")


def route_signature(output, *, clarification=False):
    if not isinstance(output, dict):
        return None
    status = output.get("status")
    if status == "execute":
        return [call["type"] for call in output["actions"]]
    if status == "clarify":
        return [CLARIFY_TO_TOOL[output["field"]]] if clarification and output["field"] in CLARIFY_TO_TOOL else ["clarify"]
    return [status]


def same_tools(actual, expected, ordered=False):
    return actual is not None and (actual == expected if ordered else sorted(actual) == sorted(expected))


def observe(client, model, prompt):
    started = perf_counter_ns()
    result = Observation(raw={"calls": []})
    clauses = CLAUSE_BREAK.split(prompt)
    tools = []
    try:
        for clause in clauses:
            response = parse_json(client("v1/systemone", {
                "model": model, "state": clause, "questions": {"operation": QUESTION},
                "keep_alive": "5m",
            }))
            result.raw["calls"].append(response)
            tool = response["answers"]["operation"]["choice"]
            if tool not in CRITERIA:
                raise ValueError(f"Unexpected model choice {tool!r}")
            tools.append(tool)
        result.raw["selection_ms"] = elapsed(started)
        status = non_action(tools)
        selected = [status] if status else [tool for tool in tools if tool != "no_action"]
        result.raw["tools"] = selected
        if status:
            result.output = {"status": status}
        else:
            calls = [extract(tool, clause) for tool, clause in zip(tools, clauses) if tool != "no_action"]
            result.output = next((call for call in calls if call.get("status") == "clarify"), None) or decision(*calls)
        if VALIDATOR.is_valid(result.output):
            result.decision_ms = elapsed(started)
        else:
            result.error = "invalid_schema"
    except HTTPError as exc:
        with exc:
            result.detail = f"HTTP {exc.code}: {exc.read(4096).decode(errors='replace')}"
        result.error = "request_error"
    except (OSError, ValueError, KeyError, TypeError) as exc:
        reason = exc.reason if isinstance(exc, URLError) else exc
        result.error = "timeout" if isinstance(reason, TimeoutError) else "request_error"
        result.detail = str(exc)
    result.response_ms = elapsed(started)
    return result
