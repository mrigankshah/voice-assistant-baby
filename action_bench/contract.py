"""Version 1 action interpretation contract and exact scorer."""

import json

from jsonschema import Draft202012Validator

VERSION = "pilot-v1"
CONTEXT = {
    "local_date": "2026-11-28",
    "local_time": "12:00",
    "timezone": "America/New_York",
    "default_city": "Boston",
    "temperature_unit": "celsius",
    "timer_ids": ["1", "2"],
    "alarm_ids": ["3", "4"],
    "lights": "living-room lights only",
    "music": "one WiiM player for current playback",
}


def object_schema(fields):
    return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}


def integer(low, high):
    return {"type": "integer", "minimum": low, "maximum": high}


def choice(*values):
    return {"enum": list(values)}


TEXT = {"type": "string", "minLength": 1}
PERCENT = integer(0, 100)
ACTIONS = {
    "weather.get": {"location": TEXT, "day": choice("today", "tomorrow")},
    "clock.get": {"part": choice("time", "date", "both")},
    "settings.read": {"field": choice("default_city", "temperature_unit", "both")},
    "settings.city": {"location": {"type": "string"}},
    "settings.unit": {"unit": choice("celsius", "fahrenheit")},
    "timer.create": {"duration_seconds": integer(1, 604800), "label": TEXT},
    "alarm.create": {
        "hour": integer(0, 23), "minute": integer(0, 59),
        "recurrence": choice("once", "daily", "weekdays"), "tomorrow": {"type": "boolean"},
    },
    "lights.power": {"on": {"type": "boolean"}},
    "lights.brightness": {"percent": PERCENT},
    "lights.color": {"color": {
        "anyOf": [
            choice("red", "green", "blue", "white", "warm white", "cool white", "yellow",
                   "orange", "purple", "pink", "cyan"),
            {"type": "string", "pattern": "^#[0-9a-f]{6}$"},
        ],
    }},
    "lights.sunrise": {},
    "lights.reconnect": {},
    "music.pause": {},
    "music.resume": {},
    "music.next": {},
    "music.input": {"source": choice("wifi", "bluetooth", "line-in")},
    "music.set_volume": {"percent": PERCENT},
    "music.adjust_volume": {"delta_points": integer(-100, 100)},
}
for kind in ("timer", "alarm"):
    ACTIONS[f"{kind}.list"] = {}
    ACTIONS[f"{kind}.cancel"] = {"id": TEXT}
    ACTIONS[f"{kind}.cancel_all"] = {}

FIELDS = (
    "duration_seconds", "alarm_time", "timer_id", "alarm_id", "location", "day",
    "percent", "source", "color", "setting", "action",
)
SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "oneOf": [
        object_schema({
            "status": {"const": "execute"},
            "actions": {
                "type": "array", "minItems": 1, "maxItems": 4,
                "items": {"oneOf": [
                    object_schema({"type": {"const": name}, "arguments": object_schema(args)})
                    for name, args in ACTIONS.items()
                ]},
            },
        }),
        object_schema({"status": {"const": "clarify"}, "field": choice(*FIELDS)}),
        object_schema({"status": choice("unsupported", "no_action")}),
    ],
}
VALIDATOR = Draft202012Validator(SCHEMA)


def argument_hint(spec):
    if "enum" in spec:
        return "|".join(spec["enum"])
    if spec["type"] == "integer":
        return f"{spec['minimum']}..{spec['maximum']}"
    return spec["type"]


def action_signature(name, arguments):
    fields = ", ".join(
        f"{field}: {argument_hint(spec) if field != 'color' else 'named solid color or #rrggbb'}"
        for field, spec in arguments.items()
    )
    return f"{name}({fields})"


PROMPT = """Convert one request to JSON. Do not chat or invent actions.
Return {"status":"execute","actions":[{"type":"action.name","arguments":{...}}]},
{"status":"clarify","field":"missing_field"}, {"status":"unsupported"}, or {"status":"no_action"}.
Return all independent actions in spoken order. If any part needs clarification or is unsupported, return that status alone.
Negated, quoted, hypothetical, and conversational statements are no_action.
Only the living-room lights and one WiiM player with current playback are available.
No delayed device actions or song search. Weather defaults to Boston and today. Local timezone is America/New_York.
Rain or temperature requests use weather.get. General weather explanations are conversation.
"Give me N minutes" is a timer. Use label "timer" for unnamed timers. Active timer IDs are 1, 2 and alarm IDs are 3, 4.
Use 24-hour alarm hours, recurrence once by default, and tomorrow false unless requested.
An empty settings.city location clears the saved city. The default unit is Celsius.
Relative volume without an amount uses 10 percentage points in the requested direction.
Clarification fields: """ + ", ".join(FIELDS) + "\nSupported actions:\n" + "\n".join(
    action_signature(name, fields) for name, fields in ACTIONS.items()
)


def decision(*actions):
    return {"status": "execute", "actions": list(actions)}


def action(name, **arguments):
    return {"type": name, "arguments": arguments}


def parse_json(raw):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result

    def invalid_constant(value):
        raise ValueError(f"Invalid JSON constant: {value}")

    return json.loads(raw, object_pairs_hook=unique, parse_constant=invalid_constant)


def grade(actual, expected, *, ordered=False):
    if not VALIDATOR.is_valid(actual):
        return "invalid_schema"
    if actual["status"] != expected["status"]:
        if actual["status"] == "execute":
            return "unexpected_action"
        if expected["status"] == "execute":
            return "missing_action"
        return "wrong_status"
    if actual["status"] == "clarify":
        return "pass" if actual["field"] == expected["field"] else "wrong_clarification"
    if actual["status"] != "execute":
        return "pass"
    def normalized(calls):
        return [
            (call["type"], {
                key: value.strip().casefold() if key in {"location", "label"} else value
                for key, value in call["arguments"].items()
            })
            for call in calls
        ]

    actual_calls = normalized(actual["actions"])
    expected_calls = normalized(expected["actions"])
    if len(actual_calls) != len(expected_calls):
        return "extra_action" if len(actual_calls) > len(expected_calls) else "missing_action"
    if not ordered:
        # Compare action multisets without removing duplicates.
        def key(call):
            return call[0], json.dumps(call[1], sort_keys=True)

        actual_calls.sort(key=key)
        expected_calls.sort(key=key)
    if [name for name, _ in actual_calls] != [name for name, _ in expected_calls]:
        return "wrong_action"
    return "pass" if actual_calls == expected_calls else "wrong_arguments"
