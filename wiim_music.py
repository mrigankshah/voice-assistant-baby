"""Control the current playback session on the local WiiM Amp."""

from http.client import HTTPException, HTTPSConnection
from ipaddress import IPv4Address
import json
from pathlib import Path
import re
import ssl
from time import sleep

from schedule_commands import number


ADDRESS_PATH = Path(__file__).with_name("wiim_amp_address.txt")
WIIM = r"wiim(?: amp)?"
MEDIA_COMMAND = re.compile(rf"(pause|resume|unpause|play) (?:the |my )?(?:music|playback)(?: on (?:the |my )?{WIIM})?")
NEXT_COMMAND = re.compile(
    rf"(?:(?:skip to|play) )?(?:the )?next (?:track|song)(?: on (?:the |my )?{WIIM})?|skip (?:this|the) (?:track|song)"
)
VOLUME_TARGET = rf"(?:{WIIM} volume|(?:music )?volume(?: on (?:the |my )?{WIIM})?)"
VOLUME_COMMAND = re.compile(
    rf"(set|increase|decrease|turn up|turn down) (?:the |my )?"
    rf"{VOLUME_TARGET}(?: (to|by) (.+))?"
)
VOLUME_SHORTCUT = re.compile(rf"(turn up|turn down) (?:the |my )?(?:{WIIM}|music)(?: (to|by) (.+))?")
INPUT_COMMAND = re.compile(rf"(?:switch|change|set) (?:the )?(?:{WIIM} )?input(?: method| source)? to (.+)")
INPUTS = {
    "wifi": "wifi", "wi-fi": "wifi", "wi fi": "wifi",
    "bluetooth": "bluetooth", "blue tooth": "bluetooth",
    "line in": "line-in", "line-in": "line-in",
}
INPUT_LABELS = {"wifi": "Wi-Fi", "bluetooth": "Bluetooth", "line-in": "Line In"}
INPUT_MODES = {
    "1": "wifi", "2": "wifi", "5": "wifi", "10": "wifi", "31": "wifi", "32": "wifi",
    "40": "line-in", "41": "bluetooth",
}
DEFAULT_VOLUME_STEP = 10


class WiiMError(Exception):
    """Playback could not be controlled or verified."""


def route_music(text):
    text = " ".join(text.split())
    text = re.sub(r"^(?:(?:can|could|would) you )?(?:please[, ]+)?", "", text)
    text = re.sub(r",? please$", "", text)
    match = MEDIA_COMMAND.fullmatch(text)
    if match:
        return {"intent": "music", "operation": "pause" if match[1] == "pause" else "resume"}
    if NEXT_COMMAND.fullmatch(text):
        return {"intent": "music", "operation": "next"}
    match = INPUT_COMMAND.fullmatch(text)
    if match:
        source = INPUTS.get(match[1])
        if source is None:
            return {"intent": "clarify", "question": "Which WiiM input? Say Wi-Fi, Bluetooth, or Line In."}
        return {"intent": "music", "operation": "input", "source": source}

    match = VOLUME_COMMAND.fullmatch(text) or VOLUME_SHORTCUT.fullmatch(text)
    if match is None:
        return None
    action, modifier, value = match.groups()
    if action == "set" and modifier != "to":
        return {"intent": "clarify", "question": "What percentage should I set the WiiM volume to?"}
    amount = DEFAULT_VOLUME_STEP
    if value is not None:
        value = re.sub(r"\s*(?:%|percent(?:age)?(?: points?)?|points?)$", "", value).strip()
        amount = {"zero": 0, "one hundred": 100, "a hundred": 100}.get(value)
        if amount is None and 0 < len(value) <= 20 and value not in {"a", "an"}:
            amount = number(value)
        if amount is None or not 0 <= amount <= 100:
            return {"intent": "clarify", "question": "Please give a volume level or change from 0 to 100 percent."}
    mode = "absolute" if modifier == "to" else "relative"
    if mode == "relative" and action in ("turn down", "decrease"):
        amount = -amount
    return {"intent": "music", "operation": "volume", "mode": mode, "amount": amount}


class WiiMPlayer:
    def __init__(self, address):
        self.address = address
        # The Amp uses a self-signed certificate on its local control interface.
        self.tls = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        self.tls.check_hostname = False
        self.tls.verify_mode = ssl.CERT_NONE

    def request(self, command):
        connection = HTTPSConnection(self.address, timeout=2, context=self.tls)
        try:
            connection.request("GET", f"/httpapi.asp?command={command}")
            response = connection.getresponse()
            if response.status != 200:
                raise WiiMError(f"The WiiM returned HTTP {response.status}.")
            return response.read(16_384).decode().strip()
        except (OSError, HTTPException, UnicodeError) as exc:
            raise WiiMError("Couldn't reach the WiiM Amp on the local network.") from exc
        finally:
            connection.close()

    def data(self, command):
        try:
            data = json.loads(self.request(command))
        except ValueError as exc:
            raise WiiMError("The WiiM returned unreadable playback data.") from exc
        if not isinstance(data, dict):
            raise WiiMError("The WiiM returned unexpected playback data.")
        return data

    def status(self):
        data = self.data("getPlayerStatus")
        if data.get("status") not in ("play", "pause", "stop", "load", "loading"):
            raise WiiMError("The WiiM returned an unknown playback status.")
        return data["status"]

    def volume(self):
        value = str(self.data("getPlayerStatus").get("vol", ""))
        if not re.fullmatch(r"[0-9]{1,3}", value) or int(value) > 100:
            raise WiiMError("The WiiM returned an invalid volume level.")
        return int(value)

    def input_source(self):
        data = self.data("getPlayerStatusEx")
        # Firmware mode 5 is Cast on this Amp. Mode 0 gives no source information.
        return INPUT_MODES.get(str(data.get("mode")))

    def track(self):
        try:
            metadata = self.data("getMetaInfo").get("metaData")
        except WiiMError:
            return None
        if isinstance(metadata, dict):
            title, artist = metadata.get("title"), metadata.get("artist")
            if isinstance(title, str) and title.strip():
                return title.strip(), artist.strip() if isinstance(artist, str) else ""
        return None


def _send(player, command, check_cancelled, debug):
    check_cancelled()
    debug(f"[wiim] Sending {command}")
    response = player.request(command)
    debug(f"[wiim] API response: {response[:160]!r}")
    return response


def _change_volume(player, plan, check_cancelled, debug):
    current = player.volume()
    target = plan["amount"]
    if plan["mode"] == "relative":
        target = max(0, min(100, current + target))
    debug(f"[wiim] Volume before request: {current}%, target: {target}%")
    if target == current:
        return f"The WiiM volume is already at {current} percent."

    try:
        _send(player, f"setPlayerCmd:vol:{target}", check_cancelled, debug)
        for attempt in range(4):
            if attempt:
                sleep(0.3)
            check_cancelled()
            observed = player.volume()
            debug(f"[wiim] Reported volume: {observed}%")
            if observed == target:
                return f"Set the WiiM volume to {observed} percent."
    except WiiMError as exc:
        raise WiiMError(f"Couldn't confirm the WiiM volume change. {exc}") from exc
    return f"The WiiM reports {observed} percent. I requested {target} percent."


def _next_track(player, check_cancelled, debug):
    before = player.track()
    debug(f"[wiim] Track before skip: {before!r}")
    try:
        response = _send(player, "setPlayerCmd:next", check_cancelled, debug)
    except WiiMError as exc:
        raise WiiMError(f"Couldn't confirm the WiiM skip command. {exc}") from exc
    if response.casefold() != "ok":
        return "The WiiM didn't confirm that it accepted the next-track command."
    if before is not None:
        for _ in range(4):
            sleep(0.3)
            check_cancelled()
            after = player.track()
            debug(f"[wiim] Track after skip: {after!r}")
            if after is not None and (after[0] != before[0] or (after[1] and before[1] and after[1] != before[1])):
                return f"Skipped to {after[0]}."
    return "The WiiM accepted the next-track command. I couldn't verify that the song changed."


def _switch_input(player, source, check_cancelled, debug):
    label = INPUT_LABELS[source]
    current = player.input_source()
    debug(f"[wiim] Input before request: {current or 'unknown'}")
    if current == source:
        return f"The WiiM input is already set to {label}."

    try:
        response = _send(player, f"setPlayerCmd:switchmode:{source}", check_cancelled, debug)
        for attempt in range(5):
            if attempt:
                sleep(0.4)
            check_cancelled()
            observed = player.input_source()
            debug(f"[wiim] Reported input: {observed or 'unknown'}")
            if observed == source:
                return f"Switched the WiiM input to {label}."
    except WiiMError as exc:
        raise WiiMError(f"Couldn't confirm the switch to {label}. {exc}") from exc
    if response.casefold() == "ok":
        return f"The WiiM accepted the switch to {label}. I couldn't verify the active input."
    return f"The WiiM didn't confirm the switch to {label}."


def control_music(plan, check_cancelled, *, on_debug=None):
    def debug(message):
        if on_debug is not None:
            on_debug(message)

    try:
        address = IPv4Address(ADDRESS_PATH.read_text(encoding="utf-8").strip())
    except FileNotFoundError as exc:
        raise WiiMError("The WiiM Amp address is not configured.") from exc
    except (OSError, ValueError) as exc:
        raise WiiMError("Couldn't read a valid WiiM Amp address.") from exc
    if not address.is_private or address.is_loopback or address.is_multicast or address.is_unspecified:
        raise WiiMError("The WiiM Amp needs a local IPv4 address.")

    operation = plan["operation"]
    player = WiiMPlayer(str(address))
    check_cancelled()
    if operation == "volume":
        return _change_volume(player, plan, check_cancelled, debug)
    if operation == "next":
        return _next_track(player, check_cancelled, debug)
    if operation == "input":
        return _switch_input(player, plan["source"], check_cancelled, debug)
    desired, already, confirmed = {
        "pause": ("pause", "The music is already paused.", "Paused the music on the WiiM."),
        "resume": ("play", "The music is already playing.", "Resumed the music on the WiiM."),
    }[operation]
    state = player.status()
    debug(f"[wiim] Current playback state: {state}")
    if state == desired:
        return already
    if operation == "pause" and state == "stop":
        return "The WiiM isn't playing music."

    try:
        response = _send(player, f"setPlayerCmd:{operation}", check_cancelled, debug)
        for attempt in range(4):
            if attempt:
                sleep(0.3)
            check_cancelled()
            state = player.status()
            debug(f"[wiim] Playback state: {state}")
            # Some sources report stop after an accepted pause and can still resume.
            if state == desired or (operation == "pause" and state == "stop" and response.casefold() == "ok"):
                return confirmed
    except WiiMError as exc:
        raise WiiMError(f"Couldn't confirm the WiiM {operation} command. {exc}") from exc
    raise WiiMError(f"The WiiM didn't confirm the {operation} command. Its last playback state was {state}.")
