"""Voice commands and Lantern 0.3 BLE packets for the MELK-OA21."""

import asyncio
import atexit
from pathlib import Path
import re
from threading import Lock, Thread

from schedule_commands import number


ADDRESS_PATH = Path(__file__).with_name("living_room_light_address.txt")
SERVICE_UUID = "0000fff0-0000-1000-8000-00805f9b34fb"
WRITE_UUID = "0000fff3-0000-1000-8000-00805f9b34fb"
DISCOVERY_TIMEOUT = 10
DISCOVERY_CLEANUP_GRACE = 1
CONNECTION_TIMEOUT = 22
DISCONNECT_TIMEOUT = 2
WRITE_TIMEOUT = 5
CONNECTION_ATTEMPTS = 2
COMMAND_TIMEOUT = (
    CONNECTION_ATTEMPTS * (DISCOVERY_TIMEOUT + DISCOVERY_CLEANUP_GRACE + CONNECTION_TIMEOUT + DISCONNECT_TIMEOUT)
    + DISCONNECT_TIMEOUT + WRITE_TIMEOUT + 3
)
LIGHTS = r"(?:the )?(?:living room )?lights?"
COLORS = {
    "red": "ff0000", "green": "00ff00", "blue": "0000ff", "white": "ffffff",
    "warm white": "ffd6aa", "cool white": "dcecff", "yellow": "ffff00",
    "orange": "ffa500", "purple": "800080", "pink": "ffc0cb", "cyan": "00ffff",
}
_write_lock = Lock()


class LightError(Exception):
    """The lights could not be configured or reached."""


def route_lights(prompt):
    text = " ".join(prompt.replace("living-room", "living room").split())
    text = re.sub(r"^(?:(?:can|could|would) you )?(?:please[, ]+)?", "", text)
    text = re.sub(r",? please$", "", text)
    text = re.sub(r"\b(warm|cool)-white\b", r"\1 white", text)
    if re.fullmatch(rf"(?:connect|reconnect) (?:to |with )?{LIGHTS}(?: again)?", text):
        return {"intent": "lights", "operation": "reconnect"}
    match = re.fullmatch(rf"(?:turn|switch) (on|off) {LIGHTS}|(?:turn|switch) {LIGHTS} (on|off)", text)
    if match:
        return {"intent": "lights", "operation": "power", "on": "on" in match.groups()}
    if re.fullmatch(rf"(?:play|start|activate) (?:the )?sunrise(?: scene)?(?: (?:on|for) {LIGHTS})?", text):
        return {"intent": "lights", "operation": "sunrise"}
    match = re.fullmatch(rf"(?:set|dim) {LIGHTS}(?:(?:'s)? brightness)? to (.+)", text)
    if match:
        value = match[1]
        percent = re.fullmatch(r"(.+?)\s*(?:percent|%)", value)
        if percent or "brightness to " in text or text.startswith("dim "):
            amount_text = (percent[1] if percent else value).strip()
            amount = {"zero": 0, "one hundred": 100, "a hundred": 100}.get(amount_text)
            if amount is None and len(amount_text) <= 20 and amount_text not in {"a", "an"}:
                amount = number(amount_text)
            if amount is not None and 0 <= amount <= 100:
                return {"intent": "lights", "operation": "brightness", "percent": amount}
            return {"intent": "clarify", "question": "Give me a light brightness from 0 to 100 percent."}
    match = re.fullmatch(rf"(?:set|change) (?:the )?colou?r of {LIGHTS} to (.+)", text)
    if match is None:
        match = re.fullmatch(rf"(?:set|change|make|turn) {LIGHTS}(?:(?:'s)? colou?r)? (?:to )?(.+)", text)
    if match:
        color = match[1]
        if color in COLORS or re.fullmatch(r"#[0-9a-f]{6}", color):
            return {"intent": "lights", "operation": "color", "color": color}
        if " and " not in color and not re.search(r"\b(?:on|off)\b", color):
            return {"intent": "clarify", "question": "Which solid color? Try red, blue, or warm white."}
    if text.startswith("set to ") and text[7:] in COLORS:
        return {"intent": "lights", "operation": "color", "color": text[7:]}
    return None


def _packet_and_reply(plan):
    operation = plan["operation"]
    if operation == "power":
        on = plan["on"]
        return bytes((126, 4, 4, 240 if on else 0, 0, int(on), 255, 0, 239)), f"turning the lights {'on' if on else 'off'}"
    if operation == "brightness":
        percent = plan["percent"]
        return bytes((126, 4, 1, percent, 1, 255, 255, 0, 239)), f"setting brightness to {percent} percent"
    if operation == "color":
        color = plan["color"]
        rgb = bytes.fromhex(COLORS.get(color, color.removeprefix("#")))
        return bytes((126, 7, 5, 3, *rgb, 16, 239)), f"setting the lights to {color}"
    # Sunrise is scene ID 1 in Lantern's catalog. The controller plays it locally.
    return bytes((126, 5, 49, 1, 7, 255, 255, 1, 239)), "starting the Sunrise scene"


class LightConnection:
    """Keep the Bleak client on the same event loop between commands."""

    def __init__(self):
        self.client = None
        self.writer = None
        self.address = None

    async def disconnect(self):
        client = self.client
        self.client = self.writer = self.address = None
        if client is not None:
            async with asyncio.timeout(DISCONNECT_TIMEOUT):
                await client.disconnect()

    async def send(self, address, packet: bytes | None, check_cancelled, *, on_debug=None):
        def trace(message):
            if on_debug is not None:
                on_debug(f"[lights] {message}")

        try:
            from bleak import BleakClient, BleakScanner
            from bleak.exc import BleakError
        except ImportError as exc:
            raise LightError("Install the Bluetooth light dependency first.") from exc

        bluetooth_errors = (BleakError, OSError, TimeoutError)
        connection_errors = bluetooth_errors + (LightError,)
        if self.client is not None and (self.address != address or not self.client.is_connected):
            try:
                await self.disconnect()
            except bluetooth_errors as exc:
                trace(f"Failed to close the old connection: {exc!r}")

        if self.client is not None:
            trace("Reusing the Bluetooth connection to FFF3.")
        else:
            for attempt in range(1, CONNECTION_ATTEMPTS + 1):
                check_cancelled()
                attempt_label = f"{attempt}/{CONNECTION_ATTEMPTS}"
                trace(f"Discovering {address} (attempt {attempt_label}, up to {DISCOVERY_TIMEOUT}s).")
                try:
                    async with asyncio.timeout(DISCOVERY_TIMEOUT + DISCOVERY_CLEANUP_GRACE):
                        device = await BleakScanner.find_device_by_address(address, timeout=DISCOVERY_TIMEOUT)
                except bluetooth_errors as exc:
                    trace(f"Attempt {attempt_label} failed during discovery: {exc!r}")
                    if attempt == CONNECTION_ATTEMPTS:
                        raise LightError("Bluetooth scanning failed while looking for the living-room lights.") from exc
                    continue
                if device is None:
                    trace(f"Attempt {attempt_label} failed during discovery: saved address not found.")
                    if attempt == CONNECTION_ATTEMPTS:
                        raise LightError("I couldn't find the living-room lights at their saved Bluetooth address.")
                    continue

                check_cancelled()
                trace(f"Discovered the light. Connecting (attempt {attempt_label}, up to {CONNECTION_TIMEOUT}s).")
                try:
                    self.client = BleakClient(device)
                    async with asyncio.timeout(CONNECTION_TIMEOUT):
                        await self.client.connect()
                        service = self.client.services.get_service(SERVICE_UUID)
                        writer = service.get_characteristic(WRITE_UUID) if service else None
                        if writer is None or not {"write", "write-without-response"}.intersection(writer.properties):
                            raise LightError("The device does not expose the expected OA21 light controls.")
                except connection_errors as exc:
                    trace(f"Attempt {attempt_label} failed during connect: {exc!r}")
                    try:
                        await self.disconnect()
                    except bluetooth_errors as disconnect_error:
                        trace(f"Failed to close the connection: {disconnect_error!r}")
                    if isinstance(exc, LightError):
                        raise
                    if attempt == CONNECTION_ATTEMPTS:
                        if isinstance(exc, TimeoutError):
                            raise LightError("I found the living-room lights, but the Bluetooth connection timed out.") from exc
                        raise LightError("I found the living-room lights, but couldn't connect over Bluetooth.") from exc
                    await asyncio.sleep(0.35)
                else:
                    self.writer = writer
                    self.address = address
                    trace("Connected and found writable characteristic FFF3.")
                    break

        check_cancelled()
        if packet is None:
            trace("Connection check succeeded. No packet requested.")
            return

        with_response = "write-without-response" not in self.writer.properties
        mode = "with response" if with_response else "without response"
        trace(f"Write request to FFF3 ({mode}): {packet.hex(' ').upper()}")
        try:
            async with asyncio.timeout(WRITE_TIMEOUT):
                await self.client.write_gatt_char(self.writer, packet, response=with_response)
        except bluetooth_errors as exc:
            trace(f"Write failed: {exc!r}")
            try:
                await self.disconnect()
            except bluetooth_errors as disconnect_error:
                trace(f"Failed to close the connection: {disconnect_error!r}")
            raise LightError("Bluetooth dropped while sending the light command. Check the light before trying again.") from exc
        if with_response:
            trace("Result: GATT write acknowledged by the controller.")
        else:
            trace("Result: Bluetooth accepted the write for sending. This mode has no device acknowledgment.")
        await asyncio.sleep(0.15)


_connection = LightConnection()
_loop = None
_thread = None


@atexit.register
def _close_light_connection():
    with _write_lock:
        if _loop is None:
            return
        try:
            asyncio.run_coroutine_threadsafe(_connection.disconnect(), _loop).result(timeout=3)
        except Exception:
            pass  # The process is exiting even if BlueZ is unavailable.
        finally:
            _loop.call_soon_threadsafe(_loop.stop)
            _thread.join()
            _loop.close()


def control_lights(plan, check_cancelled, *, on_debug=None):
    try:
        address = ADDRESS_PATH.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise LightError("The living-room light address is not configured.") from exc
    if not re.fullmatch(r"(?:[0-9a-f]{2}:){5}[0-9a-f]{2}", address, re.IGNORECASE):
        raise LightError("The living-room light address is invalid.")
    reconnect = plan["operation"] == "reconnect"
    packet, action = (None, None) if reconnect else _packet_and_reply(plan)
    global _loop, _thread
    with _write_lock:
        check_cancelled()
        if _loop is None:
            _loop = asyncio.new_event_loop()
            _thread = Thread(target=_loop.run_forever, name="light-bluetooth", daemon=True)
            _thread.start()
        future = asyncio.run_coroutine_threadsafe(
            _connection.send(address, packet, check_cancelled, on_debug=on_debug), _loop,
        )
        try:
            future.result(timeout=COMMAND_TIMEOUT)
        except TimeoutError as exc:
            future.cancel()
            raise LightError("The Bluetooth command timed out. Check the light before trying again.") from exc
    if reconnect:
        return "I reached the living-room lights over Bluetooth and found their controls."
    return f"Sent the command for {action}."
