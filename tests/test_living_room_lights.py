import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from assistant import answer_with_history
from command_router import route_command
from living_room_lights import _packet_and_reply, DISCOVERY_TIMEOUT, LightConnection, LightError, SERVICE_UUID, WRITE_UUID


class LightCommandTests(unittest.TestCase):
    def test_voice_phrases_produce_lantern_packets(self):
        cases = {
            "Turn on the living room lights": "7e0404f00001ff00ef",
            "Turn on the light": "7e0404f00001ff00ef",
            "Switch on the light": "7e0404f00001ff00ef",
            "Switch on the living room lights.": "7e0404f00001ff00ef",
            "Switch off the living room lights.": "7e0404000000ff00ef",
            "Switch off the lights.": "7e0404000000ff00ef",
            "Turn off the living room lights.": "7e0404000000ff00ef",
            "Could you switch the lights off, please?": "7e0404000000ff00ef",
            "Set light brightness to fifty percent": "7e04013201ffff00ef",
            "Set the lights to one hundred percent": "7e04016401ffff00ef",
            "Set the lights to red": "7e070503ff000010ef",
            "Set the color of the light to yellow": "7e070503ffff0010ef",
            "Set the light to warm white": "7e070503ffd6aa10ef",
            "Set to warm white": "7e070503ffd6aa10ef",
            "Set the lights to warm-white": "7e070503ffd6aa10ef",
            "Change the light color to #FF8800": "7e070503ff880010ef",
            "Play the Sunrise scene": "7e05310107ffff01ef",
        }
        for prompt, expected in cases.items():
            with self.subTest(prompt=prompt):
                plan = route_command(prompt)
                self.assertEqual(plan["intent"], "lights")
                self.assertEqual(_packet_and_reply(plan)[0], bytes.fromhex(expected))

    def test_requests_that_should_not_write_to_the_light(self):
        for prompt in ("When is sunrise?", "Don't turn on the lights", "Turn on the kitchen lights",
                       "Set the lights to 110 percent", "Turn on the lights and set a timer"):
            with self.subTest(prompt=prompt):
                self.assertNotEqual(route_command(prompt)["intent"], "lights")

    def test_bluetooth_failure_is_returned_through_shared_entry_point(self):
        with patch("structured_assistant.control_lights", side_effect=LightError("Light unreachable")), \
             patch("assistant.chat") as chat:
            chunks = []
            routes = []
            reply, _ = answer_with_history("local", "Turn off the lights", [], on_chunk=chunks.append, on_route=routes.append)
        self.assertEqual(reply, "Light unreachable")
        self.assertEqual(chunks, [reply])
        self.assertEqual(routes, ['[route] {"intent": "lights", "operation": "power", "on": false}'])
        chat.assert_not_called()

    def test_reconnect_routes_to_a_connection_check_without_a_packet(self):
        with patch("living_room_lights.ADDRESS_PATH") as address_path, \
             patch("living_room_lights._connection.send") as connect, patch("assistant.chat") as chat:
            address_path.read_text.return_value = "00:11:22:33:44:55"
            chunks = []
            reply, _ = answer_with_history("local", "Reconnect to the light", [], on_chunk=chunks.append)
            self.assertIn("I reached the living-room lights", reply)
            self.assertEqual(chunks, [reply])
            self.assertEqual(connect.await_args.args[:2], ("00:11:22:33:44:55", None))

            connect.side_effect = LightError("Couldn't connect after two attempts.")
            reply, _ = answer_with_history("local", "Reconnect to the lights", [])
            self.assertEqual(reply, "Couldn't connect after two attempts.")
        chat.assert_not_called()


class BluetoothWriteTests(unittest.IsolatedAsyncioTestCase):
    async def test_failed_discovery_reports_stage_without_attempting_a_connection(self):
        address = "00:11:22:33:44:55"
        for error, message, detail in (
            (None, "couldn't find", "saved address not found"),
            (OSError("adapter unavailable"), "scanning failed", "adapter unavailable"),
        ):
            with self.subTest(error=error):
                scanner = AsyncMock(return_value=None, side_effect=error)
                fake_bleak = SimpleNamespace(
                    BleakClient=Mock(), BleakScanner=SimpleNamespace(find_device_by_address=scanner),
                )
                modules = {"bleak": fake_bleak, "bleak.exc": SimpleNamespace(BleakError=RuntimeError)}
                trace = []
                with patch.dict("sys.modules", modules), self.assertRaisesRegex(LightError, message):
                    await LightConnection().send(address, None, Mock(), on_debug=trace.append)
                self.assertEqual(scanner.await_count, 2)
                scanner.assert_awaited_with(address, timeout=DISCOVERY_TIMEOUT)
                fake_bleak.BleakClient.assert_not_called()
                self.assertTrue(any("failed during discovery" in line and detail in line for line in trace))

    async def test_connection_timeout_reports_that_discovery_succeeded(self):
        device = object()
        client = Mock(connect=AsyncMock(side_effect=TimeoutError()), disconnect=AsyncMock())
        fake_bleak = SimpleNamespace(
            BleakClient=Mock(return_value=client),
            BleakScanner=SimpleNamespace(find_device_by_address=AsyncMock(return_value=device)),
        )
        modules = {"bleak": fake_bleak, "bleak.exc": SimpleNamespace(BleakError=RuntimeError)}
        connection = LightConnection()
        with patch.dict("sys.modules", modules), self.assertRaisesRegex(LightError, "I found.*connection timed out"):
            await connection.send("00:11:22:33:44:55", None, Mock())
        fake_bleak.BleakClient.assert_called_with(device)
        self.assertEqual(client.disconnect.await_count, 2)
        self.assertIsNone(connection.client)

    async def test_writes_only_to_oa21_characteristic_without_response_when_supported(self):
        client = Mock()
        writer = client.services.get_service.return_value.get_characteristic.return_value
        writer.properties = ["read", "write-without-response"]
        client.connect = AsyncMock()
        client.disconnect = AsyncMock()
        client.is_connected = True
        client.write_gatt_char = AsyncMock()
        failed_client = Mock(connect=AsyncMock(side_effect=TimeoutError()), disconnect=AsyncMock())
        device = object()
        scanner = AsyncMock(return_value=device)
        fake_bleak = SimpleNamespace(
            BleakClient=Mock(side_effect=[failed_client, client]),
            BleakScanner=SimpleNamespace(find_device_by_address=scanner),
        )
        modules = {"bleak": fake_bleak, "bleak.exc": SimpleNamespace(BleakError=RuntimeError)}
        connection = LightConnection()
        trace = []
        with patch.dict("sys.modules", modules):
            await connection.send("00:11:22:33:44:55", b"packet", Mock(), on_debug=trace.append)
            await connection.send("00:11:22:33:44:55", None, Mock(), on_debug=trace.append)
        client.services.get_service.assert_called_once_with(SERVICE_UUID)
        client.services.get_service.return_value.get_characteristic.assert_called_once_with(WRITE_UUID)
        client.write_gatt_char.assert_awaited_once_with(writer, b"packet", response=False)
        self.assertIn("[lights] Attempt 1/2 failed during connect: TimeoutError()", trace)
        self.assertIn("[lights] Write request to FFF3 (without response): 70 61 63 6B 65 74", trace)
        self.assertIn("[lights] Result: Bluetooth accepted the write for sending. This mode has no device acknowledgment.", trace)
        self.assertIn("[lights] Reusing the Bluetooth connection to FFF3.", trace)
        self.assertEqual(scanner.await_count, 2)
        fake_bleak.BleakClient.assert_called_with(device)
        client.connect.assert_awaited_once()
        client.disconnect.assert_not_awaited()

        client.is_connected = False
        fake_bleak.BleakClient = Mock(return_value=client)
        with patch.dict("sys.modules", modules):
            await connection.send("00:11:22:33:44:55", None, Mock())
        self.assertEqual(client.connect.await_count, 2)
        client.is_connected = True

        client.write_gatt_char.side_effect = OSError("disconnected")
        fake_bleak.BleakClient = Mock(return_value=client)
        with patch.dict("sys.modules", modules), self.assertRaisesRegex(LightError, "while sending"):
            await connection.send("00:11:22:33:44:55", b"packet", Mock())
        fake_bleak.BleakClient.assert_not_called()

        client.write_gatt_char.reset_mock(side_effect=True)
        fake_bleak.BleakClient = Mock(return_value=client)
        with patch.dict("sys.modules", modules):
            await connection.send("00:11:22:33:44:55", None, Mock())
        client.write_gatt_char.assert_not_awaited()
