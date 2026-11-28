import unittest
from unittest.mock import patch

from assistant import answer_with_history
from command_router import route_command
from wiim_music import WiiMPlayer


class WiiMMusicTests(unittest.TestCase):
    def test_music_commands_route_to_pause_or_resume(self):
        for phrase, operation in (
            ("Pause the music", "pause"),
            ("Could you pause the music on the WiiM, please?", "pause"),
            ("Resume the music", "resume"),
            ("Play music", "resume"),
        ):
            with self.subTest(phrase=phrase):
                self.assertEqual(route_command(phrase), {"intent": "music", "operation": operation})

        for phrase in ("Don't pause the music", "How do I pause the music?", "Play music by Queen"):
            with self.subTest(phrase=phrase):
                self.assertNotEqual(route_command(phrase)["intent"], "music")

    def test_pause_and_resume_confirm_the_state_through_the_shared_entry_point(self):
        with patch("wiim_music.ADDRESS_PATH") as address, patch("wiim_music.WiiMPlayer") as player, \
             patch("assistant.chat") as chat:
            address.read_text.return_value = "192.168.50.10"
            player.return_value.request.return_value = "OK"
            player.return_value.status.side_effect = ["play", "stop", "stop", "play"]

            reply, history = answer_with_history("local", "Pause the music", [])
            self.assertEqual(reply, "Paused the music on the WiiM.")
            reply, _ = answer_with_history("local", "Play music", history)
            self.assertEqual(reply, "Resumed the music on the WiiM.")
            self.assertEqual([call.args[0] for call in player.return_value.request.call_args_list], [
                "setPlayerCmd:pause", "setPlayerCmd:resume",
            ])
            chat.assert_not_called()

    def test_api_ok_without_a_state_change_is_not_reported_as_success(self):
        with patch("wiim_music.ADDRESS_PATH") as address, patch("wiim_music.WiiMPlayer") as player, \
             patch("wiim_music.sleep"):
            address.read_text.return_value = "192.168.50.10"
            player.return_value.request.return_value = "OK"
            player.return_value.status.return_value = "play"
            reply, _ = answer_with_history("local", "Pause the music", [])
            self.assertIn("didn't confirm", reply)
            player.return_value.request.assert_called_once_with("setPlayerCmd:pause")

    def test_next_track_phrases_and_single_skip(self):
        for phrase in ("Skip to the next track", "Play the next song", "Next song"):
            with self.subTest(phrase=phrase):
                self.assertEqual(route_command(phrase), {"intent": "music", "operation": "next"})
        for after, expected in ((None, "couldn't verify"), (("Next title", "Artist"), "Skipped to Next title.")):
            with self.subTest(after=after), patch("wiim_music.ADDRESS_PATH") as address, \
                 patch("wiim_music.WiiMPlayer") as player, patch("wiim_music.sleep"):
                address.read_text.return_value = "192.168.50.10"
                player.return_value.request.return_value = "OK"
                player.return_value.track.side_effect = [("Previous title", "Artist")] + [after] * 4
                reply, _ = answer_with_history("local", "Next song", [])
                self.assertIn(expected, reply)
                player.return_value.request.assert_called_once_with("setPlayerCmd:next")

    def test_volume_phrases_preserve_absolute_and_relative_meanings(self):
        cases = (
            ("Increase the volume", "relative", 10), ("Turn up the volume", "relative", 10),
            ("Turn up the WiiM", "relative", 10), ("Turn down the music", "relative", -10),
            ("Decrease the volume", "relative", -10), ("Turn down the volume", "relative", -10),
            ("Increase the volume to 50%", "absolute", 50), ("Decrease the volume to 50%", "absolute", 50),
            ("Decrease the volume by 20%", "relative", -20),
            ("Set the WiiM volume to thirty-two percent", "absolute", 32),
        )
        for phrase, mode, amount in cases:
            with self.subTest(phrase=phrase):
                self.assertEqual(route_command(phrase), {
                    "intent": "music", "operation": "volume", "mode": mode, "amount": amount,
                })
        self.assertEqual(route_command("Set the volume to 101% ")["intent"], "clarify")

    def test_volume_changes_are_bounded_and_confirmed(self):
        for phrase, current, target in (
            ("Decrease the volume by 20%", 60, 40), ("Increase the volume to 50%", 60, 50),
            ("Turn up the volume", 95, 100), ("Turn down the volume", 6, 0),
        ):
            with self.subTest(phrase=phrase), patch("wiim_music.ADDRESS_PATH") as address, \
                 patch("wiim_music.WiiMPlayer") as player:
                address.read_text.return_value = "192.168.50.10"
                player.return_value.request.return_value = "OK"
                player.return_value.volume.side_effect = [current, target]
                reply, _ = answer_with_history("local", phrase, [])
                self.assertEqual(reply, f"Set the WiiM volume to {target} percent.")
                player.return_value.request.assert_called_once_with(f"setPlayerCmd:vol:{target}")

    def test_switch_input_phrases_set_the_requested_input(self):
        for name, source, label, mode in (
            ("wifi", "wifi", "Wi-Fi", "10"), ("line in", "line-in", "Line In", "40"),
            ("Bluetooth", "bluetooth", "Bluetooth", "41"),
        ):
            phrase = f"Switch input method to {name}"
            previous = "40" if mode == "10" else "5"
            with self.subTest(phrase=phrase), patch("wiim_music.ADDRESS_PATH") as address, \
                 patch.object(WiiMPlayer, "request", side_effect=[f'{{"mode":"{previous}"}}', "OK", f'{{"mode":"{mode}"}}']) as request:
                address.read_text.return_value = "192.168.50.10"
                self.assertEqual(route_command(phrase), {"intent": "music", "operation": "input", "source": source})
                reply, _ = answer_with_history("local", phrase, [])
                self.assertEqual(reply, f"Switched the WiiM input to {label}.")
                self.assertEqual([call.args[0] for call in request.call_args_list], [
                    "getPlayerStatusEx", f"setPlayerCmd:switchmode:{source}", "getPlayerStatusEx",
                ])
        self.assertEqual(route_command("Switch input method to optical")["intent"], "clarify")

    def test_input_command_ack_does_not_claim_an_unverified_switch(self):
        with patch("wiim_music.ADDRESS_PATH") as address, patch("wiim_music.WiiMPlayer") as player, \
             patch("wiim_music.sleep"):
            address.read_text.return_value = "192.168.50.10"
            player.return_value.request.return_value = "OK"
            player.return_value.input_source.return_value = None
            reply, _ = answer_with_history("local", "Switch input method to Wi-Fi", [])
            self.assertIn("couldn't verify", reply)
            player.return_value.request.assert_called_once_with("setPlayerCmd:switchmode:wifi")
