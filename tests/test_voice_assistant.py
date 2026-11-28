"""Turn-taking behavior for short pauses in microphone speech."""

import unittest
from threading import Event
from time import monotonic
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from voice_assistant import ConversationWindow, UtteranceBuffer, main


class ConversationWindowTests(unittest.TestCase):
    def test_polite_sleep_commands_bypass_chat(self):
        for command in ("Please go to sleep.", "Hey Baby, go to sleep now!",
                        "Okay, go to sleep.", "Could you please go to sleep?"):
            with self.subTest(command=command):
                conversation = ConversationWindow(15)
                conversation.accept("Hey Baby", 0)
                self.assertIsNone(conversation.accept(command, 1))
                self.assertFalse(conversation.awake)
                self.assertIsNone(conversation.accept("What time is it?", 2))

    def test_sleep_discussion_is_not_a_command(self):
        conversation = ConversationWindow(15)
        conversation.accept("Hey Baby", 0)
        for text in ("Why do people go to sleep?", "Don't go to sleep", "Tell me a story before I go to sleep"):
            self.assertEqual(conversation.accept(text, 1), text)
            self.assertTrue(conversation.awake)

    def test_background_speech_cannot_wake_it(self):
        conversation = ConversationWindow(15)
        for text in ("What's for dinner?", "They said hey baby yesterday", "Hey babysitter"):
            conversation.speech_started(1)
            self.assertIsNone(conversation.accept(text, 2))
            self.assertFalse(conversation.awake)

    def test_wake_phrase_and_question_in_one_utterance(self):
        conversation = ConversationWindow(15)
        self.assertEqual(conversation.accept("Hey, BABY! Explain black holes.", 0), "Explain black holes.")
        self.assertTrue(conversation.awake)
        self.assertFalse(conversation.expire(300))  # Still waiting for the model.

    def test_wake_phrase_alone_opens_a_window(self):
        conversation = ConversationWindow(15)
        self.assertIsNone(conversation.accept("Hey Baby.", 0))
        self.assertFalse(conversation.expire(14.9))
        self.assertTrue(conversation.expire(15))
        self.assertIsNone(conversation.accept("Explain black holes", 16))

    def test_followup_started_in_time_can_finish_after_deadline(self):
        conversation = ConversationWindow(15)
        conversation.accept("Hey Baby, hello", 0)
        conversation.wait_for_followup(30)
        self.assertFalse(conversation.speech_started(44))
        self.assertFalse(conversation.expire(60))
        self.assertEqual(conversation.accept("Tell me more", 61), "Tell me more")
        self.assertFalse(conversation.expire(90))
        conversation.wait_for_followup(100)
        self.assertFalse(conversation.expire(114))
        self.assertTrue(conversation.expire(115))

    def test_late_speech_requires_wake_phrase_again(self):
        conversation = ConversationWindow(15)
        conversation.accept("Hey Baby", 0)
        self.assertTrue(conversation.speech_started(16))
        self.assertIsNone(conversation.accept("Tell me more", 18))
        self.assertEqual(conversation.accept("Hey Baby, tell me more", 20), "tell me more")

    def test_empty_followup_does_not_leave_it_awake_forever(self):
        conversation = ConversationWindow(15)
        conversation.accept("Hey Baby, tell me a story", 0)
        conversation.speech_started(100)
        self.assertTrue(conversation.awake)
        conversation.wait_for_followup(101)
        self.assertTrue(conversation.expire(116))

    def test_go_to_sleep_ends_active_conversation(self):
        conversation = ConversationWindow(15)
        conversation.accept("Hey Baby", 0)
        conversation.speech_started(1)
        self.assertIsNone(conversation.accept("Go to sleep!", 2))
        self.assertFalse(conversation.awake)
        self.assertIsNone(conversation.accept("Tell me more", 3))


class UtteranceBufferTests(unittest.TestCase):
    def test_resumed_speech_extends_the_wait_and_joins_segments(self):
        buffer = UtteranceBuffer(pause_seconds=1.5)
        buffer.started()
        buffer.finished("What is", at=1.0)
        self.assertFalse(buffer.ready(2.0))

        buffer.started()
        self.assertFalse(buffer.ready(3.0))
        buffer.finished("the weather?", at=3.0)
        self.assertFalse(buffer.ready(4.0))
        self.assertTrue(buffer.ready(4.5))
        self.assertEqual(buffer.take(), "What is the weather?")

    def test_wake_phrase_can_span_transcript_segments(self):
        buffer = UtteranceBuffer(pause_seconds=1.5)
        buffer.started()
        buffer.finished("Hey", at=1)
        buffer.started()
        buffer.finished("baby, what time is it?", at=2)
        self.assertTrue(buffer.ready(3.5))
        self.assertEqual(ConversationWindow(15).accept(buffer.take(), 3.5), "what time is it?")


class VoiceLoopTests(unittest.TestCase):
    def test_busy_speech_requires_wake_and_device_result_precedes_queued_request(self):
        mic = MagicMock()
        for method in ("language", "model_arch", "options", "on_line"):
            getattr(mic, method).return_value = mic
        mic.__enter__.return_value = mic
        moonshine = SimpleNamespace(
            MicTranscriber=lambda: mic, ModelArch=SimpleNamespace(SMALL_STREAMING=4),
            TranscriptEventListener=object,
        )
        device_may_finish = Event()
        chat_interrupted = Event()
        results = []
        calls = []

        def speak(text):
            mic.add_listener.call_args.args[0].on_line_started(None)
            mic.on_line.call_args.args[0](SimpleNamespace(text=text))

        class DemoUtteranceBuffer(UtteranceBuffer):
            def take(self):
                text = super().take()
                if text == "yeah, yeah":
                    speak("Hey Baby, tell me a story")
                elif text == "oh man":
                    speak("Hey Baby, what is gravity?")
                return text

        def answer(model, prompt, history, *, on_chunk, cancellation, route, **kwargs):
            calls.append((prompt, route["intent"], cancellation))
            if prompt == "Turn on the light":
                speak("yeah, yeah")
                device_may_finish.wait(2)
                on_chunk("Light command sent.")
            elif prompt == "tell me a story":
                speak("oh man")
                chat_interrupted.wait(2)
                cancellation.check()
                on_chunk("Story should have been interrupted.")
            else:
                on_chunk("Gravity attracts objects with mass.")
            return "", history

        def show(text="", **kwargs):
            results.append(text)
            if "Request queued" in text:
                device_may_finish.set()
            if "Chat interrupted" in text:
                chat_interrupted.set()

        deadline = monotonic() + 3

        def fire_due():
            if "Gravity attracts objects with mass." in results or monotonic() >= deadline:
                raise KeyboardInterrupt

        mic.start.side_effect = lambda: speak("Hey Baby. Turn on the light")
        with patch.dict("sys.modules", {"moonshine_voice": moonshine}), \
             patch("sys.argv", ["voice_assistant.py", "--pause-seconds", "0", "--model", "local"]), \
             patch("voice_assistant.list_models", return_value=["local"]), \
             patch("voice_assistant.choose_model") as picker, \
             patch("voice_assistant.Schedule") as schedule, \
             patch("voice_assistant.UtteranceBuffer", DemoUtteranceBuffer), \
             patch("voice_assistant.answer_with_history", side_effect=answer), \
             patch("voice_assistant.print", side_effect=show, create=True):
            schedule.return_value.fire_due.side_effect = fire_due
            self.assertEqual(main(), 0)
        picker.assert_not_called()

        self.assertEqual([(prompt, intent) for prompt, intent, _ in calls], [
            ("Turn on the light", "lights"), ("tell me a story", "chat"), ("what is gravity?", "chat"),
        ])
        calls[0][2].check()
        self.assertTrue(device_may_finish.is_set())
        self.assertTrue(chat_interrupted.is_set())
        self.assertNotIn("Story should have been interrupted.", results)
        self.assertLess(results.index("Light command sent."), results.index("\nYou: tell me a story"))


if __name__ == "__main__":
    unittest.main()
