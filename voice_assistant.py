"""Send completed Moonshine microphone transcripts to a local Ollama model."""

from __future__ import annotations

import argparse
import re
import sys
from collections import deque
from math import isfinite
from queue import Empty, Queue
from threading import Thread
from time import monotonic

from assistant import (
    ChatCancellation,
    ChatInterrupted,
    OllamaError,
    answer_with_history,
    choose_model,
    list_models,
)
from local_schedule import Schedule
from command_router import route_command


class ConversationWindow:
    """Require a wake phrase until a conversation is active."""

    wake_prefix = re.compile(r"^\W*hey\W+baby\b[\W_]*", re.IGNORECASE)

    def __init__(self, timeout_seconds: float) -> None:
        self.timeout_seconds = timeout_seconds
        self.awake = False
        self.deadline: float | None = None

    def sleep(self) -> None:
        self.awake = False
        self.deadline = None

    def expire(self, now: float) -> bool:
        if self.awake and self.deadline is not None and now >= self.deadline:
            self.sleep()
            return True
        return False

    def speech_started(self, at: float) -> bool:
        expired = self.expire(at)
        if self.awake:
            # Hold the conversation open through speech and the short pause buffer.
            self.deadline = None
        return expired

    def wait_for_followup(self, now: float) -> None:
        if self.awake:
            self.deadline = now + self.timeout_seconds

    def accept(self, text: str, now: float) -> str | None:
        wake = self.wake_prefix.match(text)
        if wake is not None:
            self.awake = True
            text = text[wake.end():].strip()
        elif not self.awake:
            return None

        normalized = " ".join(re.findall(r"\w+", text.casefold()))
        if re.fullmatch(
            r"(?:(?:okay|ok|alright) )?(?:(?:can you|could you|would you) )?"
            r"(?:please )?go to sleep(?: now)?(?: please)?(?: baby)?", normalized
        ):
            self.sleep()
            return None
        if not text:
            self.wait_for_followup(now)
            return None
        # Ollama may take longer than the follow-up window to answer.
        self.deadline = None
        return text


class UtteranceBuffer:
    """Join Moonshine lines until a complete quiet period has passed."""

    def __init__(self, pause_seconds: float) -> None:
        self.pause_seconds = pause_seconds
        self.parts: list[str] = []
        self.speaking = False
        self.deadline: float | None = None

    def started(self) -> None:
        self.speaking = True

    def finished(self, text: str, at: float) -> None:
        self.speaking = False
        if text:
            self.parts.append(text)
        if self.parts:
            self.deadline = at + self.pause_seconds

    def ready(self, now: float) -> bool:
        return bool(self.parts) and not self.speaking and self.deadline is not None and now >= self.deadline

    def take(self) -> str:
        prompt = " ".join(self.parts)
        self.parts.clear()
        self.deadline = None
        return prompt


def main() -> int:
    parser = argparse.ArgumentParser(description="Talk to a local Ollama model through Moonshine.")
    parser.add_argument("--model", help="Use this installed Ollama model and skip the model picker.")
    parser.add_argument(
        "--conversation-timeout",
        type=float,
        default=15.0,
        help="Seconds to wait for a follow-up after replying before requiring Hey Baby again (default: 15).",
    )
    parser.add_argument(
        "--pause-seconds",
        type=float,
        default=1.5,
        help="Extra quiet time after a finished speech segment before replying (default: 1.5).",
    )
    parser.add_argument(
        "--debug-tools", action="store_true",
        help="Print tool requests and results while chatting.",
    )
    parser.add_argument(
        "--think", action="store_true",
        help="Enable thinking for models that support it (off by default).",
    )
    args = parser.parse_args()
    if not isfinite(args.pause_seconds) or args.pause_seconds < 0:
        parser.error("--pause-seconds must be a finite number that is zero or greater")
    if not isfinite(args.conversation_timeout) or args.conversation_timeout <= 0:
        parser.error("--conversation-timeout must be a finite number greater than zero")

    try:
        models = list_models()
        if args.model is None:
            model = choose_model(models)
        elif args.model in models:
            model = args.model
        else:
            raise OllamaError(f"Model {args.model!r} is not installed. Check `ollama list`.")
    except (OllamaError, EOFError, KeyboardInterrupt) as exc:
        if isinstance(exc, OllamaError):
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        return 0

    try:
        from moonshine_voice import MicTranscriber, ModelArch, TranscriptEventListener
    except ImportError:
        print(
            "Moonshine is not available to this Python interpreter. Activate the same "
            "Python environment you use for `moonshine-voice mic`, then try again.",
            file=sys.stderr,
        )
        return 1

    speech_events: Queue[tuple[str, str, float]] = Queue()

    class SpeechActivity(TranscriptEventListener):
        def on_line_started(self, event) -> None:
            speech_events.put(("started", "", monotonic()))

    def on_line(line) -> None:
        text = line.text.strip()
        speech_events.put(("finished", text, monotonic()))

    mic = (
        MicTranscriber()
        .language("en")
        .model_arch(ModelArch.SMALL_STREAMING)
        .options({"return_audio_data": "false"})
        .on_line(on_line)
    )
    mic.add_listener(SpeechActivity())
    history: list[dict[str, str]] = []
    utterance = UtteranceBuffer(args.pause_seconds)
    conversation = ConversationWindow(args.conversation_timeout)
    schedule = Schedule()
    next_schedule_poll = 0.0
    reply_events: Queue[tuple[str, int, object]] = Queue()
    turn_number = 0
    active_turn: int | None = None
    active_cancellation: ChatCancellation | None = None
    active_chat = False
    pending_utterances: deque[str] = deque()
    requires_wake = False
    reply_started = False

    def run_reply(
        turn: int,
        prompt: str,
        prior_history: list[dict[str, str]],
        cancellation: ChatCancellation,
        route: dict,
    ) -> None:
        def on_chunk(chunk: str) -> None:
            cancellation.check()
            reply_events.put(("chunk", turn, chunk))

        def on_tool_debug(event: str) -> None:
            cancellation.check()
            reply_events.put(("tool_debug", turn, event))

        try:
            _, updated_history = answer_with_history(
                model, prompt, prior_history, on_chunk=on_chunk,
                on_tool_debug=on_tool_debug if args.debug_tools else None,
                on_route=on_tool_debug,
                cancellation=cancellation,
                think=args.think,
                route=route,
            )
        except ChatInterrupted:
            return
        except OllamaError as exc:
            reply_events.put(("error", turn, str(exc)))
        else:
            reply_events.put(("done", turn, updated_history))

    print(f"Loading Moonshine. Chat model: {model}")
    with mic:
        mic.load()
        mic.start()
        print(
            'Say "Hey Baby" to start, followed by your question. '
            f"Follow-ups stay active for {args.conversation_timeout:g} seconds after each reply.\n"
            f"Pause for {args.pause_seconds:g} seconds when done speaking. "
            'Say "Hey Baby" again to interrupt chat. Commands finish before the next request. '
            'Say "go to sleep" to end the conversation. '
            "Press Ctrl+C to stop."
        )
        try:
            while True:
                if monotonic() >= next_schedule_poll:
                    schedule.fire_due()
                    for notice in schedule.take_notifications():
                        print(f"\n[Schedule] {notice}", flush=True)
                    next_schedule_poll = monotonic() + 0.5
                try:
                    kind, text, at = speech_events.get_nowait()
                except Empty:
                    pass
                else:
                    if kind == "started":
                        if not utterance.speaking and not utterance.parts:
                            requires_wake = active_turn is not None
                        if active_turn is None and not requires_wake and conversation.speech_started(at):
                            print('\n[Waiting for "Hey Baby".]')
                        utterance.started()
                    else:
                        if not utterance.speaking and not utterance.parts:
                            requires_wake = active_turn is not None
                        if (requires_wake and utterance.parts and conversation.wake_prefix.match(text)
                                and not conversation.wake_prefix.match(utterance.parts[0])):
                            utterance.take()
                        utterance.finished(text, at)
                        if not utterance.parts and active_turn is None and not requires_wake:
                            conversation.wait_for_followup(at)
                    continue

                if conversation.expire(monotonic()):
                    print('\n[Waiting for "Hey Baby".]')

                text = None
                if active_turn is None and pending_utterances:
                    text = pending_utterances.popleft()
                elif utterance.ready(monotonic()):
                    text = utterance.take()
                    if requires_wake or active_turn is not None:
                        wake = conversation.wake_prefix.match(text)
                        if wake is None:
                            continue
                        stop = re.fullmatch(r"(?:please\s+)?stop[.!?\s]*", text[wake.end():], re.IGNORECASE)
                        if active_turn is not None and not active_chat:
                            if not stop:
                                pending_utterances.append(text)
                                print("\n[Request queued. Finishing the current command.]")
                            continue
                        if active_cancellation is not None:
                            active_cancellation.cancel()
                            active_cancellation = None
                            active_turn = None
                            print("\n[Chat interrupted.]")
                        if stop:
                            conversation.wait_for_followup(monotonic())
                            continue

                if text is not None:
                    was_awake = conversation.awake
                    prompt = conversation.accept(text, monotonic())
                    if prompt is None:
                        if was_awake and not conversation.awake:
                            history.clear()
                            print('\n[Waiting for "Hey Baby".]')
                        elif conversation.awake:
                            print("\n[I'm listening. What's your question?]")
                        continue
                    print(f"\nYou: {prompt}")
                    reply_started = False
                    turn_number += 1
                    active_turn = turn_number
                    active_cancellation = ChatCancellation()
                    route = route_command(prompt, getattr(history, "active_task", None))
                    active_chat = route["intent"] == "chat"
                    Thread(
                        target=run_reply,
                        args=(active_turn, prompt, history, active_cancellation, route),
                        daemon=True,
                    ).start()
                    continue

                try:
                    kind, turn, payload = reply_events.get(timeout=0.05)
                except Empty:
                    continue
                if turn != active_turn:
                    continue
                if kind == "chunk":
                    if not reply_started:
                        print("\nAssistant: ", end="", flush=True)
                        reply_started = True
                    print(payload, end="", flush=True)
                elif kind == "tool_debug":
                    if reply_started:
                        print()
                        reply_started = False
                    print(payload, flush=True)
                elif kind == "done":
                    history = payload
                    active_turn = None
                    active_cancellation = None
                    if reply_started:
                        print()
                        reply_started = False
                    conversation.wait_for_followup(monotonic())
                elif kind == "error":
                    active_turn = None
                    active_cancellation = None
                    print(f"\nError: {payload}", file=sys.stderr)
                    conversation.wait_for_followup(monotonic())
        except KeyboardInterrupt:
            print("\nStopping.")
        finally:
            if active_cancellation is not None:
                active_cancellation.cancel()
            mic.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
