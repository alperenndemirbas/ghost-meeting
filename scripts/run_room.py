"""Live demo: python scripts/run_room.py [rtsp url] [--scenario 1|2] [--slack ID]
[--google --organizer EMAIL] [--voice | --converse] [--tolerance-seconds N]
[--dwell-seconds N]  (q stops)

Scenario 1 (default): a fake meeting starts in 5 seconds with a 20 second tolerance.
Stay out of the camera's view and the MockNotifier complains about 25 seconds from now.
Scenario 2: no meeting is booked. Walk into view and stay for 15 seconds, and the
MockPrompter asks whether to reserve the room.
--google: use the room account's real Google Calendar (book a meeting there yourself).
With --google the real waiting times apply (10 min tolerance, 2 min dwell) unless
--tolerance-seconds / --dwell-seconds say otherwise.
--converse: scenario 2 as a real conversation: the question is spoken, the answer is
heard (microphone -> VAD -> Whisper), understood (Ollama) and booked in the calendar.
Every conversation is recorded in data/dialogues/ (answer WAVs + trace.json).
--audio-from-stream: with --converse, listen through the phone's microphone (the
stream's sound track) instead of this computer's microphone.
The room camera recognises people registered with /kayit: the question calls them by
name and the booking is made for them. Others are asked for a name.
With --slack, people can also register their face with /kayit (see run_registration.py).
A debug window shows what the camera sees, with boxes around detected people.
"""

import argparse
import asyncio
import functools
import os
import sys
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
from dotenv import load_dotenv
from googleapiclient.discovery import build
from run_registration import face_finder, open_people, start_registration
from slack_sdk import WebClient

from ghost_meeting.adapters.cached import CachedCalendar
from ghost_meeting.adapters.google_auth import get_credentials
from ghost_meeting.adapters.google_calendar import GoogleCalendar
from ghost_meeting.adapters.mock import MockCalendar, MockNotifier, MockPrompter
from ghost_meeting.adapters.slack import (
    ACTION_CANCEL,
    ACTION_COMING,
    SlackNotifier,
    UnknownOrganizerError,
    make_click_handler,
    start_slack_listener,
)
from ghost_meeting.adapters.voice import (
    VoicePrompter,
    beeper,
    piper_speaker,
    speak_in_background,
)
from ghost_meeting.adapters.people_store import PeopleStore
from ghost_meeting.agent.llm import OllamaClient
from ghost_meeting.agent.reservation import ReservationAgent
from ghost_meeting.audio.listener import Listener
from ghost_meeting.audio.microphone import (
    microphone_chunks,
    stream_audio_chunks,
    stream_has_audio,
)
from ghost_meeting.audio.stt import Transcriber
from ghost_meeting.audio.vad import SileroVad
from ghost_meeting.core.actions import NotifyOrganizer
from ghost_meeting.core.ports import CalendarProvider, Meeting, Notifier, Prompter
from ghost_meeting.core.state_machine import RoomStateMachine
from ghost_meeting.dialogue import DialoguePrompter, ReservationDialogue
from ghost_meeting.trace import TraceRecorder
from ghost_meeting.runner import RoomRunner
from ghost_meeting.vision.detector import DEFAULT_MODEL, Detection, PersonDetector
from ghost_meeting.vision.throttle import Throttle
from ghost_meeting.vision.visit import VisitRecognizer

DEFAULT_URL = "rtsp://localhost:8554/room1"
ROOM_ID = "room1"
PROJECT_DIR = Path(__file__).resolve().parent.parent
SECRETS_DIR = PROJECT_DIR / "secrets"
VOICE_MODEL = PROJECT_DIR / "models" / "tts" / "tr_TR-dfki-medium.onnx"
VAD_MODEL = PROJECT_DIR / "models" / "silero_vad.onnx"
DIALOGUE_DIR = PROJECT_DIR / "data" / "dialogues"  # one folder per conversation
DEFAULT_LLM = "gemma4-abl-text"


GREEN = (0, 255, 0)  # OpenCV colors are BGR, not RGB


def read_and_detect(
    capture: cv2.VideoCapture, detector: PersonDetector, throttle: Throttle
) -> tuple[np.ndarray, list[Detection] | None] | None:
    """Blocking: waits for one frame, then runs YOLO on it if a detection is due.

    Every frame is read, even the ones not detected: a reader that falls behind
    is dropped by MediaMTX, and the picture would lag. Detections: None = skipped.
    """
    ok, frame = capture.read()
    if not ok:
        return None
    if not throttle.due(time.monotonic()):
        return frame, None
    return frame, detector.detect_people(frame)


def draw_overlay(frame: np.ndarray, detections: list[Detection], state_name: str) -> None:
    """Draws boxes and a status line directly onto `frame`."""
    for d in detections:
        cv2.rectangle(frame, (d.x1, d.y1), (d.x2, d.y2), GREEN, 2)
        cv2.putText(frame, f"{d.confidence:.2f}", (d.x1, d.y1 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, GREEN, 1)
    status = f"people={len(detections)}  state={state_name}"
    cv2.putText(frame, status, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, GREEN, 2)


def mock_calendar(scenario: int) -> CalendarProvider:
    """Scenario 1 books a fake meeting; scenario 2 leaves the calendar empty."""
    calendar = MockCalendar()
    if scenario == 1:
        start = datetime.now() + timedelta(seconds=5)
        calendar.add_meeting(
            Meeting("m1", ROOM_ID, "ahmet", start, start + timedelta(minutes=5))
        )
    return calendar


def google_calendar() -> CalendarProvider:
    """The room account's primary calendar, asked at most every 30 s."""
    service = build("calendar", "v3", credentials=get_credentials(SECRETS_DIR))
    return CachedCalendar(GoogleCalendar(service, {ROOM_ID: "primary"}))


def voice_prompter() -> Prompter:
    """Speaks the question through the speaker; the camera loop keeps running meanwhile."""
    return VoicePrompter(speak_in_background(piper_speaker(VOICE_MODEL)))


def warm_up_and_report(llm: OllamaClient, agent: ReservationAgent, name: str) -> None:
    """Loads the LLM, asks it one real question (so the first real answer is not
    slow) and says when it is ready, so nobody talks to it before then."""
    start = time.monotonic()
    print(f"Loading the LLM ({name}) in the background...")
    try:
        llm.warm_up()  # long timeout: a cold load can take minutes
        agent.warm_up()
    except Exception as error:  # a background thread must not die silently
        print(f"LLM failed to load after {time.monotonic() - start:.0f} s: {error!r}")
        return
    print(f"LLM ready ({time.monotonic() - start:.0f} s)")


def dialogue_prompter(
    calendar: CalendarProvider,
    llm_model: str,
    visit: VisitRecognizer,
    audio_url: str | None = None,
) -> Prompter:
    """Loads every model of the conversation once, at start-up.

    The LLM is loaded on a background thread (~20 s) so the camera starts at once.
    `audio_url` given: listen to that stream's sound track instead of the microphone.
    """
    llm = OllamaClient(llm_model)
    agent = ReservationAgent(llm)
    threading.Thread(target=warm_up_and_report, args=(llm, agent, llm_model), daemon=True).start()
    print("Loading Whisper (speech to text)...")
    transcriber = Transcriber.load()
    transcriber.warm_up()
    if audio_url:
        open_audio = functools.partial(stream_audio_chunks, audio_url)
        print(f"Listening through the stream's sound: {audio_url}")
    else:
        open_audio = microphone_chunks
        print("Listening through this computer's microphone")
    listener = Listener(open_audio, SileroVad.load(VAD_MODEL))
    dialogue = ReservationDialogue(
        speak=piper_speaker(VOICE_MODEL),  # blocking on purpose: listen only after speaking
        listen=listener.listen,
        transcribe=transcriber.transcribe,
        agent=agent,
        calendar=calendar,
        start_trace=TraceRecorder(DIALOGUE_DIR).start,
        beep=beeper(),
        who=visit.who,
    )
    return DialoguePrompter(dialogue.run)


def build_runner(
    calendar: CalendarProvider,
    notifier: Notifier | None = None,
    tolerance: timedelta | None = None,
    prompter: Prompter | None = None,
    dwell: timedelta | None = None,
) -> RoomRunner:
    """`tolerance` / `dwell` None keep the state machine's real defaults (10 min / 2 min)."""
    options = {}
    if tolerance is not None:
        options["tolerance"] = tolerance
    if dwell is not None:
        options["dwell"] = dwell
    machine = RoomStateMachine(ROOM_ID, **options)
    return RoomRunner(
        ROOM_ID,
        calendar,
        notifier or MockNotifier(),
        prompter or MockPrompter(),
        machine=machine,
    )


class ForgivingNotifier:
    """Organizers who never registered have no Slack ID here. Say so and go on:
    one unknown organizer must not stop the whole room."""

    def __init__(self, inner: Notifier) -> None:
        self._inner = inner

    def notify_organizer(self, action: NotifyOrganizer) -> None:
        try:
            self._inner.notify_organizer(action)
        except UnknownOrganizerError as error:
            print(f"[slack] nobody notified: {error}")


def connect_slack(user_id: str, organizer: str | None, people: PeopleStore) -> tuple[Notifier, str, str]:
    """Reads the tokens from .env; returns the notifier plus the two tokens."""
    load_dotenv()
    bot_token = os.environ.get("SLACK_BOT_TOKEN")
    app_token = os.environ.get("SLACK_APP_TOKEN")
    if not bot_token or not app_token:
        sys.exit("SLACK_BOT_TOKEN or SLACK_APP_TOKEN is missing; check your .env file")

    def find_user(email: str) -> str | None:
        """Registered people first; `--organizer` is for somebody who is not."""
        return people.slack_id_for(email) or (user_id if email == organizer else None)

    notifier = ForgivingNotifier(SlackNotifier(WebClient(token=bot_token), find_user))
    return notifier, bot_token, app_token


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one room against a live RTSP stream.")
    parser.add_argument("url", nargs="?", default=DEFAULT_URL, help="RTSP stream address")
    parser.add_argument("--scenario", type=int, choices=[1, 2], default=1)
    parser.add_argument(
        "--slack", metavar="MEMBER_ID",
        help="send real Slack DMs to this member and listen for their button clicks",
    )
    parser.add_argument(
        "--google", action="store_true",
        help="use the room's real Google Calendar instead of the fake one (ignores --scenario)",
    )
    parser.add_argument(
        "--organizer", metavar="EMAIL",
        help="with --google --slack: an organizer who has not registered with /kayit; "
        "their messages go to the --slack member",
    )
    parser.add_argument(
        "--voice", action="store_true",
        help="say the reservation question out loud (Piper) instead of printing it",
    )
    parser.add_argument(
        "--converse", action="store_true",
        help="ask out loud, listen to the answer, understand it with the LLM and book the room",
    )
    parser.add_argument(
        "--audio-from-stream", action="store_true",
        help="with --converse: hear the answer through the stream's sound (the phone's "
        "microphone) instead of this computer's microphone",
    )
    parser.add_argument(
        "--llm-model", default=DEFAULT_LLM, metavar="NAME",
        help=f"Ollama model for --converse (default: {DEFAULT_LLM})",
    )
    parser.add_argument(
        "--tolerance-seconds", type=int, metavar="N",
        help="how long to wait for the organizer (default: 20 with the fake calendar, "
        "the real 10 minutes with --google)",
    )
    parser.add_argument(
        "--dwell-seconds", type=int, metavar="N",
        help="how long someone stays in an unbooked room before being asked (default: "
        "15 with the fake calendar, the real 2 minutes with --google)",
    )
    parser.add_argument(
        "--model", default=DEFAULT_MODEL, metavar="PATH",
        help=f"person detector weights (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--detect-fps", type=float, default=5, metavar="N",
        help="person detections per second; the rest of the frames are only shown "
        "(default: 5; 0 = every frame)",
    )
    args = parser.parse_args()
    if args.audio_from_stream and not args.converse:
        parser.error("--audio-from-stream only makes sense with --converse")
    return args


def check_stream_sound(url: str) -> None:
    """Stops at start-up if the answers could never be heard (before ~20 s of loading)."""
    try:
        has_audio = stream_has_audio(url)
    except RuntimeError as error:
        sys.exit(f"Could not check the stream's sound ({url}):\n{error}")
    if not has_audio:
        sys.exit(
            f"The stream has no sound track: {url}\n"
            "Turn the sound on in Larix (MediaMTX should say '2 tracks'), "
            "or drop --audio-from-stream to use this computer's microphone."
        )
    print("The stream has a sound track")


async def main() -> None:
    args = parse_args()
    url = args.url
    if args.audio_from_stream:
        check_stream_sound(url)
    detector = PersonDetector(args.model)
    # The model is really loaded at the first detection (~15 s from a cold disk).
    # Do it before connecting: MediaMTX drops a reader that stalls that long.
    detector.detect_people(np.zeros((1080, 1920, 3), np.uint8))
    throttle = Throttle(args.detect_fps or None)

    if args.google:
        calendar = google_calendar()
    else:
        calendar = mock_calendar(args.scenario)
    if args.tolerance_seconds is not None:
        tolerance = timedelta(seconds=args.tolerance_seconds)
    else:
        tolerance = None if args.google else timedelta(seconds=20)
    if args.dwell_seconds is not None:
        dwell = timedelta(seconds=args.dwell_seconds)
    else:
        dwell = None if args.google else timedelta(seconds=15)

    people, find_faces = open_people(), face_finder()
    visit = None
    if args.converse:
        find_faces(np.zeros((640, 640, 3), np.uint8))  # load now, not when somebody walks in
        visit = VisitRecognizer(find_faces, people.all)
        print(f"Face recognition ready ({len(people.all())} registered)")
        audio_url = url if args.audio_from_stream else None
        prompter = dialogue_prompter(calendar, args.llm_model, visit, audio_url)
    elif args.voice:
        prompter = voice_prompter()
    else:
        prompter = None

    socket = page = None
    if args.slack:
        # "ahmet" is the fake calendar's organizer.
        organizer = args.organizer or (None if args.google else "ahmet")
        notifier, bot_token, app_token = connect_slack(args.slack, organizer, people)
        runner = build_runner(calendar, notifier, tolerance, prompter, dwell)
        # Clicks arrive on Bolt's thread and land in the runner's mailbox.
        click = make_click_handler(ROOM_ID, runner.submit)
        # /kayit and /verilerimi-sil work while the room runs.
        page, actions, commands = start_registration(people, find_faces)
        socket = start_slack_listener(
            bot_token,
            app_token,
            {ACTION_COMING: click, ACTION_CANCEL: click, **actions},
            commands,
        )
        print("Slack listener connected")
    else:
        runner = build_runner(calendar, tolerance=tolerance, prompter=prompter, dwell=dwell)

    # Connect to the stream only now, right before the loop starts reading:
    # loading Whisper, the LLM, Google and Slack takes ~20 s, and MediaMTX
    # drops a reader that does not take its frames for that long.
    capture = cv2.VideoCapture(url)
    if not capture.isOpened():
        sys.exit(f"Could not open stream: {url}")

    last_state = None
    detections: list[Detection] = []
    try:
        while True:
            result = await asyncio.to_thread(read_and_detect, capture, detector, throttle)
            if result is None:
                sys.exit("Lost the stream")
            frame, fresh = result
            if fresh is not None:
                detections = fresh
                count = len(detections)
                if visit is not None:
                    visit.observe(frame, count, time.monotonic())
                runner.advance(datetime.now(), count)
            state = runner.machine.state
            if state != last_state:
                print(f"{datetime.now():%H:%M:%S} state={state.name} people={len(detections)}")
                last_state = state

            draw_overlay(frame, detections, state.name)
            cv2.imshow("ghost-meeting debug", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        if socket is not None:
            socket.close()
        if page is not None:
            page.shutdown()
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
