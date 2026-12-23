"""Face registration without the camera loop: python scripts/run_registration.py

People type /kayit in Slack, consent, and record their face on the page this
computer serves (phone or laptop, on the same Wi-Fi). Ctrl+C stops it.
Do not run it next to `run_room.py --slack`, which already includes it: Slack
would send each command to only one of the two.
"""

import functools
import os
import sys
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

from ghost_meeting.adapters.people_store import PeopleStore
from ghost_meeting.adapters.registration_page import (
    PATH,
    PORT,
    ensure_certificate,
    local_address,
    start_registration_page,
)
from ghost_meeting.adapters.slack import start_slack_listener
from ghost_meeting.adapters.slack_registration import Handlers, registration_handlers
from ghost_meeting.registration import Registrations, template_from_jpegs
from ghost_meeting.vision.face_recognizer import FaceRecognizer

PROJECT_DIR = Path(__file__).resolve().parent.parent
PEOPLE_DB = PROJECT_DIR / "data" / "people.db"
FACE_MODEL = "buffalo_l"


def template_maker():
    """Loads the face model at the first registration: RAM is tight and most
    runs register nobody. One registration at a time, so they do not slow
    each other (and the room) down."""
    load = functools.cache(lambda: FaceRecognizer(FACE_MODEL))
    lock = threading.Lock()

    def make_template(jpegs: list[bytes]) -> np.ndarray:
        with lock:
            return template_from_jpegs(jpegs, load().faces)

    return make_template


def page_links(address: str, token: str) -> dict[str, str]:
    return {
        "Telefondan ya da başka bir bilgisayardan kaydol": f"https://{address}:{PORT}{PATH}{token}",
        "Oda sisteminin çalıştığı bilgisayardan kaydol": f"https://localhost:{PORT}{PATH}{token}",
    }


def start_registration() -> tuple[ThreadingHTTPServer, Handlers, Handlers]:
    """Starts the page; returns it with the Slack button and command handlers."""
    PEOPLE_DB.parent.mkdir(exist_ok=True)
    registrations = Registrations(PeopleStore(PEOPLE_DB))
    address = local_address()
    page = start_registration_page(
        registrations, template_maker(), ensure_certificate(PROJECT_DIR / "secrets", address)
    )
    print(f"Registration page ready on https://{address}:{PORT}")
    return page, *registration_handlers(registrations, functools.partial(page_links, address))


def main() -> None:
    load_dotenv()
    bot_token, app_token = os.environ.get("SLACK_BOT_TOKEN"), os.environ.get("SLACK_APP_TOKEN")
    if not bot_token or not app_token:
        sys.exit("SLACK_BOT_TOKEN or SLACK_APP_TOKEN is missing; check your .env file")
    page, actions, commands = start_registration()
    socket = start_slack_listener(bot_token, app_token, actions, commands)
    print("Slack listener connected. Type /kayit in Slack. Ctrl+C stops.")
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        pass
    finally:
        socket.close()
        page.shutdown()


if __name__ == "__main__":
    main()
