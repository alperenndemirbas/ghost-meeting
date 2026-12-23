"""The page where people record their face with a phone or a laptop camera.

Served by this computer to the local network, so the pictures go straight from
the browser to us. Browsers only open the camera on HTTPS pages, hence the
self-signed certificate (and the warning people have to click through).
"""

import base64
import binascii
import html
import ipaddress
import json
import os
import re
import socket
import ssl
import threading
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

from ghost_meeting.adapters.people_store import EmailTaken
from ghost_meeting.registration import Registrations
from ghost_meeting.vision.face_enrollment import NotEnoughFaces

PORT = 8443
PATH = "/kayit/"
MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 30 pictures are about 8 MB
MAX_FRAMES = 40
MAX_NAME_LENGTH = 60
MAX_EMAIL_LENGTH = 254
_EMAIL = re.compile(r"[^@\s]+@[^@\s]+\.[^@\s]+")  # catches typos, not fakes
_PAGE = Path(__file__).with_name("registration_page.html").read_text(encoding="utf-8")

EXPIRED = "Bağlantının süresi dolmuş ya da daha önce kullanılmış. Slack'te /kayit yazın."
UNCLEAR = (
    "Yüzünüz yeterince net görünmedi. Aydınlık bir yerde, karede tek başınıza "
    "ve kameraya yakın durup tekrar deneyin."
)


def start_registration_page(
    registrations: Registrations,
    make_template: Callable[[list[bytes]], np.ndarray],
    certificate: tuple[Path, Path],
    port: int = PORT,
    host: str = "0.0.0.0",
) -> ThreadingHTTPServer:
    """Serve the page on background threads until `.shutdown()`."""
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(*certificate)

    class Handler(_PageHandler):
        pass

    Handler.registrations = registrations
    Handler.make_template = staticmethod(make_template)
    server = ThreadingHTTPServer((host, port), Handler)
    # Without this the handshake would run on the one thread that accepts
    # visitors, and a single silent connection would block everybody else.
    server.socket = context.wrap_socket(
        server.socket, server_side=True, do_handshake_on_connect=False
    )
    threading.Thread(target=server.serve_forever, args=(0.1,), daemon=True).start()
    return server


class _PageHandler(BaseHTTPRequestHandler):
    registrations: Registrations
    make_template: Callable[[list[bytes]], np.ndarray]
    timeout = 30  # seconds a connection may stay silent

    def do_GET(self) -> None:
        ticket = self.registrations.find(self._token())
        if ticket is None:
            self._reply(404, "text/plain", EXPIRED)
            return
        self._reply(200, "text/html", _PAGE.replace("{{name}}", html.escape(ticket.name)))

    def do_POST(self) -> None:
        token = self._token()
        if self.registrations.find(token) is None:
            self._message(404, EXPIRED)
            return
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            length = -1
        if length < 0:
            self._message(400, "Geçersiz istek.")
            return
        if length > MAX_UPLOAD_BYTES:
            self._message(413, "Gönderilen görüntüler çok büyük.")
            return
        try:
            name, email, frames = _parse(self.rfile.read(length))
        except ValueError:
            self._message(400, "Adınızı ve e-posta adresinizi kontrol edip tekrar deneyin.")
            return
        try:
            template = self.make_template(frames)
        except NotEnoughFaces:
            self._message(422, UNCLEAR)
            return
        try:
            saved = self.registrations.complete(token, name, email, template)
        except EmailTaken:
            self._message(409, "Bu e-posta adresi başka birinin kaydında kullanılıyor.")
            return
        if saved:
            self._message(200, f"Teşekkürler {name}, kaydınız tamamlandı. Sayfayı kapatabilirsiniz.")
        else:
            self._message(404, EXPIRED)

    def log_message(self, *args) -> None:
        """Silent: the default log would print the secret links."""

    def _token(self) -> str:
        return self.path.removeprefix(PATH) if self.path.startswith(PATH) else ""

    def _message(self, status: int, text: str) -> None:
        self._reply(status, "application/json", json.dumps({"message": text}))

    def _reply(self, status: int, content_type: str, text: str) -> None:
        body = text.encode()
        self.send_response(status)
        self.send_header("Content-Type", f"{content_type}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        self.wfile.write(body)


def _parse(body: bytes) -> tuple[str, str, list[bytes]]:
    """The name, the e-mail and the JPEGs; ValueError if the request is malformed."""
    try:
        data = json.loads(body)
        name, email = data["name"].strip(), data["email"].strip().lower()
        jpegs = [base64.b64decode(frame, validate=True) for frame in data["frames"]]
    except (KeyError, TypeError, AttributeError, binascii.Error) as error:
        raise ValueError("malformed request") from error
    if not 0 < len(name) <= MAX_NAME_LENGTH or not 0 < len(jpegs) <= MAX_FRAMES:
        raise ValueError("missing or too long name, or no pictures")
    if len(email) > MAX_EMAIL_LENGTH or not _EMAIL.fullmatch(email):
        raise ValueError("not an e-mail address")
    return name, email, jpegs


def local_address() -> str:
    """This computer's address on the local network."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        try:
            # Nothing is sent: a UDP "connection" only picks the outgoing address.
            probe.connect(("192.0.2.1", 9))
        except OSError:
            return "127.0.0.1"
        return probe.getsockname()[0]


def ensure_certificate(folder: Path, address: str) -> tuple[Path, Path]:
    """The certificate and key for `address`, made again only when needed."""
    cert_path, key_path = folder / "registration_cert.pem", folder / "registration_key.pem"
    if cert_path.exists() and key_path.exists() and _still_good(cert_path, address):
        return cert_path, key_path

    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Ghost Meeting")])
    now = datetime.now(timezone.utc)
    addresses = {ipaddress.ip_address(address), ipaddress.ip_address("127.0.0.1")}
    certificate = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(days=1))
        .not_valid_after(now + timedelta(days=365))
        .add_extension(
            x509.SubjectAlternativeName(
                [x509.DNSName("localhost"), *(x509.IPAddress(a) for a in addresses)]
            ),
            critical=False,
        )
        .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
        .sign(key, hashes.SHA256())
    )
    folder.mkdir(parents=True, exist_ok=True)
    key_path.unlink(missing_ok=True)
    # Created unreadable for others from the start, not changed afterwards.
    with os.fdopen(os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as file:
        file.write(
            key.private_bytes(
                serialization.Encoding.PEM,
                serialization.PrivateFormat.PKCS8,
                serialization.NoEncryption(),
            )
        )
    cert_path.write_bytes(certificate.public_bytes(serialization.Encoding.PEM))
    return cert_path, key_path


def _still_good(cert_path: Path, address: str) -> bool:
    certificate = x509.load_pem_x509_certificate(cert_path.read_bytes())
    names = certificate.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    fresh = certificate.not_valid_after_utc > datetime.now(timezone.utc) + timedelta(days=1)
    return fresh and ipaddress.ip_address(address) in names.get_values_for_type(x509.IPAddress)
