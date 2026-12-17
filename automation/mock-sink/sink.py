"""Local stand-in for Telegram and an SMTP server, for testing notifications.

It accepts what the real services accept, records it, and sends nothing
anywhere. Standard library only.

HTTP (port 8025):
    POST /bot<token>/sendMessage   Telegram Bot API subset: chat_id, text, parse_mode.
    GET  /_messages[?channel=...]  Recorded messages ("telegram" or "email").
    DELETE /_messages              Forget everything recorded.
    POST /_control/fail            {"channel": "telegram"|"email", "count": N, "status": 500}
                                   makes the next N deliveries fail (retry tests).
    GET  /_health                  Liveness.

SMTP (port 1025): plain SMTP without authentication or TLS. Messages are parsed
and recorded with their subject, recipients, and text/HTML bodies.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import threading
import time
from email import policy
from email.parser import BytesParser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

logging.basicConfig(level=logging.INFO, format="%(asctime)s mock-sink %(message)s")
log = logging.getLogger("mock-sink")

HTTP_PORT = int(os.environ.get("MOCK_HTTP_PORT", "8025"))
SMTP_PORT = int(os.environ.get("MOCK_SMTP_PORT", "1025"))
EXPECTED_TOKEN = os.environ.get("MOCK_TELEGRAM_TOKEN", "")
"""When set, other bot tokens are refused like Telegram does (401)."""
MAX_TEXT = 4096
MAX_MESSAGES = 1000


class Store:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._messages: list[dict[str, Any]] = []
        self._failures: dict[str, tuple[int, int]] = {}
        self._next_id = 1

    def add(self, channel: str, data: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            record = {"id": self._next_id, "channel": channel, "received_at": time.time(), **data}
            self._next_id += 1
            self._messages.append(record)
            del self._messages[:-MAX_MESSAGES]
            return record

    def list(self, channel: str | None) -> list[dict[str, Any]]:
        with self._lock:
            return [m for m in self._messages if channel in (None, m["channel"])]

    def clear(self) -> None:
        with self._lock:
            self._messages.clear()
            self._failures.clear()

    def arm_failure(self, channel: str, count: int, status: int) -> None:
        with self._lock:
            self._failures[channel] = (count, status)

    def take_failure(self, channel: str) -> int | None:
        """The status to fail with if a failure is armed for ``channel``."""
        with self._lock:
            count, status = self._failures.get(channel, (0, 0))
            if count <= 0:
                return None
            self._failures[channel] = (count - 1, status)
            return status


STORE = Store()
SEND_MESSAGE = re.compile(r"^/bot(?P<token>[^/]+)/sendMessage$")


class Handler(BaseHTTPRequestHandler):
    server_version = "predmaint-mock-sink/1"

    def log_message(self, format: str, *args: Any) -> None:
        log.info("http %s", format % args)

    def _send(self, status: int, body: dict[str, Any] | list[Any]) -> None:
        payload = json.dumps(body, default=str).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _json_body(self) -> Any:
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b""
        if not raw:
            return {}
        if "application/x-www-form-urlencoded" in (self.headers.get("Content-Type") or ""):
            from urllib.parse import parse_qsl

            return dict(parse_qsl(raw.decode()))
        return json.loads(raw)

    def do_GET(self) -> None:
        path, _, query = self.path.partition("?")
        if path == "/_health":
            self._send(200, {"ok": True})
        elif path == "/_messages":
            params = dict(part.split("=", 1) for part in query.split("&") if "=" in part)
            self._send(200, STORE.list(params.get("channel")))
        else:
            self._send(404, {"ok": False, "description": "Not Found"})

    def do_DELETE(self) -> None:
        if self.path == "/_messages":
            STORE.clear()
            self._send(200, {"ok": True})
        else:
            self._send(404, {"ok": False, "description": "Not Found"})

    def do_POST(self) -> None:
        try:
            body = self._json_body()
        except (ValueError, UnicodeDecodeError):
            self._send(
                400, {"ok": False, "error_code": 400, "description": "Bad Request: invalid body"}
            )
            return
        if self.path == "/_control/fail":
            channel = body.get("channel", "telegram")
            STORE.arm_failure(channel, int(body.get("count", 1)), int(body.get("status", 500)))
            self._send(200, {"ok": True, "armed": channel})
            return
        match = SEND_MESSAGE.match(self.path)
        if not match:
            self._send(404, {"ok": False, "error_code": 404, "description": "Not Found"})
            return
        if EXPECTED_TOKEN and match["token"] != EXPECTED_TOKEN:
            self._send(401, {"ok": False, "error_code": 401, "description": "Unauthorized"})
            return
        failure = STORE.take_failure("telegram")
        if failure is not None:
            description = (
                HTTPStatus(failure).phrase if failure in HTTPStatus._value2member_map_ else "Error"
            )
            self._send(failure, {"ok": False, "error_code": failure, "description": description})
            return
        chat_id, text = body.get("chat_id"), body.get("text")
        if not chat_id:
            self._send(
                400,
                {"ok": False, "error_code": 400, "description": "Bad Request: chat_id is empty"},
            )
            return
        if not text:
            self._send(
                400,
                {
                    "ok": False,
                    "error_code": 400,
                    "description": "Bad Request: message text is empty",
                },
            )
            return
        if len(text) > MAX_TEXT:
            self._send(
                400,
                {"ok": False, "error_code": 400, "description": "Bad Request: message is too long"},
            )
            return
        record = STORE.add(
            "telegram",
            {"chat_id": str(chat_id), "text": text, "parse_mode": body.get("parse_mode")},
        )
        self._send(
            200,
            {
                "ok": True,
                "result": {
                    "message_id": record["id"],
                    "date": int(record["received_at"]),
                    "chat": {"id": chat_id},
                    "text": text,
                },
            },
        )


# --- SMTP -----------------------------------------------------------------------------


def parse_email(raw: bytes) -> dict[str, Any]:
    message = BytesParser(policy=policy.default).parsebytes(raw)
    text = html = None
    for part in message.walk() if message.is_multipart() else [message]:
        if part.is_multipart():
            continue
        content_type = part.get_content_type()
        if content_type == "text/plain" and text is None:
            text = part.get_content()
        elif content_type == "text/html" and html is None:
            html = part.get_content()
    return {
        "subject": str(message.get("Subject", "")),
        "from": str(message.get("From", "")),
        "to": str(message.get("To", "")),
        "text": text,
        "html": html,
    }


async def smtp_session(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    async def reply(line: str) -> None:
        writer.write((line + "\r\n").encode())
        await writer.drain()

    sender: str | None = None
    recipients: list[str] = []
    await reply("220 predmaint-mock-sink ESMTP ready")
    try:
        while True:
            raw = await reader.readline()
            if not raw:
                break
            line = raw.decode("utf-8", "replace").rstrip("\r\n")
            verb = line[:4].upper()
            if verb in ("EHLO", "HELO"):
                if verb == "EHLO":
                    await reply("250-predmaint-mock-sink")
                    await reply("250-8BITMIME")
                    await reply("250-SMTPUTF8")
                    await reply("250 SIZE 10485760")
                else:
                    await reply("250 predmaint-mock-sink")
            elif verb == "MAIL":
                sender, recipients = line.partition(":")[2].strip(), []
                await reply("250 OK")
            elif verb == "RCPT":
                if sender is None:
                    await reply("503 Need MAIL first")
                    continue
                recipients.append(line.partition(":")[2].strip())
                await reply("250 OK")
            elif verb == "DATA":
                if not recipients:
                    await reply("503 Need RCPT first")
                    continue
                await reply("354 End data with <CR><LF>.<CR><LF>")
                chunks: list[bytes] = []
                while True:
                    data_line = await reader.readline()
                    if data_line in (b".\r\n", b".\n", b""):
                        break
                    if data_line.startswith(b".."):
                        data_line = data_line[1:]  # undo dot-stuffing
                    chunks.append(data_line)
                failure = STORE.take_failure("email")
                if failure is not None:
                    await reply(
                        f"{failure if 400 <= failure < 600 else 451} Temporary failure (injected)"
                    )
                else:
                    record = STORE.add(
                        "email",
                        {
                            "envelope_from": sender,
                            "envelope_to": recipients,
                            **parse_email(b"".join(chunks)),
                        },
                    )
                    await reply(f"250 OK queued as {record['id']}")
                sender, recipients = None, []
            elif verb == "RSET":
                sender, recipients = None, []
                await reply("250 OK")
            elif verb == "NOOP":
                await reply("250 OK")
            elif verb == "QUIT":
                await reply("221 Bye")
                break
            else:
                await reply("502 Command not implemented")
    except (ConnectionError, asyncio.IncompleteReadError):
        pass
    finally:
        writer.close()


async def main() -> None:
    http = ThreadingHTTPServer(("0.0.0.0", HTTP_PORT), Handler)  # noqa: S104 - inside a container
    threading.Thread(target=http.serve_forever, daemon=True).start()
    smtp = await asyncio.start_server(smtp_session, "0.0.0.0", SMTP_PORT)  # noqa: S104
    log.info("listening: http %s, smtp %s", HTTP_PORT, SMTP_PORT)
    async with smtp:
        await smtp.serve_forever()


if __name__ == "__main__":
    asyncio.run(main())
