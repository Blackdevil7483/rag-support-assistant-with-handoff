"""Small JSON API so the assistant can sit behind a chat widget.

POST /chat      {"message": "...", "session_id": "optional"}
GET  /handoffs  open handoff tickets
GET  /health
"""
from __future__ import annotations

import json
import logging
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .assistant import Assistant

log = logging.getLogger(__name__)
MAX_MESSAGE_CHARS = 2000


def make_handler(assistant: Assistant):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, body: dict) -> None:
            data = json.dumps(body, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/health":
                self._send(200, {"ok": True, "sections": len(assistant.index.chunks)})
            elif self.path == "/handoffs":
                self._send(200, {"open": assistant.queue.open_tickets()})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/chat":
                return self._send(404, {"error": "not found"})
            try:
                length = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(length) or b"{}")
                message = str(body.get("message", "")).strip()
            except (ValueError, json.JSONDecodeError):
                return self._send(400, {"error": "body must be JSON"})
            if not message:
                return self._send(400, {"error": "message is required"})
            if len(message) > MAX_MESSAGE_CHARS:
                return self._send(413, {"error": f"message longer than {MAX_MESSAGE_CHARS} characters"})

            reply = assistant.ask(message, body.get("session_id"))
            self._send(200, reply.to_dict())

        def log_message(self, fmt, *args):
            log.info("%s %s", self.address_string(), fmt % args)

    return Handler


def serve(assistant: Assistant, host: str = "127.0.0.1", port: int = 8000) -> None:
    server = ThreadingHTTPServer((host, port), make_handler(assistant))
    log.info("listening on http://%s:%s", host, port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
