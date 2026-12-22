"""A minimal HTTP endpoint on the standard library.

    POST /v1/ocr   body: the raw image bytes   -> JSON with text, line boxes and confidences
    GET  /healthz                              -> {"status": "ok"}

There is no TLS, authentication or rate limiting: it binds to 127.0.0.1 unless told otherwise and
belongs behind a proxy that provides them.
"""

from __future__ import annotations

import argparse
import json
import logging
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .engine import Recogniser
from .imaging import MAX_BYTES, ImageRejected, load_gray

log = logging.getLogger("kannada_ocr.server")
MAX_WAITING = 8


class OCRServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address: tuple[str, int], recogniser: Recogniser, max_bytes: int = MAX_BYTES):
        super().__init__(address, Handler)
        self.recogniser, self.max_bytes = recogniser, max_bytes
        self.one_at_a_time = threading.Lock()  # recognition is CPU-bound
        self.slots = threading.BoundedSemaphore(MAX_WAITING)  # bounds memory held by queued images


class Handler(BaseHTTPRequestHandler):
    server: OCRServer
    timeout = 15  # seconds a socket read may stall, so slow clients cannot pin threads

    def _reply(self, status: int, body: dict) -> None:
        data = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        if status >= 400:  # the request body may be unread, so the connection cannot be reused
            self.send_header("Connection", "close")
            self.close_connection = True
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        if self.path == "/healthz":
            self._reply(200, {"status": "ok"})
        else:
            self._reply(404, {"error": "not found"})

    def do_POST(self) -> None:
        if self.path != "/v1/ocr":
            return self._reply(404, {"error": "not found"})
        length = self.headers.get("Content-Length", "")
        if not (length.isascii() and length.isdigit()):
            return self._reply(411, {"error": "a Content-Length header is required"})
        if int(length) > self.server.max_bytes:
            return self._reply(413, {"error": f"image is larger than {self.server.max_bytes} bytes"})
        if not self.server.slots.acquire(blocking=False):
            return self._reply(503, {"error": "busy, try again"})
        try:
            data = self.rfile.read(int(length))
            with self.server.one_at_a_time:
                gray = load_gray(data, max_bytes=self.server.max_bytes)
                page = self.server.recogniser.read_page(gray)
            self._reply(200, page.to_dict())
        except ImageRejected as e:
            self._reply(400, {"error": str(e)})
        except TimeoutError:
            self.close_connection = True
        except Exception:
            log.exception("recognition failed")
            self._reply(500, {"error": "internal error"})
        finally:
            self.server.slots.release()

    def log_message(self, format: str, *args) -> None:
        log.info("%s %s", self.address_string(), format % args)


def main() -> None:
    ap = argparse.ArgumentParser(prog="ocr-server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    server = OCRServer((args.host, args.port), Recogniser())
    log.info("listening on http://%s:%d", args.host, server.server_port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
