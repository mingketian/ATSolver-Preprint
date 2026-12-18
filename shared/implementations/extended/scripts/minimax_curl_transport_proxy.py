#!/usr/bin/env python3
"""Local no-log adapter from Python HTTP to MiniMax HTTPS via system libcurl."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


UPSTREAM_ROOT = "https://api.minimax.io"
ALLOWED_PATHS = {"/anthropic/v1/messages", "/v1/chat/completions"}
STATUS_MARKER = b"\n__ATSOLVER_HTTP_STATUS__="
MAX_REQUEST_BYTES = 8 * 1024 * 1024


def _safe_header(name: str, value: str | None) -> bytes | None:
    if value is None:
        return None
    if "\r" in value or "\n" in value:
        raise ValueError(f"invalid newline in {name} header")
    return f"{name}: {value}\n".encode("utf-8")


class Handler(BaseHTTPRequestHandler):
    server_version = "ATSolverMiniMaxTransport/1"

    def log_message(self, _format: str, *_args: object) -> None:
        return

    def do_POST(self) -> None:  # noqa: N802 - stdlib handler API
        if self.path not in ALLOWED_PATHS:
            self.send_error(404)
            return
        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self.send_error(400)
            return
        if content_length < 1 or content_length > MAX_REQUEST_BYTES:
            self.send_error(413)
            return
        body = self.rfile.read(content_length)
        forwarded = [
            _safe_header("X-Api-Key", self.headers.get("X-Api-Key")),
            _safe_header("Authorization", self.headers.get("Authorization")),
            _safe_header("Anthropic-Version", self.headers.get("Anthropic-Version")),
            _safe_header("Content-Type", self.headers.get("Content-Type") or "application/json"),
            _safe_header("Accept", self.headers.get("Accept") or "application/json"),
        ]
        header_payload = b"".join(value for value in forwarded if value is not None)
        read_fd, write_fd = os.pipe()
        try:
            os.write(write_fd, header_payload)
        finally:
            os.close(write_fd)
        command = [
            "/usr/bin/curl",
            "-sS",
            "--max-time",
            "95",
            "--request",
            "POST",
            "--header",
            f"@/dev/fd/{read_fd}",
            "--data-binary",
            "@-",
            "--write-out",
            STATUS_MARKER.decode("ascii") + "%{http_code}",
            UPSTREAM_ROOT + self.path,
        ]
        try:
            completed = subprocess.run(
                command,
                input=body,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                pass_fds=(read_fd,),
                timeout=100,
                check=False,
            )
        except subprocess.TimeoutExpired:
            self._transport_error("curl_timeout")
            return
        finally:
            os.close(read_fd)
        if completed.returncode != 0 or STATUS_MARKER not in completed.stdout:
            self._transport_error("curl_transport_failure")
            return
        response_body, raw_status = completed.stdout.rsplit(STATUS_MARKER, 1)
        try:
            status = int(raw_status.strip())
        except ValueError:
            self._transport_error("curl_status_parse_failure")
            return
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(response_body)))
        self.end_headers()
        self.wfile.write(response_body)

    def _transport_error(self, error_type: str) -> None:
        body = json.dumps({"error": {"type": error_type}}).encode("utf-8")
        self.send_response(502)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--port-file", type=Path, required=True)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    args.port_file.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.port_file.with_suffix(args.port_file.suffix + ".tmp")
    temporary.write_text(str(server.server_port) + "\n", encoding="utf-8")
    temporary.replace(args.port_file)
    server.serve_forever(poll_interval=0.5)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
