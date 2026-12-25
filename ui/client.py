"""Small HTTP client shared by dashboard pages; no database access."""
from __future__ import annotations
import os
from urllib.parse import urlparse
import httpx

class APIError(RuntimeError):
    pass

class Client:
    def __init__(self, base_url: str | None = None):
        self.base_url = (base_url or os.environ.get("MODELFORGE_API_URL", "http://127.0.0.1:8000")).rstrip("/")
        parsed = urlparse(self.base_url)
        if parsed.scheme not in {"http", "https"} or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError("The dashboard API must use a local loopback address")

    def request(self, method, path, **kwargs):
        try:
            response = httpx.request(method, self.base_url + path, timeout=120.0, **kwargs)
            if response.is_error:
                try:
                    detail = response.json().get("error", {}).get("message", response.reason_phrase)
                except ValueError:
                    detail = response.reason_phrase
                raise APIError(f"{response.status_code}: {detail}")
            if response.headers.get("content-type", "").startswith("image/"):
                return response.content
            return response.json()
        except httpx.HTTPError as error:
            raise APIError("Cannot reach the local ModelForge API") from error

    def get(self, path):
        return self.request("GET", path)

    def post(self, path, payload=None, **kwargs):
        return self.request("POST", path, json=payload, **kwargs) if payload is not None else self.request("POST", path, **kwargs)
