"""Bound request bodies before route parsers see them."""
from __future__ import annotations

import uuid

from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import JSONResponse


class RequestBudget:
    def __init__(self, app, max_bytes: int):
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request_id = uuid.uuid4().hex
        scope.setdefault("state", {})["request_id"] = request_id

        async def respond(message):
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message)["X-Request-ID"] = request_id
            await send(message)

        async def reject(status, code, message):
            response = JSONResponse({"error": {"code": code, "message": message, "request_id": request_id}},
                                    status_code=status)
            await response(scope, receive, respond)

        lengths = Headers(scope=scope).getlist("content-length")
        if lengths and (len(lengths) != 1 or not lengths[0].isascii() or not lengths[0].isdecimal()):
            await reject(400, "invalid_content_length", "Invalid Content-Length header")
            return
        length = lengths[0].lstrip("0") if lengths else ""
        limit = str(self.max_bytes)
        if (len(length), length) > (len(limit), limit):
            await reject(413, "request_too_large", "Request exceeds size limit")
            return

        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunk = message.get("body", b"")
            if len(body) + len(chunk) > self.max_bytes:
                await reject(413, "request_too_large", "Request exceeds size limit")
                return
            body.extend(chunk)
            if not message.get("more_body", False):
                break

        replayed = False

        async def buffered_receive():
            nonlocal replayed
            if replayed:
                return await receive()
            replayed = True
            payload = bytes(body)
            body.clear()
            return {"type": "http.request", "body": payload, "more_body": False}

        await self.app(scope, buffered_receive, respond)
