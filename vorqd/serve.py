"""The sync endpoint: an OpenAI-compatible door on ``provider.sync.port``.

Plain HTTP; TLS is the host's. ``POST /v1/chat/completions`` is a sync call
(:mod:`vorqd.sync`); ``GET /v1/models`` lists the models served this way with
their rates; ``GET /v1/attestation/report`` and ``GET /v1/signature/{id}`` relay
an ``attestation`` backend's report and its signature over a completion served
here. Any origin may call it from a browser: authority is the
``PAYMENT-SIGNATURE`` header, never a cookie, so CORS allows every header and
no credentials, and the ``402``'s ``PAYMENT-REQUIRED`` is readable cross-origin.
"""

from __future__ import annotations

import asyncio
import contextlib

import uvicorn
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from .errors import ConfigError
from .sync import EXPOSED_HEADERS, PAYMENT_SIGNATURE_HEADER, Passthrough, Reply, SyncService


def build_app(service: SyncService, url: str) -> Starlette:
    """``url`` is the endpoint's public origin (``provider.sync.url``)."""

    async def chat(request: Request) -> Response:
        raw = await request.body()
        reply = await service.complete(raw, payment=request.headers.get(PAYMENT_SIGNATURE_HEADER),
                                       resource=url + request.url.path)
        if isinstance(reply, Reply):
            return JSONResponse(reply.body, status_code=reply.status, headers=reply.headers)
        return StreamingResponse(reply.events, media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache"})

    async def models(_request: Request) -> Response:
        return JSONResponse(service.models())

    def answer(reply: Reply | Passthrough) -> Response:
        if isinstance(reply, Passthrough):
            return Response(reply.content, media_type="application/json")
        return JSONResponse(reply.body, status_code=reply.status, headers=reply.headers)

    async def report(request: Request) -> Response:
        q = request.query_params
        return answer(await service.attestation_report(q.get("model"), q.get("nonce")))

    async def signature(request: Request) -> Response:
        return answer(await service.signature(request.path_params["id"]))

    return Starlette(
        routes=[Route("/v1/chat/completions", chat, methods=["POST"]),
                Route("/v1/models", models, methods=["GET"]),
                Route("/v1/attestation/report", report, methods=["GET"]),
                Route("/v1/signature/{id}", signature, methods=["GET"])],
        middleware=[Middleware(CORSMiddleware, allow_origins=["*"],
                               allow_methods=["GET", "POST"], allow_headers=["*"],
                               allow_credentials=False, expose_headers=EXPOSED_HEADERS)],
    )


class _Server(uvicorn.Server):
    """Signals are the daemon's: its own handler drains jobs and sync calls alike."""

    @contextlib.contextmanager
    def capture_signals(self):
        yield


class SyncServer:
    """The endpoint's lifecycle, started and stopped with the daemon's."""

    def __init__(self, service: SyncService, port: int, url: str, host: str = "0.0.0.0") -> None:
        self._config = uvicorn.Config(
            build_app(service, url), host=host, port=port, lifespan="off", log_config=None,
            access_log=False, server_header=False,
        )
        self._server: _Server | None = None
        self._task: asyncio.Task | None = None

    @property
    def port(self) -> int:
        """The bound port (useful with ``port=0``)."""
        return self._server.servers[0].sockets[0].getsockname()[1]

    async def start(self) -> None:
        self._server = _Server(self._config)
        self._task = asyncio.create_task(self._server.serve())
        while not self._server.started:
            if self._task.done():
                # uvicorn ends a bind failure with SystemExit after logging it.
                try:
                    self._task.result()
                except BaseException as exc:  # noqa: BLE001 — named below
                    raise ConfigError(
                        f"provider.sync: cannot listen on port {self._config.port} ({exc!r})"
                    ) from None
                raise ConfigError(f"provider.sync: the endpoint on port {self._config.port} "
                                  "stopped before it started")
            await asyncio.sleep(0.01)

    async def stop(self) -> None:
        """Stop accepting; calls in flight stream to their end first."""
        if self._server is None or self._task is None:
            return
        self._server.should_exit = True
        await self._task
        self._server = self._task = None
