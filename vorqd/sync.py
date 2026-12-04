"""The sync tier: one caller's chat completion, held, streamed and charged.

A caller calls the daemon's OpenAI-compatible endpoint (:mod:`vorqd.serve`)
with the x402 v2 ``PAYMENT-SIGNATURE`` header, a payment payload under the
scheme ``vorq-balance``. The daemon reads no part of it, verifies no signature
and prices nothing. Per call it works out two ceilings — the body's bytes plus
:data:`~vorqd.media_units.TEXT_IMAGE_UNITS` per image in, the caller's output
cap (or :data:`DEFAULT_MAX_TOKENS`) out, forced on the upstream request — and
asks the coordinator to lock them against the caller's balance
(``POST /sync/holds``, carrying the header verbatim as ``payment``). It then
streams the upstream through unmodified and reports the backend's usage
(``POST /sync/holds/{id}/charge``); the coordinator prices it and releases the
rest of the lock.

The coordinator alone builds and checks the payment requirement. Every ``402``
of the hold door — no header, a refused payment, a short balance — reaches the
caller with the coordinator's body and the x402 ``PAYMENT-REQUIRED`` header. A
call without the header asks the hold door for that ``402`` before it takes a
model slot; at most :data:`UNPAID_PROBES` ask at once.

Every request that can be refused is refused before the hold. Every hold taken
ends in exactly one of two ways: charged, or left to expire at the coordinator
after a logged failure. A caller that goes away mid-stream is still billed —
the upstream is drained to its usage block first — and an upstream failure
with no usage block charges zeros.

**No request or response content is ever logged on this path**: status, ids
and token counts only.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import re
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import AsyncIterator

import httpx

from . import media_units
from .backend import ChatStream, text_image_count
from .config import ModelConfig, VorqdConfig
from .errors import BackendError, BackendExhausted, MediaInputRefused, SyncRefused
from .limits import SYNC, retry_delay
from .node import NodeClient, SyncHold

log = logging.getLogger("vorqd")

#: The output ceiling of a call that names neither ``max_tokens`` nor
#: ``max_completion_tokens``.
DEFAULT_MAX_TOKENS = 4096

#: Charge attempts, and the wait between them: doubling from the first value up
#: to the second. About two minutes in all — a coordinator restart — well inside
#: the hold's lifetime; past it the hold is left to expire.
CHARGE_ATTEMPTS = 8
CHARGE_RETRY_S = 1.0
CHARGE_RETRY_MAX_S = 30.0

#: How long before the hold expires the upstream is cut, so the charge still
#: lands on a live hold.
CHARGE_MARGIN_S = 60.0

#: Calls without ``PAYMENT-SIGNATURE`` asking the hold door at once. Past it a
#: call is answered ``429`` without asking, so unpaid probes cannot crowd the
#: coordinator connections that holds, charges and jobs share.
UNPAID_PROBES = 8

#: The error event a streaming caller is sent when the upstream fails after the
#: first byte: the response is under way and its status cannot change.
UPSTREAM_FAILED_EVENT = (
    b'data: {"error":{"message":"the upstream failed mid-stream","type":"server_error",'
    b'"param":null,"code":"upstream_failed"}}\n\n'
)

#: Report and signature reads in flight at once; past it a read is answered ``429``.
ATTESTATION_READS = 8

#: How long, and how many, served completion ids of ``attestation`` backends
#: are remembered for ``GET /v1/signature/{id}``.
SERVED_TTL_S = 600.0
SERVED_CAP = 4096

_NONCE = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class Reply:
    """A whole answer: status, JSON body, extra headers."""

    status: int
    body: dict
    headers: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Passthrough:
    """A ``200`` whose JSON body is an upstream's, byte for byte."""

    content: bytes


@dataclass(frozen=True)
class StreamReply:
    """A ``200`` streamed as server-sent events."""

    events: AsyncIterator[bytes]


def error(status: int, message: str, *, type_: str, code: str, param: str | None = None,
          headers: dict | None = None) -> Reply:
    """The OpenAI error envelope ``{error: {message, type, param, code}}``."""
    return Reply(status, {"error": {"message": message, "type": type_, "param": param,
                                    "code": code}}, headers or {})


def _invalid(message: str, *, param: str | None = None, code: str = "invalid_request",
             status: int = 400) -> Reply:
    return error(status, message, type_="invalid_request_error", code=code, param=param)


# --------------------------------------------------------------------------- #
# The 402
# --------------------------------------------------------------------------- #

#: The caller's x402 v2 payment payload: base64, opaque here.
PAYMENT_SIGNATURE_HEADER = "PAYMENT-SIGNATURE"

#: Where an x402 v2 client reads a ``402``: base64 of the ``PaymentRequired`` JSON.
PAYMENT_REQUIRED_HEADER = "PAYMENT-REQUIRED"

#: Response headers a cross-origin caller must be able to read.
EXPOSED_HEADERS = [PAYMENT_REQUIRED_HEADER]


def payment_required(body: dict, resource: str) -> Reply:
    """``402``: the hold door's answer, its body unchanged, with the x402 v2
    ``PaymentRequired`` built from it in ``PAYMENT-REQUIRED``. ``resource`` is
    the URL the caller called."""
    required = {
        "x402Version": 2,
        "error": body["error"]["message"],
        "resource": {"url": resource, "description": "OpenAI-compatible chat completions",
                     "mimeType": "application/json"},
        "accepts": body["accepts"],
    }
    encoded = base64.b64encode(json.dumps(required, separators=(",", ":")).encode()).decode()
    return Reply(402, body, {PAYMENT_REQUIRED_HEADER: encoded, "Cache-Control": "no-store"})


def _out_of_contract(what: str) -> Reply:
    """``502``: the hold door answered what it never should; logged, never served."""
    log.error("sync hold door out of contract: %s", what)
    return error(502, "the coordinator answered out of contract", type_="server_error",
                 code="coordinator_error")


# --------------------------------------------------------------------------- #
# The service
# --------------------------------------------------------------------------- #


def _count(value) -> int:
    """A usage count as a non-negative int; anything else is 0."""
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0


def _usage_counts(usage: dict | None) -> tuple[int, int, int]:
    """``(prompt, cached, completion)`` from an upstream usage block; zeros without one."""
    if not isinstance(usage, dict):
        return 0, 0, 0
    prompt = _count(usage.get("prompt_tokens"))
    details = usage.get("prompt_tokens_details")
    cached = _count(details.get("cached_tokens")) if isinstance(details, dict) else 0
    return prompt, min(cached, prompt), _count(usage.get("completion_tokens"))


def _ceiling(body: dict, key: str) -> int | None | Reply:
    value = body.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        return _invalid(f"'{key}' must be a positive integer", param=key)
    return value


def _refused(exc: SyncRefused, resource: str) -> Reply:
    """A refused hold: every ``402`` as :func:`payment_required`, anything else relayed."""
    if exc.status != 402:
        log.info("sync hold refused (HTTP %s, %s)", exc.status, exc.code)
        return Reply(exc.status, exc.body)
    body = exc.body
    message = body["error"].get("message") if isinstance(body.get("error"), dict) else None
    if not isinstance(body.get("accepts"), list) or not isinstance(message, str):
        return _out_of_contract(f"a 402 ({exc.code}) without accepts or an error message")
    return payment_required(body, resource)


def _unreachable(exc: httpx.HTTPError) -> Reply:
    log.warning("sync hold failed: coordinator unreachable (%s)", type(exc).__name__)
    return error(503, "the coordinator could not be reached; retry later",
                 type_="server_error", code="coordinator_unavailable")


class SyncService:
    """Holds, streams and charges sync calls for the models with a ``sync`` entry.

    ``scheduler`` lends each model's throttle, breaker and retry policy, so a
    backend's limits bound its jobs and its sync calls together; ``drivers`` is
    the backend each sync model is served through.
    """

    def __init__(self, config: VorqdConfig, node: NodeClient, scheduler, drivers: dict, *,
                 sleep=asyncio.sleep, clock=time.time) -> None:
        self._models: dict[str, ModelConfig] = {m.model: m for m in config.models
                                                if m.sync is not None}
        self._node = node
        self._sched = scheduler
        self._drivers = drivers
        self._sleep = sleep
        self._clock = clock
        self._calls: set[asyncio.Task] = set()
        self._probes = 0
        self._reads = 0
        #: completion id -> (model, expiry), oldest first.
        self._served: OrderedDict[str, tuple[str, float]] = OrderedDict()

    # -- GET /v1/models ------------------------------------------------------

    def models(self) -> dict:
        """The sync models in the OpenAI list shape, each with its catalog id and rates."""
        resolver = self._node.models
        data = []
        for name, model in self._models.items():
            rate = model.sync
            rate_in = rate.rate_in or "0"
            data.append({
                "id": name, "object": "model", "created": 0, "owned_by": "vorq",
                "model_id": resolver.model_id(name) if resolver is not None else None,
                "pricing": {"rate_in": rate_in, "rate_in_cached": rate.rate_in_cached or rate_in,
                            "rate_out": rate.rate_out},
            })
        return {"object": "list", "data": data}

    # -- POST /v1/chat/completions ---------------------------------------------

    async def complete(self, raw: bytes, *, payment: str | None,
                       resource: str) -> Reply | StreamReply:
        """One call, start to answer. ``payment`` is the caller's
        ``PAYMENT-SIGNATURE`` value, or ``None`` without one; ``resource`` is the
        URL the caller called."""
        try:
            body = json.loads(raw)
        except ValueError:
            return _invalid("the body is not JSON")
        if not isinstance(body, dict):
            return _invalid("the body must be a JSON object")
        name = body.get("model")
        model = self._models.get(name) if isinstance(name, str) else None
        if model is None:
            return _invalid("this endpoint serves no such model; GET /v1/models lists them",
                            param="model", code="model_not_found", status=404)
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            return _invalid("'messages' must be a non-empty list", param="messages")
        stream = body.get("stream", False)
        if not isinstance(stream, bool):
            return _invalid("'stream' must be true or false", param="stream")
        caps = [_ceiling(body, k) for k in ("max_tokens", "max_completion_tokens")]
        for cap in caps:
            if isinstance(cap, Reply):
                return cap
        units_out = next((c for c in caps if c is not None), DEFAULT_MAX_TOKENS)
        try:
            images = text_image_count(body)
        except MediaInputRefused as exc:
            return _invalid(str(exc), param="messages", code="unsupported_content")
        units_in = len(raw) + media_units.TEXT_IMAGE_UNITS * images
        resolver = self._node.models
        if resolver is None:
            return error(503, "the endpoint is starting", type_="server_error",
                         code="unavailable")
        model_id = resolver.model_id(model.model)
        if payment is None:
            if self._probes >= UNPAID_PROBES:
                return error(429, "too many calls without payment; retry later",
                             type_="rate_limit_error", code="rate_limit_exceeded",
                             headers={"Retry-After": "1"})
            # Counted before the first await, so the limit cannot be overrun.
            self._probes += 1
            try:
                return await self._payment_required(model, model_id, units_in, units_out,
                                                    resource)
            finally:
                self._probes -= 1

        throttle, breaker, _policy = self._sched.limits(model.model)
        if breaker.tripped():
            return error(503, "this model is resting after upstream faults; retry later",
                         type_="server_error", code="unavailable")
        wait = throttle.wait_s()
        if wait > 0 or throttle.startable() <= 0:
            headers = {"Retry-After": str(max(1, int(wait + 0.999)))} if wait > 0 else {}
            return error(429, "this model is at its concurrency or rate limit; retry later",
                         type_="rate_limit_error", code="rate_limit_exceeded", headers=headers)
        # Taken before the first await, so two calls cannot both see the last slot.
        throttle.hold()
        throttle.acquire()

        try:
            hold = await self._node.sync_hold(model_id, units_in, units_out, payment)
        except BaseException as exc:
            throttle.release()
            throttle.drop()
            self._sched.slot_freed(model.model)
            if isinstance(exc, SyncRefused):
                return _refused(exc, resource)
            if isinstance(exc, httpx.HTTPError):
                return _unreachable(exc)
            raise

        log.info("sync held", extra={"request_id": hold.id, "model": model.model})
        call = _Call(self, model, hold, body, units_out, stream)
        task = asyncio.create_task(call.run())
        self._calls.add(task)
        task.add_done_callback(lambda done: self._calls.discard(done))
        await call.committed.wait()
        if not call.delivered:
            return error(502, "the upstream failed before answering", type_="server_error",
                         code="upstream_failed")
        if stream:
            return StreamReply(call.relay())
        return Reply(200, call.completion)

    async def _payment_required(self, model: ModelConfig, model_id: int, units_in: int,
                                units_out: int, resource: str) -> Reply:
        """No header: the hold door's ``402``, asked before any slot is taken; any
        other refusal relayed as on a paid call."""
        try:
            hold = await self._node.sync_hold(model_id, units_in, units_out, None)
        except SyncRefused as exc:
            return _refused(exc, resource)
        except httpx.HTTPError as exc:
            return _unreachable(exc)
        # A hold without payment cannot be served: released by a zero charge.
        rate = model.sync
        try:
            await self._node.sync_charge(hold.id, prompt_tok=0, cached_tok=0, completion_tok=0,
                                         rate_in_cached=rate.rate_in_cached)
        except (SyncRefused, httpx.HTTPError) as exc:
            log.error("sync hold without payment not released (%s); left to expire",
                      type(exc).__name__, extra={"request_id": hold.id})
        return _out_of_contract(f"hold {hold.id} taken without payment")

    # -- attestation ----------------------------------------------------------

    def _remember(self, completion_id: str, model: str) -> None:
        """A served completion of an ``attestation`` backend, for :meth:`signature`."""
        now = self._clock()
        self._served.pop(completion_id, None)
        self._served[completion_id] = (model, now + SERVED_TTL_S)
        while self._served and (len(self._served) > SERVED_CAP
                                or next(iter(self._served.values()))[1] <= now):
            self._served.popitem(last=False)

    async def attestation_report(self, model: str | None, nonce: str | None) -> Reply | Passthrough:
        """``GET /v1/attestation/report``: the host's report for ``model``, bound to ``nonce``."""
        if not model:
            return _invalid("'model' is required", param="model")
        if nonce is None or not _NONCE.fullmatch(nonce):
            return _invalid("'nonce' must be 64 lowercase hex characters", param="nonce")
        served = self._models.get(model)
        if served is None or not served.backend_for(SYNC).attestation:
            return _invalid("this endpoint serves no attested model of that name", param="model",
                            code="no_attestation", status=404)
        return await self._upstream(model, "/attestation/report", {"nonce": nonce}, not_found=None)

    async def signature(self, completion_id: str) -> Reply | Passthrough:
        """``GET /v1/signature/{id}``: the host's signature over a completion served here."""
        entry = self._served.get(completion_id)
        unknown = _invalid("no completion with this id was served here, or not yet signed; "
                           "retry shortly", param="id", code="unknown_completion", status=404)
        if entry is None or entry[1] <= self._clock():
            return unknown
        return await self._upstream(entry[0], f"/signature/{completion_id}", None,
                                    not_found=unknown)

    async def _upstream(self, model: str, path: str, query: dict | None, *,
                        not_found: Reply | None) -> Reply | Passthrough:
        failed = error(502, "the upstream failed to answer", type_="server_error",
                       code="upstream_failed")
        if self._reads >= ATTESTATION_READS:
            return error(429, "too many attestation reads in flight; retry later",
                         type_="rate_limit_error", code="busy", headers={"Retry-After": "1"})
        # Counted before the first await, so the limit cannot be overrun.
        self._reads += 1
        try:
            resp = await self._drivers[model].attestation_get(path, query)
        except httpx.HTTPError:
            return failed
        finally:
            self._reads -= 1
        if resp.status_code == 200:
            return Passthrough(resp.content)
        if resp.status_code == 404 and not_found is not None:
            return not_found
        return failed

    async def join(self) -> None:
        """Wait for every call in flight to finish and charge."""
        while self._calls:
            await asyncio.wait(list(self._calls))
            # The done callback that discards a task runs on a later tick.
            self._calls = {t for t in self._calls if not t.done()}


class _Call:
    """One held call: the upstream attempts, the relay to the caller, the charge."""

    def __init__(self, service: SyncService, model: ModelConfig, hold: SyncHold, body: dict,
                 units_out: int, stream: bool) -> None:
        self._svc = service
        self._model = model
        self._hold = hold
        self._body = body
        self._units_out = units_out
        self._stream = stream
        self._queue: asyncio.Queue[bytes | None] = asyncio.Queue()
        self._attached = True
        #: Set once the caller can be answered: the first event of a streamed
        #: call, or the end of the upstream.
        self.committed = asyncio.Event()
        #: Whether anything reached (or was readied for) the caller.
        self.delivered = False
        self.completion: dict = {}

    def _emit(self, event: bytes) -> None:
        if self._attached:
            self._queue.put_nowait(event)
        if not self.delivered:
            self.delivered = True
            self.committed.set()

    async def relay(self) -> AsyncIterator[bytes]:
        """The caller's stream. Leaving it early only detaches: the upstream is
        drained and the call charged regardless."""
        try:
            while (event := await self._queue.get()) is not None:
                yield event
        finally:
            self._attached = False

    async def run(self) -> None:
        """Run the upstream, retrying only while nothing has reached the caller,
        then charge. The in-flight slot of the first attempt was taken by
        :meth:`SyncService.complete`; a retry takes its own or gives up."""
        name = self._model.model
        sched = self._svc._sched
        throttle, _breaker, policy = sched.limits(name)
        driver = self._svc._drivers[name]
        acquired = True
        last: ChatStream | None = None
        failure: BackendError | None = None
        try:
            for attempt in range(policy.attempts):
                if not acquired:
                    if throttle.wait_s() > 0 or throttle.startable() <= 0:
                        break      # the slot went to another call during the backoff
                    throttle.acquire()
                    acquired = True
                last = driver.chat_stream(
                    self._body, units_out=self._units_out,
                    call={"id": self._hold.id, "owner": self._hold.owner},
                    timeout_s=policy.timeout_s)
                try:
                    async with asyncio.timeout(self._budget()):
                        async for event in last.events():
                            if self._stream:
                                self._emit(event)
                    failure = None
                    break
                except TimeoutError:
                    failure = BackendError("the call ran past its hold")
                    break
                except BackendError as exc:
                    failure = exc
                    if self.delivered or not exc.retryable:
                        break
                    if attempt == policy.attempts - 1:
                        failure = BackendExhausted(f"gave up after {policy.attempts} attempt(s): {exc}")
                        break
                    throttle.release()
                    acquired = False
                    sched.slot_freed(name)
                    log.info("sync upstream retry", extra={"request_id": self._hold.id, "model": name})
                    await self._svc._sleep(retry_delay(attempt, policy, exc.retry_after_s))
        finally:
            if acquired:
                throttle.release()
            throttle.drop()
            sched.slot_freed(name)
            await self._finish(last, failure)

    def _budget(self) -> float:
        """Seconds the upstream may run: up to the hold's expiry less the charge's margin."""
        return max(1.0, self._hold.expires_at - self._svc._clock() - CHARGE_MARGIN_S)

    async def _finish(self, last: ChatStream | None, failure: BackendError | None) -> None:
        name = self._model.model
        sched = self._svc._sched
        if failure is None and last is not None:
            sched.backend_succeeded(name)
            if not self._stream:
                self.completion = last.completion()
                self.delivered = True
            elif last.id and self._model.backend_for(SYNC).attestation:
                self._svc._remember(last.id, name)
        elif failure is not None:
            log.warning("sync upstream failed: %s", failure,
                        extra={"request_id": self._hold.id, "model": name})
            if self._stream and self.delivered:
                self._emit(UPSTREAM_FAILED_EVENT)
            await sched.backend_failed(name, failure)
        self._queue.put_nowait(None)
        self.committed.set()
        await self._charge(last.usage if last is not None else None)

    async def _charge(self, usage: dict | None) -> None:
        """Report the usage, retrying a transport fault; a hold that cannot be
        charged is logged and left to expire at the coordinator."""
        hold_id = self._hold.id
        prompt, cached, completion = _usage_counts(usage)
        if usage is None:
            log.warning("sync call ended without a usage block; charging zeros",
                        extra={"request_id": hold_id, "model": self._model.model})
        rate = self._model.sync
        for attempt in range(CHARGE_ATTEMPTS):
            try:
                await self._svc._node.sync_charge(
                    hold_id, prompt_tok=prompt, cached_tok=cached, completion_tok=completion,
                    rate_in_cached=rate.rate_in_cached if rate is not None else None)
                log.info("sync charged (prompt %d, cached %d, completion %d)",
                         prompt, cached, completion,
                         extra={"request_id": hold_id, "model": self._model.model})
                return
            except SyncRefused as exc:
                if exc.status != 429:
                    log.error("sync charge refused (HTTP %s, %s); the hold is left to expire",
                              exc.status, exc.code, extra={"request_id": hold_id})
                    return
                reason = "HTTP 429"
            except httpx.HTTPError as exc:
                reason = type(exc).__name__
            if attempt == CHARGE_ATTEMPTS - 1:
                break
            delay = min(CHARGE_RETRY_S * 2 ** attempt, CHARGE_RETRY_MAX_S)
            log.warning("sync charge not delivered (%s); retrying in %.0fs", reason, delay,
                        extra={"request_id": hold_id})
            await self._svc._sleep(delay)
        log.error("sync charge not delivered after %d attempts; the hold is left to expire",
                  CHARGE_ATTEMPTS, extra={"request_id": hold_id})
