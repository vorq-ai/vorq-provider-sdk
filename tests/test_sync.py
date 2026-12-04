"""The sync tier: hold → stream → charge, and what callers are answered."""

from __future__ import annotations

import asyncio
import base64
import json
import logging

import httpx
import pytest

from vorqd.backend import BackendDriver
from vorqd.config import BackendConfig, ModelConfig, ProviderConfig, SlaRate, SyncConfig, VorqdConfig
from vorqd.errors import SyncRefused
from vorqd.limits import Breaker, RetryPolicy, Throttle
from vorqd.node import ModelResolver, SyncHold
from vorqd.serve import build_app
from vorqd.sync import (ATTESTATION_READS, DEFAULT_MAX_TOKENS, PAYMENT_REQUIRED_HEADER,
                        SERVED_CAP, SERVED_TTL_S, UNPAID_PROBES, UPSTREAM_FAILED_EVENT,
                        Passthrough, StreamReply, SyncService)

from .test_backend import _sse

MODEL = "org/chat:fp8"
PLAIN = "org/plain:fp8"
OWNER = "0x" + "ab" * 20
HOST = "acme.vorq.co"
RESOURCE = f"https://{HOST}/v1/chat/completions"
PAYMENT = "eyJ4NDAyVmVyc2lvbiI6Mn0="
ACCEPTS = [{"scheme": "vorq-balance", "network": "eip155:8453", "amount": "500000",
            "asset": "0x" + "04" * 20, "payTo": "0x" + "01" * 20, "maxTimeoutSeconds": 300,
            "extra": {"name": "VORQ Jobs", "version": "2", "provider": 1, "consentSecs": 259200}}]

CHUNKS = (
    {"id": "c1", "object": "chat.completion.chunk", "created": 5, "model": "rt",
     "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}]},
    {"id": "c1", "choices": [{"index": 0, "delta": {"content": "Paris"}}]},
    {"id": "c1", "choices": [{"index": 0, "delta": {"tool_calls": [
        {"index": 0, "id": "call_1", "type": "function",
         "function": {"name": "lookup", "arguments": "{\"q\":1}"}}]}, "finish_reason": "tool_calls"}]},
    {"id": "c1", "choices": [], "usage": {"prompt_tokens": 40, "completion_tokens": 9,
                                          "prompt_tokens_details": {"cached_tokens": 50}}},
    "[DONE]",
)
SECRET = "the-secret-prompt-text"


def _402(code: str, message: str, **extra) -> SyncRefused:
    """The hold door's ``402``: the error envelope plus ``accepts``."""
    return SyncRefused(402, {"error": {"type": "invalid_request_error", "code": code,
                                       "message": message, "param": "payment"},
                             "accepts": ACCEPTS, **extra})


def _body(**extra) -> bytes:
    return json.dumps({"model": MODEL, "messages": [{"role": "user", "content": SECRET}],
                       **extra}).encode()


class FakeNode:
    """The two sync doors, recorded. ``hold_error`` / ``charge_errors`` script refusals;
    a hold without payment is the door's ``payment_required`` unless ``bare_error`` says otherwise."""

    def __init__(self):
        self.models = ModelResolver({MODEL: 21, PLAIN: 22}, {21: MODEL, 22: PLAIN},
                                    {MODEL: {}, PLAIN: {3600: "1h"}}, {MODEL: True, PLAIN: True})
        self.holds: list[tuple] = []
        self.charges: list[tuple] = []
        self.hold_error: Exception | None = None
        self.bare_error: Exception | None = _402("payment_required", "PAYMENT-SIGNATURE header is required")
        self.charge_errors: list[Exception] = []
        self.gate: asyncio.Event | None = None     # set: a hold waits for it

    async def sync_hold(self, model_id, units_in, units_out, payment):
        self.holds.append((payment, model_id, units_in, units_out))
        if self.gate is not None:
            await self.gate.wait()
        if payment is None and self.bare_error is not None:
            raise self.bare_error
        if self.hold_error is not None:
            raise self.hold_error
        return SyncHold(id="hold-1", owner=OWNER, lock="0.5", expires_at=10_000)

    async def sync_charge(self, hold_id, **usage):
        self.charges.append((hold_id, usage))
        if self.charge_errors:
            raise self.charge_errors.pop(0)
        return {"id": hold_id, "charge": "0.01", "fee": "0.0001", "released": "0.49"}


class FakeSched:
    """The scheduler's share: one model's throttle, breaker and retry policy."""

    def __init__(self, *, concurrency=None, retries=0):
        self.throttle = Throttle(concurrency=concurrency)
        self.breaker = Breaker(trip_after=3)
        self.policy = RetryPolicy(attempts=retries + 1, backoff_s=1.0, backoff_max_s=1.0)
        self.outcomes: list = []

    def limits(self, name):
        return self.throttle, self.breaker, self.policy

    def backend_succeeded(self, name):
        self.outcomes.append("ok")

    async def backend_failed(self, name, exc):
        self.outcomes.append(type(exc).__name__)

    def slot_freed(self, name):
        pass


def _config():
    backend = BackendConfig(preset="openai-chat", stream=True,
                            params={"base_url": "http://up/v1", "model": "rt", "api_key": "k"})
    sync_model = ModelConfig(model=MODEL, backend=backend, slas={
        "sync": SlaRate(rate_in="0.3", rate_out="0.9", rate_in_cached="0.1")})
    plain = ModelConfig(model=PLAIN, backend=backend, slas={"1h": SlaRate(rate_in="0.2", rate_out="0.6")})
    return VorqdConfig(provider=ProviderConfig(wallet_key=None, api_url="http://x", capacity=1,
                                               box_key="aa" * 32,
                                               sync=SyncConfig(port=0, url=f"https://{HOST}")),
                       models=[sync_model, plain])


def _upstream(responses, seen):
    """A backend answering each attempt from ``responses`` in turn."""
    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(json.loads(req.content))
        status, content = responses[min(len(seen) - 1, len(responses) - 1)]
        return httpx.Response(status, headers={"content-type": "text/event-stream"}, content=content)
    return handler


async def no_sleep(_s):
    return None


def _service(responses=((200, _sse(*CHUNKS)),), *, node=None, sched=None):
    seen: list = []
    config = _config()
    driver = BackendDriver.from_config(httpx.AsyncClient(transport=httpx.MockTransport(
        _upstream(list(responses), seen))), config.models[0].backend)
    node = node or FakeNode()
    sched = sched or FakeSched()
    svc = SyncService(config, node, sched, {MODEL: driver}, sleep=no_sleep, clock=lambda: 1000.0)
    return svc, node, sched, seen


async def _call(svc, raw=None, payment=PAYMENT):
    return await svc.complete(_body() if raw is None else raw, payment=payment, resource=RESOURCE)


def _required(reply) -> dict:
    assert reply.status == 402 and reply.headers["Cache-Control"] == "no-store"
    return json.loads(base64.b64decode(reply.headers[PAYMENT_REQUIRED_HEADER]))


async def _drain(reply):
    assert isinstance(reply, StreamReply)
    return b"".join([e async for e in reply.events])


# --- the hold ------------------------------------------------------------------


async def test_the_hold_carries_the_callers_header_verbatim_and_both_ceilings():
    svc, node, _, seen = _service()
    raw = json.dumps({"model": MODEL, "max_completion_tokens": 77, "messages": [
        {"role": "user", "content": [{"type": "text", "text": "a"},
                                     {"type": "image_url", "image_url": {"url": "data:,x"}}]}]}).encode()
    await _call(svc, raw)
    await svc.join()

    assert node.holds == [(PAYMENT, 21, len(raw) + 32768, 77)]
    assert seen[0]["max_tokens"] == 77 and "max_completion_tokens" not in seen[0]


async def test_an_uncapped_call_is_held_and_capped_at_the_default():
    svc, node, _, seen = _service()
    await _call(svc)
    await svc.join()
    assert node.holds[0][3] == DEFAULT_MAX_TOKENS == 4096
    assert seen[0]["max_tokens"] == 4096


@pytest.mark.parametrize("raw, status, param", [
    (json.dumps({"model": "nope", "messages": [{"role": "user", "content": "x"}]}), 404, "model"),
    (json.dumps({"model": PLAIN, "messages": [{"role": "user", "content": "x"}]}), 404, "model"),
    (json.dumps({"model": MODEL, "messages": []}), 400, "messages"),
    (json.dumps({"model": MODEL, "messages": [{"role": "user", "content": [
        {"type": "input_audio", "input_audio": {"data": "x"}}]}]}), 400, "messages"),
    (json.dumps({"model": MODEL, "max_tokens": 0, "messages": [{"role": "user", "content": "x"}]}),
     400, "max_tokens"),
    (json.dumps({"model": MODEL, "stream": "yes", "messages": [{"role": "user", "content": "x"}]}),
     400, "stream"),
    ("not json", 400, None),
])
@pytest.mark.parametrize("payment", [PAYMENT, None])
async def test_a_request_refused_by_validation_asks_no_hold(raw, status, param, payment):
    svc, node, _, seen = _service()
    reply = await _call(svc, raw.encode(), payment=payment)
    assert reply.status == status and reply.body["error"]["param"] == param
    assert node.holds == [] and seen == []


async def test_a_model_at_its_concurrency_answers_429_and_takes_no_hold():
    sched = FakeSched(concurrency=1)
    sched.throttle.acquire()
    svc, node, _, _ = _service(sched=sched)
    reply = await _call(svc)
    assert reply.status == 429 and reply.body["error"]["code"] == "rate_limit_exceeded"
    assert node.holds == []


async def test_no_header_asks_the_hold_door_for_its_402_before_taking_a_slot():
    sched = FakeSched(concurrency=1)
    sched.throttle.acquire()       # the model is full: the 402 is answered all the same
    svc, node, _, seen = _service(sched=sched)
    reply = await _call(svc, payment=None)
    assert node.holds == [(None, 21, len(_body()), DEFAULT_MAX_TOKENS)]
    assert (sched.throttle.inflight, sched.throttle.held) == (1, 0) and seen == []
    assert reply.body == node.bare_error.body
    assert _required(reply) == {
        "x402Version": 2, "error": "PAYMENT-SIGNATURE header is required",
        "resource": {"url": RESOURCE, "description": "OpenAI-compatible chat completions",
                     "mimeType": "application/json"},
        "accepts": ACCEPTS}
    await svc.join()
    assert node.charges == []


async def test_no_header_and_a_hold_taken_is_a_502_and_the_hold_is_released(caplog):
    node = FakeNode()
    node.bare_error = None         # the door took a hold without payment
    svc, _, sched, seen = _service(node=node)
    with caplog.at_level(logging.ERROR, logger="vorqd"):
        reply = await _call(svc, payment=None)
    assert reply.status == 502 and reply.body["error"]["code"] == "coordinator_error"
    assert PAYMENT_REQUIRED_HEADER not in reply.headers
    assert node.charges == [("hold-1", {"prompt_tok": 0, "cached_tok": 0, "completion_tok": 0,
                                        "rate_in_cached": "0.1"})]
    assert "hold-1" in caplog.text
    assert seen == [] and sched.throttle.inflight == 0 and sched.throttle.held == 0


async def test_no_header_and_another_refusal_is_relayed_and_not_logged_as_an_error(caplog):
    overflow = {"error": {"message": "ceiling overflows", "type": "invalid_request_error",
                          "param": "units_out", "code": "cap_overflow"}}
    node = FakeNode()
    node.bare_error = SyncRefused(400, overflow)
    svc, _, sched, seen = _service(node=node)
    with caplog.at_level(logging.DEBUG, logger="vorqd"):
        reply = await _call(svc, _body(max_tokens=5_000_000_000), payment=None)
    assert (reply.status, reply.body) == (400, overflow)
    assert PAYMENT_REQUIRED_HEADER not in reply.headers
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert seen == [] and node.charges == [] and sched.throttle.inflight == 0


async def test_unpaid_probes_past_the_limit_answer_429_without_asking():
    node = FakeNode()
    node.gate = asyncio.Event()
    svc, _, _, _ = _service(node=node)
    probes = [asyncio.create_task(_call(svc, payment=None)) for _ in range(UNPAID_PROBES)]
    await asyncio.sleep(0)
    assert len(node.holds) == UNPAID_PROBES

    reply = await _call(svc, payment=None)
    assert reply.status == 429 and reply.body["error"] == {
        "message": "too many calls without payment; retry later", "type": "rate_limit_error",
        "param": None, "code": "rate_limit_exceeded"}
    assert reply.headers["Retry-After"] == "1" and len(node.holds) == UNPAID_PROBES

    node.gate.set()
    assert all(r.status == 402 for r in await asyncio.gather(*probes))
    node.gate = None
    assert (await _call(svc, payment=None)).status == 402


async def test_a_probe_that_fails_or_is_cancelled_frees_its_place():
    node = FakeNode()
    node.gate = asyncio.Event()
    svc, _, _, _ = _service(node=node)
    probes = [asyncio.create_task(_call(svc, payment=None)) for _ in range(UNPAID_PROBES)]
    await asyncio.sleep(0)
    assert (await _call(svc, payment=None)).status == 429

    probes[0].cancel()
    await asyncio.gather(probes[0], return_exceptions=True)
    node.gate, gate = None, node.gate
    assert (await _call(svc, payment=None)).status == 402

    node.bare_error = httpx.ConnectError("down")
    gate.set()
    assert all(r.status == 503 for r in await asyncio.gather(*probes[1:]))
    node.bare_error = _402("payment_required", "PAYMENT-SIGNATURE header is required")
    node.gate = asyncio.Event()     # every place is free again
    late = [asyncio.create_task(_call(svc, payment=None)) for _ in range(UNPAID_PROBES)]
    await asyncio.sleep(0)
    assert (await _call(svc, payment=None)).status == 429
    node.gate.set()
    assert all(r.status == 402 for r in await asyncio.gather(*late))


async def test_a_refused_payment_answers_402_with_the_coordinators_body():
    node = FakeNode()
    node.hold_error = _402("invalid_payment", "payment: nonce already used")
    svc, _, sched, seen = _service(node=node)
    reply = await _call(svc)
    assert reply.body == node.hold_error.body
    required = _required(reply)
    assert (required["error"], required["accepts"]) == ("payment: nonce already used", ACCEPTS)
    assert seen == [] and node.charges == []
    assert sched.throttle.inflight == 0 and sched.throttle.held == 0


async def test_a_hold_refused_for_funds_answers_402_with_the_topup_url():
    node = FakeNode()
    url = f"https://api.vorq.co/v1/deposits/x402/{OWNER}"
    node.hold_error = _402("insufficient_funds", "balance short", owner=OWNER, available="0.1",
                           lock="0.5", topup_url=url)
    svc, _, _, _ = _service(node=node)
    reply = await _call(svc)
    # The coordinator's answer, relayed whole: the SDKs read these fields from the body.
    assert reply.body == node.hold_error.body and reply.body["topup_url"] == url
    assert _required(reply)["accepts"] == ACCEPTS
    assert node.charges == []


async def test_a_402_without_accepts_is_a_502():
    node = FakeNode()
    node.hold_error = SyncRefused(402, {"error": {"code": "invalid_payment", "message": "no"}})
    svc, _, _, _ = _service(node=node)
    reply = await _call(svc)
    assert reply.status == 502 and PAYMENT_REQUIRED_HEADER not in reply.headers


async def test_other_hold_refusals_are_relayed_and_an_unreachable_coordinator_is_503():
    node = FakeNode()
    exiting = {"error": {"message": "exiting", "type": "state_conflict", "param": None,
                         "code": "owner_exiting"}}
    node.hold_error = SyncRefused(409, exiting)
    svc, _, _, _ = _service(node=node)
    reply = await _call(svc)
    assert (reply.status, reply.body) == (409, exiting)
    assert PAYMENT_REQUIRED_HEADER not in reply.headers

    node.hold_error = httpx.ConnectError("down")
    reply = await _call(svc)
    assert reply.status == 503 and node.charges == []


# --- stream and charge -------------------------------------------------------------


async def test_a_streamed_call_passes_the_upstream_through_and_charges_its_usage():
    svc, node, sched, seen = _service()
    reply = await _call(svc, _body(stream=True))
    assert await _drain(reply) == _sse(*CHUNKS)
    await svc.join()

    assert seen[0]["stream"] is True and seen[0]["stream_options"] == {"include_usage": True}
    # The cached count is held to the prompt count; the cached rate is the sync entry's.
    assert node.charges == [("hold-1", {"prompt_tok": 40, "cached_tok": 40, "completion_tok": 9,
                                         "rate_in_cached": "0.1"})]
    assert sched.outcomes == ["ok"]
    assert (sched.throttle.inflight, sched.throttle.held) == (0, 0)


async def test_a_non_stream_caller_gets_the_assembled_completion_with_tool_calls():
    svc, node, _, _ = _service()
    reply = await _call(svc, _body(stream=False))
    assert reply.status == 200
    message = reply.body["choices"][0]["message"]
    assert message["content"] == "Paris"
    assert message["tool_calls"] == [{"id": "call_1", "type": "function",
                                      "function": {"name": "lookup", "arguments": "{\"q\":1}"}}]
    assert reply.body["usage"]["completion_tokens"] == 9
    await svc.join()
    assert len(node.charges) == 1


async def test_a_caller_that_disconnects_is_still_billed():
    svc, node, _, _ = _service()
    reply = await _call(svc, _body(stream=True))
    events = reply.events
    first = await events.__anext__()
    assert first == _sse(CHUNKS[0])
    await events.aclose()      # the caller went away after one event
    await svc.join()
    assert node.charges[0][1]["completion_tok"] == 9


async def test_an_upstream_failure_without_usage_charges_zeros():
    svc, node, sched, _ = _service([(500, b"boom")])
    reply = await _call(svc, _body(stream=True))
    assert reply.status == 502 and reply.body["error"]["code"] == "upstream_failed"
    await svc.join()
    assert node.charges == [("hold-1", {"prompt_tok": 0, "cached_tok": 0, "completion_tok": 0,
                                        "rate_in_cached": "0.1"})]
    assert sched.outcomes == ["BackendExhausted"]


async def test_a_failure_before_the_first_byte_is_retried():
    svc, node, sched, seen = _service([(503, b""), (200, _sse(*CHUNKS))],
                                      sched=FakeSched(retries=1))
    reply = await _call(svc, _body(stream=True))
    assert await _drain(reply) == _sse(*CHUNKS)
    await svc.join()
    assert len(seen) == 2 and len(node.charges) == 1 and node.charges[0][1]["prompt_tok"] == 40


async def test_a_failure_after_the_first_byte_ends_the_stream_and_is_not_retried():
    cut = _sse(CHUNKS[0], CHUNKS[1], {"error": {"message": "worker died"}})
    svc, node, _, seen = _service([(200, cut), (200, _sse(*CHUNKS))], sched=FakeSched(retries=1))
    body = await _drain(await _call(svc, _body(stream=True)))
    await svc.join()
    assert body == _sse(CHUNKS[0], CHUNKS[1]) + UPSTREAM_FAILED_EVENT
    assert len(seen) == 1
    assert node.charges[0][1]["completion_tok"] == 0


async def test_a_charge_lost_in_transport_is_retried_and_a_refused_one_is_left_to_expire():
    node = FakeNode()
    node.charge_errors = [httpx.ReadTimeout("slow"), httpx.ConnectError("down")]
    svc, _, _, _ = _service(node=node)
    await _call(svc)
    await svc.join()
    assert len(node.charges) == 3

    node = FakeNode()
    node.charge_errors = [SyncRefused(409, {"error": {"code": "hold_expired"}})]
    svc, _, _, _ = _service(node=node)
    await _call(svc)
    await svc.join()
    assert len(node.charges) == 1


async def test_nothing_the_caller_sent_or_received_is_logged(caplog):
    svc, _, _, _ = _service()
    with caplog.at_level(logging.DEBUG, logger="vorqd"):
        await _drain(await _call(svc, _body(stream=True)))
        await svc.join()
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert caplog.records and SECRET not in text and "Paris" not in text and "lookup" not in text


# --- GET /v1/models -------------------------------------------------------------------


def test_the_listing_names_only_sync_models_with_their_rates():
    svc, _, _, _ = _service()
    listing = svc.models()
    assert listing["object"] == "list"
    (entry,) = listing["data"]
    assert (entry["id"], entry["object"], entry["model_id"]) == (MODEL, "model", 21)
    assert entry["pricing"] == {"rate_in": "0.3", "rate_in_cached": "0.1", "rate_out": "0.9"}


# --- the HTTP door -------------------------------------------------------------------


def _client(svc):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=build_app(svc, f"https://{HOST}")),
                             base_url=f"https://{HOST}")


async def test_a_cors_preflight_succeeds_for_any_origin_with_the_payment_header():
    svc, _, _, _ = _service()
    async with _client(svc) as client:
        resp = await client.options("/v1/chat/completions", headers={
            "Origin": "https://app.example", "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "payment-signature, content-type, authorization"})
    assert resp.status_code == 200
    assert resp.headers["access-control-allow-origin"] == "*"
    assert "payment-signature" in resp.headers["access-control-allow-headers"].lower()
    assert "access-control-allow-credentials" not in resp.headers


async def test_the_402_is_readable_cross_origin():
    svc, node, _, _ = _service()
    async with _client(svc) as client:
        resp = await client.post("/v1/chat/completions", content=_body(),
                                 headers={"Origin": "https://app.example"})
    assert resp.status_code == 402 and resp.json() == node.bare_error.body
    assert resp.headers["access-control-allow-origin"] == "*"
    exposed = [h.strip().lower() for h in resp.headers["access-control-expose-headers"].split(",")]
    assert "payment-required" in exposed
    decoded = json.loads(base64.b64decode(resp.headers["payment-required"]))
    assert decoded["resource"]["url"] == RESOURCE and decoded["accepts"] == ACCEPTS


async def test_the_door_streams_and_lists():
    svc, node, _, _ = _service()
    async with _client(svc) as client:
        resp = await client.post("/v1/chat/completions", content=_body(stream=True),
                                 headers={"PAYMENT-SIGNATURE": PAYMENT})
        listing = await client.get("/v1/models")
    await svc.join()
    assert resp.status_code == 200 and resp.headers["content-type"].startswith("text/event-stream")
    assert resp.content == _sse(*CHUNKS)
    assert [m["id"] for m in listing.json()["data"]] == [MODEL]
    assert node.holds[0][0] == PAYMENT


async def test_the_server_binds_starts_and_stops():
    from vorqd.serve import SyncServer

    svc, _, _, _ = _service()
    server = SyncServer(svc, 0, f"https://{HOST}", host="127.0.0.1")
    await server.start()
    try:
        async with httpx.AsyncClient() as client:
            resp = await client.get(f"http://127.0.0.1:{server.port}/v1/models")
            # Reached over plain HTTP behind the host's TLS: the resource names the public origin.
            unpaid = await client.post(f"http://127.0.0.1:{server.port}/v1/chat/completions",
                                       content=_body())
        assert resp.status_code == 200 and unpaid.status_code == 402
        required = json.loads(base64.b64decode(unpaid.headers["payment-required"]))
        assert required["resource"]["url"] == RESOURCE
    finally:
        await server.stop()
    await asyncio.sleep(0)


# --- attestation ------------------------------------------------------------------------

NONCE = "0f" * 32
REPORT = b'{"gateway_attestation": {"request_nonce": "x"},  "model_attestations": []}'
SIGNED = b'{"text": "a:b", "signature": "0x1", "signing_algo": "ecdsa"}'


class Host:
    """An ``attestation`` backend: the chat stream plus its two GET routes, recorded."""

    def __init__(self, chat=((200, _sse(*CHUNKS)),)):
        self.chat = list(chat)
        self.chats = 0
        self.gets: list[httpx.Request] = []
        self.answers: dict[str, tuple[int, bytes]] = {
            "/v1/attestation/report": (200, REPORT), "/v1/signature/c1": (200, SIGNED)}
        self.gate: asyncio.Event | None = None
        self.down = False

    async def __call__(self, req: httpx.Request) -> httpx.Response:
        if req.method == "POST":
            self.chats += 1
            status, content = self.chat[min(self.chats - 1, len(self.chat) - 1)]
            return httpx.Response(status, headers={"content-type": "text/event-stream"},
                                  content=content)
        self.gets.append(req)
        if self.gate is not None:
            await self.gate.wait()
        if self.down:
            raise httpx.ConnectError("down")
        status, content = self.answers.get(req.url.path, (404, b"{}"))
        return httpx.Response(status, content=content)


def _attested(host=None, *, sched=None):
    host = host or Host()
    now = [1000.0]
    config = _config()
    be = BackendConfig(preset="openai-chat", stream=True, attestation=True,
                       params={"base_url": "http://up/v1", "model": "rt", "api_key": "k"})
    config.models[0] = ModelConfig(model=MODEL, backend=be, slas=config.models[0].slas)
    driver = BackendDriver.from_config(
        httpx.AsyncClient(transport=httpx.MockTransport(host)), be)
    node = FakeNode()
    svc = SyncService(config, node, sched or FakeSched(), {MODEL: driver}, sleep=no_sleep,
                      clock=lambda: now[0])
    return svc, host, now


async def _served(svc):
    await _drain(await _call(svc, _body(stream=True)))
    await svc.join()


async def test_a_served_completion_signature_is_passed_through_from_the_host():
    svc, host, _ = _attested()
    await _served(svc)
    reply = await svc.signature("c1")
    assert isinstance(reply, Passthrough) and reply.content == SIGNED
    (req,) = host.gets
    assert str(req.url.copy_with(query=None)) == "http://up/v1/signature/c1"
    assert dict(req.url.params) == {"model": "rt", "signing_algo": "ecdsa"}
    assert req.headers["authorization"] == "Bearer k"


async def test_an_unknown_completion_is_404_and_asks_the_host_nothing():
    svc, host, _ = _attested()
    reply = await svc.signature("c-other")
    assert reply.status == 404 and reply.body["error"]["code"] == "unknown_completion"
    assert host.gets == []


async def test_a_served_completion_is_forgotten_after_ten_minutes():
    svc, host, now = _attested()
    await _served(svc)
    now[0] += SERVED_TTL_S - 1
    assert isinstance(await svc.signature("c1"), Passthrough)
    now[0] += 1
    assert (await svc.signature("c1")).status == 404 and len(host.gets) == 1


async def test_the_remembered_ids_are_capped_oldest_first():
    svc, _, _ = _attested()
    for i in range(SERVED_CAP + 1):
        svc._remember(f"id{i}", MODEL)
    assert len(svc._served) == SERVED_CAP and "id0" not in svc._served and "id1" in svc._served


@pytest.mark.parametrize("chat", [
    [(500, b"boom")],
    [(200, _sse(CHUNKS[0], CHUNKS[1], {"error": {"message": "worker died"}}))],
    [(200, _sse(CHUNKS[0], CHUNKS[1]))],                  # cut off: no finish, no [DONE]
])
async def test_a_failed_or_cut_off_stream_is_not_remembered(chat):
    svc, host, _ = _attested(Host(chat))
    await _call(svc, _body(stream=True))
    await svc.join()
    assert (await svc.signature("c1")).status == 404 and host.gets == []


async def test_a_completion_id_that_is_no_string_is_not_remembered_and_the_call_is_charged():
    chunks = [{**c, "id": {"x": 1}} if isinstance(c, dict) else c for c in CHUNKS]
    svc, _, _ = _attested(Host([(200, _sse(*chunks))]))
    await _drain(await _call(svc, _body(stream=True)))
    await svc.join()
    assert len(svc._node.charges) == 1 and not svc._served


async def test_signature_reads_share_the_in_flight_limit():
    host = Host()
    svc, _, _ = _attested(host)
    await _served(svc)
    host.gate = asyncio.Event()
    reads = [asyncio.create_task(svc.signature("c1")) for _ in range(ATTESTATION_READS)]
    await asyncio.sleep(0.01)
    for reply in (await svc.signature("c1"), await svc.attestation_report(MODEL, NONCE)):
        assert (reply.status, reply.body["error"]["code"]) == (429, "busy")
    assert len(host.gets) == ATTESTATION_READS

    host.gate.set()
    assert all(isinstance(r, Passthrough) for r in await asyncio.gather(*reads))
    assert isinstance(await svc.signature("c1"), Passthrough)


async def test_only_streamed_calls_to_an_attestation_backend_are_remembered():
    svc, _, _ = _attested()
    await _call(svc, _body(stream=False))
    await svc.join()
    assert (await svc.signature("c1")).status == 404

    plain, _, _, _ = _service()
    await _drain(await _call(plain, _body(stream=True)))
    await plain.join()
    assert (await plain.signature("c1")).status == 404


async def test_the_hosts_404_and_failures_on_a_signature():
    host = Host()
    svc, _, _ = _attested(host)
    await _served(svc)
    host.answers["/v1/signature/c1"] = (404, b"{}")
    assert (await svc.signature("c1")).body["error"]["code"] == "unknown_completion"
    host.answers["/v1/signature/c1"] = (500, b"{}")
    reply = await svc.signature("c1")
    assert reply.status == 502 and reply.body["error"]["code"] == "upstream_failed"
    host.down = True
    assert (await svc.signature("c1")).status == 502


async def test_the_report_is_passed_through_from_the_host():
    svc, host, _ = _attested()
    reply = await svc.attestation_report(MODEL, NONCE)
    assert isinstance(reply, Passthrough) and reply.content == REPORT
    (req,) = host.gets
    assert str(req.url.copy_with(query=None)) == "http://up/v1/attestation/report"
    assert dict(req.url.params) == {"nonce": NONCE, "model": "rt", "signing_algo": "ecdsa"}
    assert req.headers["authorization"] == "Bearer k"


@pytest.mark.parametrize("model, nonce, status, code", [
    (None, NONCE, 400, "invalid_request"),
    (MODEL, None, 400, "invalid_request"),
    (MODEL, NONCE[:-1], 400, "invalid_request"),
    (MODEL, NONCE.upper(), 400, "invalid_request"),
    (MODEL, "zz" * 32, 400, "invalid_request"),
    ("nope", NONCE, 404, "no_attestation"),
    (PLAIN, NONCE, 404, "no_attestation"),               # not on the sync tier
])
async def test_a_report_read_refused_asks_the_host_nothing(model, nonce, status, code):
    svc, host, _ = _attested()
    reply = await svc.attestation_report(model, nonce)
    assert (reply.status, reply.body["error"]["code"]) == (status, code)
    assert host.gets == []


async def test_a_backend_without_attestation_serves_no_report():
    svc, _, _, seen = _service()
    reply = await svc.attestation_report(MODEL, NONCE)
    assert (reply.status, reply.body["error"]["code"]) == (404, "no_attestation") and seen == []


async def test_a_report_the_host_fails_is_502():
    host = Host()
    host.answers["/v1/attestation/report"] = (503, b"busy")
    svc, _, _ = _attested(host)
    assert (await svc.attestation_report(MODEL, NONCE)).body["error"]["code"] == "upstream_failed"
    host.down = True
    assert (await svc.attestation_report(MODEL, NONCE)).status == 502


async def test_report_reads_past_the_limit_answer_429():
    host = Host()
    host.gate = asyncio.Event()
    svc, _, _ = _attested(host)
    reads = [asyncio.create_task(svc.attestation_report(MODEL, NONCE))
             for _ in range(ATTESTATION_READS)]
    await asyncio.sleep(0.01)
    reply = await svc.attestation_report(MODEL, NONCE)
    assert (reply.status, reply.body["error"]["code"]) == (429, "busy")
    assert reply.headers["Retry-After"] == "1" and len(host.gets) == ATTESTATION_READS

    host.gate.set()
    assert all(isinstance(r, Passthrough) for r in await asyncio.gather(*reads))
    assert isinstance(await svc.attestation_report(MODEL, NONCE), Passthrough)


async def test_the_door_serves_both_routes_cross_origin():
    svc, _, _ = _attested()
    await _served(svc)
    origin = {"Origin": "https://app.example"}
    async with _client(svc) as client:
        report = await client.get("/v1/attestation/report",
                                  params={"model": MODEL, "nonce": NONCE}, headers=origin)
        signed = await client.get("/v1/signature/c1", headers=origin)
        unknown = await client.get("/v1/signature/c2", headers=origin)
    assert (report.status_code, report.content) == (200, REPORT)
    assert report.headers["content-type"] == "application/json"
    assert (signed.status_code, signed.content) == (200, SIGNED)
    assert unknown.status_code == 404 and unknown.json()["error"]["code"] == "unknown_completion"
    assert all(r.headers["access-control-allow-origin"] == "*" for r in (report, signed, unknown))
