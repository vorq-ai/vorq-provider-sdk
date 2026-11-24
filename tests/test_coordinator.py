"""CoordinatorClient: the cached sign-in header and the provider id read."""

from __future__ import annotations

import base64
import json

import httpx
import pytest
from eth_account import Account
from eth_account.messages import encode_defunct

from vorqd._crypto import WalletSigner
from vorqd.coordinator import CoordinatorClient
from vorqd.errors import ConfigError, NotRegisteredError
from vorqd.siwx import sign_in_message

API = "http://coordinator.railway.internal:8402"
CHAIN_ID = 8453


class Fake:
    """Routed handler standing in for ``/evm/chain`` and ``/evm/providers``."""

    def __init__(self, now: float = 1_764_000_000.0, provider_id: int | None = 42):
        self.now = now
        self.provider_id = provider_id
        self.chain_reads = 0
        self.operator_reads: list[str] = []

    def clock(self) -> float:
        return self.now

    def handler(self, req: httpx.Request) -> httpx.Response:
        path = req.url.path
        if path == "/evm/chain":
            self.chain_reads += 1
            return httpx.Response(200, json={"chain_id": CHAIN_ID})
        if path == "/evm/providers":
            assert "sign-in-with-x" not in req.headers  # a public read
            self.operator_reads.append(req.url.params["operator"])
            rows = [] if self.provider_id is None else [{"provider_id": self.provider_id}]
            return httpx.Response(200, json={"providers": rows, "as_of_block": "9"})
        return httpx.Response(404, json={"error": {"message": "no route", "type": "not_found"}})


def make_client(fake: Fake, signer: WalletSigner | None = None) -> CoordinatorClient:
    ac = httpx.AsyncClient(transport=httpx.MockTransport(fake.handler))
    return CoordinatorClient(ac, API, signer or WalletSigner.generate(), clock=fake.clock)


def decode(header: str) -> dict:
    return json.loads(base64.b64decode(header))


async def test_the_header_signs_the_api_host_for_five_minutes():
    fake = Fake()
    signer = WalletSigner.generate()
    fields = decode(await make_client(fake, signer).header())
    assert fields["domain"] == "coordinator.railway.internal:8402"
    assert fields["uri"] == API
    assert fields["chainId"] == f"eip155:{CHAIN_ID}"
    assert fields["address"] == signer.address
    assert (fields["version"], fields["type"]) == ("1", "eip191")
    assert fields["issuedAt"] == "2025-11-24T16:00:00.000Z"
    assert fields["expirationTime"] == "2025-11-24T16:05:00.000Z"
    assert len(fields["nonce"]) >= 8 and fields["nonce"].isalnum()
    assert "statement" not in fields
    recovered = Account.recover_message(encode_defunct(text=sign_in_message(fields)),
                                        signature=fields["signature"])
    assert recovered == signer.address


async def test_the_header_is_cached_until_a_minute_before_expiry():
    fake = Fake()
    cc = make_client(fake)
    first = await cc.header()
    fake.now += 239
    assert await cc.header() == first
    fake.now += 1  # 240 s in: inside the 60 s margin
    second = await cc.header()
    assert second != first
    assert decode(second)["issuedAt"] == "2025-11-24T16:04:00.000Z"
    assert fake.chain_reads == 1  # the chain id is read once


async def test_invalidate_forces_a_fresh_header():
    fake = Fake()
    cc = make_client(fake)
    first = await cc.header()
    cc.invalidate()
    cc.invalidate()  # idempotent
    assert await cc.header() != first


async def test_the_provider_id_is_read_by_operator_address():
    fake = Fake(provider_id=7)
    signer = WalletSigner.generate()
    cc = make_client(fake, signer)
    assert cc.provider_id is None  # nothing before the read
    assert await cc.load_provider_id() == 7
    assert cc.provider_id == 7
    assert fake.operator_reads == [signer.address]


async def test_an_unlisted_operator_is_not_registered():
    fake = Fake(provider_id=None)
    cc = make_client(fake)
    with pytest.raises(NotRegisteredError, match="not a registered provider"):
        await cc.load_provider_id()
    assert cc.provider_id is None
    fake.provider_id = 3  # indexed on a later read
    assert await cc.load_provider_id() == 3


def test_a_single_label_host_is_refused_at_construction():
    with pytest.raises(ConfigError, match="cannot be signed in"):
        CoordinatorClient(httpx.AsyncClient(), "http://coordinator:8402", WalletSigner.generate())


async def test_job_bytes_are_not_a_coordinator_concern():
    # Task bytes are content-addressed and fetched from the public blob surface,
    # verified against the job's own commitment — the sign-in plays no part. A
    # result, media included, is sealed to the client's key and rides the settle
    # call, so there is no file surface to upload to or read back from either.
    for gone in ("download_input", "download_file", "upload_result"):
        assert not hasattr(CoordinatorClient, gone)
