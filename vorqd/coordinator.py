"""The coordinator seam: the sign-in header and this wallet's provider id.

No job bytes come through here in either direction. Task bytes are
content-addressed and fetched from the untrusted blob surface
(:mod:`vorqd.blob`), where the job's own commitment, not a sign-in, is what
makes them trustworthy; results — text and media alike — are sealed to the
client's key and ride the settle call itself.

The gated doors read the x402 ``SIGN-IN-WITH-X`` header (CAIP-122), which this
client signs locally and caches: there is no handshake and the coordinator
keeps nothing. A header lives five minutes and is re-signed a minute before it
expires. :class:`~vorqd.node.NodeClient` shares this one client and attaches
the header to the doors the node gates.

The provider id is read once, at startup, from the public provider directory by
operator address. The poll resolves the caller from the header on every request,
so the id is never sent; the daemon needs it only to recognise its own claims
and designated bids and to sign its ask snapshots.
"""

from __future__ import annotations

import asyncio
import secrets
import time

import httpx

from ._crypto import Signer
from .errors import NotRegisteredError
from .siwx import origin_of, sign_in_header


class CoordinatorClient:
    def __init__(
        self,
        client: httpx.AsyncClient,
        api_url: str,
        signer: Signer,
        *,
        clock=time.time,
        ttl_s: int = 300,
        refresh_margin_s: float = 60,
    ) -> None:
        self._client = client
        self._api_url = api_url.rstrip("/")
        self._domain, self._uri = origin_of(self._api_url)
        self._signer = signer
        self._clock = clock
        self._ttl = ttl_s
        self._refresh_margin = refresh_margin_s
        self._header: str | None = None
        self._expires_at: float = 0
        self._chain_id: int | None = None
        self._provider_id: int | None = None
        self._lock = asyncio.Lock()

    @property
    def address(self) -> str:
        return self._signer.address

    @property
    def provider_id(self) -> int | None:
        """This wallet's provider id; ``None`` until :meth:`load_provider_id` succeeds."""
        return self._provider_id

    async def load_provider_id(self) -> int:
        """Read this wallet's provider id from ``GET /evm/providers?operator=…``.

        Raises :class:`NotRegisteredError` when no provider has this operator.
        The directory is the coordinator's projection of the chain, so a
        registration only seconds old may not be listed yet.
        """
        resp = await self._client.get(
            f"{self._api_url}/evm/providers", params={"operator": self._signer.address}
        )
        resp.raise_for_status()
        providers = resp.json()["providers"]
        if not providers:
            raise NotRegisteredError(
                f"operator {self._signer.address} is not a registered provider on the coordinator "
                f"at {self._api_url} (a registration in the last few blocks may not be indexed yet)"
            )
        self._provider_id = int(providers[0]["provider_id"])
        return self._provider_id

    async def header(self) -> str:
        """The ``SIGN-IN-WITH-X`` value, re-signed when it is within the margin of expiry."""
        async with self._lock:
            now = self._clock()
            if self._header is not None and now < self._expires_at - self._refresh_margin:
                return self._header
            chain_id = await self._read_chain_id()
            issued_ms = int(now * 1000)
            self._header = sign_in_header(
                self._signer, domain=self._domain, uri=self._uri, chain_id=chain_id,
                issued_at_ms=issued_ms, ttl_s=self._ttl, nonce=secrets.token_hex(8),
            )
            self._expires_at = issued_ms / 1000 + self._ttl
            return self._header

    def invalidate(self) -> None:
        """Drop the cached header so the next :meth:`header` call re-signs.

        Called on a ``401``: a clock step or a coordinator restarted with other
        rules can refuse a header before its stated expiry. Idempotent.
        """
        self._header = None
        self._expires_at = 0

    async def _read_chain_id(self) -> int:
        if self._chain_id is None:
            resp = await self._client.get(f"{self._api_url}/evm/chain")
            resp.raise_for_status()
            self._chain_id = int(resp.json()["chain_id"])
        return self._chain_id
