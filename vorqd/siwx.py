"""The x402 Sign-In-With-X header (CAIP-122, EIP-4361 text for ``eip155``).

Every gated door reads one header, ``SIGN-IN-WITH-X: base64(JSON)``, and the
coordinator verifies it on every request — there is no handshake and nothing is
stored. The header carries the fields; the signed text is the EIP-4361 message
the coordinator rebuilds from them, so this module must spell that text byte
for byte as the coordinator does (``tests/vectors/siwx-v1.json`` pins it).

The coordinator refuses a header whose lifetime exceeds an hour, whose
``domain`` is not one it signs in, or whose ``uri`` host is not ``domain``.
"""

from __future__ import annotations

import base64
import json
import re
from datetime import datetime, timezone
from urllib.parse import urlsplit

from ._crypto import Signer
from .errors import ConfigError

#: The header's name on the wire.
SIWX_HEADER = "SIGN-IN-WITH-X"

#: The coordinator's ceiling on ``expirationTime − issuedAt``, seconds.
MAX_LIFETIME_S = 3600

#: The header's JSON keys, in the order they are written; ``statement`` only when present.
KEY_ORDER = ("domain", "address", "uri", "version", "chainId", "type", "nonce",
             "issuedAt", "expirationTime", "statement", "signature")

# The authorities EIP-4361 can name (viem's own rules): a dotted host name, an
# IPv4 address, or localhost, each with an optional port. A single-label host
# such as `coordinator` is none of them, and the coordinator would refuse it.
_DOMAIN = re.compile(r"^([a-zA-Z0-9]([a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?\.)+[a-zA-Z]{2,}(:[0-9]{1,5})?$")
_IPV4 = re.compile(
    r"^(25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\.(25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\."
    r"(25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\.(25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)(:[0-9]{1,5})?$"
)
_LOCALHOST = re.compile(r"^localhost(:[0-9]{1,5})?$")
_DEFAULT_PORT = {"http": 80, "https": 443}


def origin_of(api_url: str) -> tuple[str, str]:
    """``(domain, uri)`` for a sign-in to the coordinator at ``api_url``.

    ``domain`` is the host and any non-default port, spelled as the coordinator's
    ``new URL(uri).host`` spells it; ``uri`` is the scheme and that authority.
    A host EIP-4361 cannot name is a :class:`ConfigError`, raised before any
    request rather than answered with a ``401`` on every one.
    """
    parts = urlsplit(api_url)
    if parts.scheme not in _DEFAULT_PORT or not parts.hostname:
        raise ConfigError(f"provider.api_url must be an http(s) URL, got {api_url!r}")
    port = parts.port
    domain = parts.hostname if port in (None, _DEFAULT_PORT[parts.scheme]) else f"{parts.hostname}:{port}"
    if not (_DOMAIN.match(domain) or _IPV4.match(domain) or _LOCALHOST.match(domain)):
        raise ConfigError(
            f"provider.api_url host {domain!r} cannot be signed in to: Sign-In-With-X needs a "
            "dotted host name, an IPv4 address or localhost"
        )
    return domain, f"{parts.scheme}://{domain}"


def iso_ms(epoch_ms: int) -> str:
    """``YYYY-MM-DDTHH:mm:ss.sssZ`` — JavaScript's ``toISOString``, the only spelling the coordinator accepts."""
    at = datetime.fromtimestamp(epoch_ms // 1000, tz=timezone.utc)
    return f"{at.strftime('%Y-%m-%dT%H:%M:%S')}.{epoch_ms % 1000:03d}Z"


def sign_in_message(fields: dict[str, str]) -> str:
    """The EIP-4361 text the header's fields describe, as the coordinator rebuilds it."""
    chain_id = fields["chainId"].removeprefix("eip155:")
    statement = f"{fields['statement']}\n" if fields.get("statement") else ""
    return (
        f"{fields['domain']} wants you to sign in with your Ethereum account:\n"
        f"{fields['address']}\n\n{statement}\n"
        f"URI: {fields['uri']}\n"
        f"Version: {fields['version']}\n"
        f"Chain ID: {chain_id}\n"
        f"Nonce: {fields['nonce']}\n"
        f"Issued At: {fields['issuedAt']}\n"
        f"Expiration Time: {fields['expirationTime']}"
    )


def encode_header(fields: dict[str, str]) -> str:
    """base64 of the compact JSON, keys in :data:`KEY_ORDER`."""
    ordered = {k: fields[k] for k in KEY_ORDER if k in fields}
    return base64.b64encode(json.dumps(ordered, separators=(",", ":")).encode()).decode()


def sign_in_header(
    signer: Signer,
    *,
    domain: str,
    uri: str,
    chain_id: int,
    issued_at_ms: int,
    ttl_s: int,
    nonce: str,
) -> str:
    """A signed ``SIGN-IN-WITH-X`` value valid for ``ttl_s`` seconds from ``issued_at_ms``.

    ``nonce`` is at least 8 letters or digits; the coordinator keeps no nonce
    store, so any fresh value serves.
    """
    if not 0 < ttl_s <= MAX_LIFETIME_S:
        raise ValueError(f"a sign-in lives 1..{MAX_LIFETIME_S} s, got {ttl_s}")
    fields = {
        "domain": domain,
        "address": signer.address,
        "uri": uri,
        "version": "1",
        "chainId": f"eip155:{int(chain_id)}",
        "type": "eip191",
        "nonce": nonce,
        "issuedAt": iso_ms(issued_at_ms),
        "expirationTime": iso_ms(issued_at_ms + ttl_s * 1000),
    }
    fields["signature"] = signer.sign_message(sign_in_message(fields))
    return encode_header(fields)
