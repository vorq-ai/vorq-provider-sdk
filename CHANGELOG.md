# Changelog

All notable changes to `vorqd` are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [0.3.3] — 2026-12-04

### Added

- `attestation: true` on an `openai-chat` backend with `stream: true`: the host signs every
  completion and serves `/attestation/report` and `/signature/{id}` under `base_url`. A
  streamed sync call to it is relayed byte for byte through `data: [DONE]`, keep-alive
  comments included, so the caller's SHA-256 of the body is the signed response hash.
- Two sync endpoint routes for such backends, the host's JSON passed through unchanged:
  `GET /v1/attestation/report?model=&nonce=` (`400` `invalid_request`, `404`
  `no_attestation`) and `GET /v1/signature/{id}` for completions streamed here in the last
  10 minutes, kept in memory, at most 4096 (`404` `unknown_completion`). At most 8 such
  reads are in flight at once (`429` `busy`); a host that fails is `502` `upstream_failed`.

## [0.3.2] — 2026-12-03

A breaking release: it needs a coordinator that serves `POST /evm/poll`.

### Changed

- One poll per sweep: `POST /evm/poll` under the sign-in, carrying the global `free` and every
  served model's offer (`model_id`, `free`, `min_rate_out`, optional `min_rate_in`, floors as
  USD strings). It replaces the per-model `GET /evm/jobs?free=` poll and the per-sweep
  `GET /evm/providers/{id}` read: the answer carries the leased jobs and the granted
  `capacity`, which caps the next sweep's offer. The grant on record is also applied at
  startup. A failed poll logs `poll failed (…); will retry` once and claims nothing that sweep.
- The coordinator gets an HTTP client of its own that keeps idle connections for 45 s (httpx's
  default is 5 s, the poll interval); backends and the IPFS gateway keep the existing client.

### Removed

- `NodeClient.list_open_jobs`, including its unsigned public-book mode.

## [0.3.1] — 2026-12-03

### Added

- A container image per release: `ghcr.io/vorq-ai/vorq-provider-sdk:<version>`, built from the
  `Dockerfile` by the release run, which prints its digest.
- The sync tier: `slas: { sync: {rate_in, rate_in_cached, rate_out} }` on a model served
  through `preset: openai-chat` with `stream: true`, and `provider.sync: {port, url}`, required
  exactly when a model has one. The sync ask is published at `sla: 0` in the same signed
  snapshot; it floors no job, is never polled, and adds nothing to derived capacity or the
  `rate_limit` hold budget.
- An OpenAI-compatible endpoint on `provider.sync.port` (plain HTTP; TLS is the host's;
  `provider.sync.url` is its public origin, named in the `402`): `POST /v1/chat/completions` and `GET /v1/models`,
  open to any origin. A caller pays with the x402 v2 `PAYMENT-SIGNATURE` header (scheme
  `vorq-balance`), forwarded verbatim as `payment`; the coordinator alone builds and checks the
  requirement. A call without the header asks the coordinator before taking a model slot. Every
  `402` of the hold door (`payment_required`, `invalid_payment`, `insufficient_funds`) answers
  `402` with the coordinator's body and the x402 `PaymentRequired` in `PAYMENT-REQUIRED`.
  Each call is held at the coordinator (`POST /sync/holds`) for its
  ceilings — body bytes plus 32768 per image in, `max_tokens ?? max_completion_tokens ?? 4096`
  out, forced on the backend request — streamed through unmodified, and charged with the
  backend's usage (`POST /sync/holds/{id}/charge`). A disconnected caller is still billed; a backend
  failure without usage charges zero; over the backend's limits the endpoint answers `429`.
- Dependencies: `starlette` and `uvicorn`.

## [0.3.0] — not published; shipped in 0.3.1

A breaking release: it needs a coordinator that reads the Sign-In-With-X header.

### Changed

- The daemon signs in per request with the x402 Sign-In-With-X header
  (CAIP-122): `SIGN-IN-WITH-X: base64(JSON)` of an EIP-4361 message's fields
  and an EIP-191 signature by the operator wallet, with the host of
  `provider.api_url` as domain and URI. Headers live five minutes, are re-signed
  a minute before expiry, and once on a `401`. The nonce/session handshake and
  its token are gone.
- The provider id is read once at startup from
  `GET /evm/providers?operator=<wallet>`; startup waits while the wallet is not
  listed. A poll refused with `403 not_registered` raises `NotRegisteredError`
  and stops the daemon.
- `/healthz` reports healthy from the end of startup until shutdown begins. It
  reads local state only and makes no coordinator request.
- A `provider.api_url` whose host EIP-4361 cannot name (a single-label host such
  as `coordinator`) is refused at startup.
- Settle bills the backend's own usage. The `settle` op carries and signs
  `prompt_tok`, `cached_tok`, `completion_tok` and `rate_in_cached`
  (`Settle(bytes32 jobId,uint32 promptTok,uint32 cachedTok,uint32 completionTok,uint128 rateInCached,uint64 issuedAt)`).
  Presets read `usage.prompt_tokens` and `usage.prompt_tokens_details.cached_tokens`
  (Responses: `input_tokens`, `input_tokens_details.cached_tokens`); raw text
  results may map `prompt_tokens` and `cached_tokens`. Media settles its
  declared `units_in` as the prompt count.
- The pre-claim input check for text and embedding now refuses an order whose
  `units_in` (the request's canonical byte length) is below its payload size
  less 640 bytes of envelope slack (was 16 bytes a unit plus 4096).

### Fixed

- `sentry-sdk` is pinned below 3: 3.0 dropped `include_local_variables`, and a
  fresh install crashed at startup with `TypeError: Unknown option`.

### Added

- Per-window `rate_in_cached` (USD string, at most `rate_in`; default: no discount).
- Each pushed ask quote carries `rate_in_cached`, unsigned beside the signed
  rates: the configured cached rate capped at the quote's `rate_in`, or `rate_in`
  when none is configured. The coordinator lists it with the ask.

### Removed

- `provider.max_input_bytes_per_unit`.
- The `session_http_<status>` failure reason: signing in makes no request.
- `WalletSigner.sign_nonce` and the `VorqSession` typed data; the signer's
  sign-in method is `sign_message` (EIP-191).

## [0.2.0] — 2026-11-18

The first stable release. Every release from here bumps the patch version.

### Added

- A backend answering `402` (account out of funds) takes every model off the
  book at once, under the new reason `backend_unfunded`. Held jobs the backend
  has not accepted are failed inside the fail grace, jobs it already accepted
  keep running, and the breaker cooldown lists the models again. `402` may not
  appear in `retry_statuses`. A refused batch create now deletes the input file
  it uploaded.

### Changed

- A backend answering `404` or `410` now counts toward the circuit breaker. The
  job is still failed back at once, under the new reason `backend_gone`; after
  `trip_after` such jobs in a row the model's asks are withdrawn like any other
  backend fault. Before, a withdrawn endpoint failed every job with its ask
  still on the book.
- A claim the node refuses (other than `AtCapacity`) now shelves the job on the
  same doubling backoff as an unresolvable payload, instead of re-fetching and
  re-claiming it on every sweep until it expires.

### Fixed

- A backend error that a later attempt recovered from — a stream cut mid-way, a
  `504` — is no longer reported to Sentry as an unhandled task exception.

## [0.1.0rc1] — 2026-10-01

Initial public release.
