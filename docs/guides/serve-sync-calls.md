---
title: Serve sync calls
description: Answer OpenAI-compatible streamed chat completions on your own endpoint, billed against the caller's VORQ balance.
---

The sync tier is a second way to sell a chat model. A caller does not post an order; it calls
your daemon directly at an OpenAI-compatible endpoint and the answer streams back at once. The
caller pays from its VORQ balance: your daemon asks the coordinator to lock the call's ceiling
before it starts, and reports the backend's usage when the call ends. The daemon verifies no
signature and prices nothing itself.

## Configure it

Add a `sync` entry beside the model's windows, and give the endpoint a port:

```yaml
provider:
  wallet_key: env:VORQ_WALLET_KEY
  box_key: env:VORQ_BOX_KEY
  sync: { port: 8402, url: https://sync.example.com }

models:
  - model: deepseek-ai/deepseek-v4-pro:fp8
    modality: text
    slas:
      "1h": { rate_in: "0.22", rate_out: "0.75" }
      sync: { rate_in: "0.30", rate_in_cached: "0.03", rate_out: "1.00" }
    backend:
      preset: openai-chat
      stream: true
      base_url: http://localhost:8000/v1
      model: deepseek-ai/DeepSeek-V4-Pro
      concurrency: 8
```

- `sync` takes the same rates as a window, in USD per 10<sup>6</sup> tokens. It is published in
  your ask book as an ask at `sla: 0`, in the same signed snapshot as the windows. The
  `rate_in_cached` is sent with each charge.
- The model must be served through `preset: openai-chat` with `stream: true`.
- `provider.sync` (`port` and `url`) is required when any model has a `sync` entry. `url` is the
  public origin callers reach the endpoint at. A model may serve the
  sync tier alone; it is then never polled for jobs and adds nothing to derived `capacity`.
- The backend's own limits (`concurrency`, `rate_limit`) bound jobs and sync calls together.
  A call over them is answered `429` at once, never queued.

## What the endpoint serves

Plain HTTP on `provider.sync.port`. **TLS is the host's.** Put a TLS terminator in front of the
port, under the DNS name your provider endpoint is listed with, and set `provider.sync.url` to
that origin (`https://<name>`, no path): the `402` names it, with the route, as its `resource`.
The terminator needs to add no header, so a plain TCP proxy that ends TLS works.

| Route | Answer |
|---|---|
| `POST /v1/chat/completions` | A chat completion. `stream: true` streams the backend's own server-sent events through unchanged, tool calls and the usage chunk included; otherwise one assembled `chat.completion` object. |
| `GET /v1/models` | The models with a `sync` entry, in the OpenAI list shape, each with its catalog `model_id` and `pricing: {rate_in, rate_in_cached, rate_out}`. |

Any origin may call it from a browser. No cookie is read and no credentials are allowed. A
caller pays with one header:

| Header | Direction | What it is |
|---|---|---|
| `PAYMENT-SIGNATURE` | Request | The x402 v2 payment payload under the scheme `vorq-balance`, base64. The VORQ SDKs build it on the first request. |
| `PAYMENT-REQUIRED` | `402` answer | The x402 v2 `PaymentRequired`, base64: `x402Version: 2`, `error`, `resource` and `accepts`. |

The coordinator builds the payment requirement and verifies the payment; the daemon forwards
the header unchanged and reads no part of it.

A call runs in this order:

1. The request is checked: a model this endpoint serves, a non-empty `messages` list, the image
   rules of text requests, positive output caps. A refusal is a `400` or `404` and takes no hold.
2. The ceilings: input is the body's bytes plus 32768 per image part; output is `max_tokens`,
   else `max_completion_tokens`, else 4096. The output ceiling is always set on the backend
   request, so the lock is a true ceiling.
3. No `PAYMENT-SIGNATURE`: the daemon asks the coordinator for the requirement, before it takes
   a model slot, and answers its `402`; any other refusal is relayed as the coordinator sent it.
   At most 8 such calls ask at once; past that a call is answered `429` with `Retry-After: 1`.
4. The coordinator locks the ceiling against the caller's balance. Any other refusal is relayed
   as the coordinator sent it; a coordinator that cannot be reached is `503`.
5. The backend streams. A failure before anything reaches the caller is retried under the
   backend's `retries`; one after the first byte ends the stream with an error event.
6. The usage is charged and the rest of the lock released.

Each `402` carries the coordinator's body unchanged, its `accepts` copied into
`PAYMENT-REQUIRED`, and `Cache-Control: no-store`:

| `error.code` | When | Body adds |
|---|---|---|
| `payment_required` | No `PAYMENT-SIGNATURE` header. | |
| `invalid_payment` | The coordinator refused the payment. | |
| `insufficient_funds` | The balance is short of the lock. | `owner`, `available`, `lock`, `topup_url` |

## Billing rules

- A caller that disconnects mid-stream is still billed: the backend is drained to its usage
  block first.
- A backend failure with no usage block charges nothing.
- A charge the coordinator cannot be reached for is retried for about two minutes. A hold that
  is never charged expires at the coordinator and releases the whole lock.
- A call is cut 60 seconds before its hold expires, so its charge still lands.
- Sync earnings reach your provider's book about 12 to 18 hours after a call: the coordinator
  posts charges in a batch every 3 hours, and each batch executes on chain 12 hours after it is
  posted.
  From there they are paid out with your job earnings.

No request or response content is logged on this path: status, ids and token counts only.

On shutdown the sync asks are withdrawn with the rest of the book, calls under way stream to
their end and are charged, and only then does the daemon exit.
