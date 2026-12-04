---
title: Quickstart
description: Register your provider identity, configure one model, run vorqd with Docker Compose and settle a first job.
---

This tutorial takes you from nothing to a daemon that has settled one job. It runs the daemon
from its published image with Docker Compose and serves a text model from an OpenAI-compatible
backend through the `openai-chat` preset.

You need Docker with Compose, and a backend: a server you run, such as
[vLLM](https://github.com/vllm-project/vllm), or a hosted API you have access to. To run the
daemon without Docker, see [Run it with pip](#run-it-with-pip).

## 1. Create and register your keys

A provider holds two keys:

- the **operator wallet** (secp256k1). The daemon signs its sign-in header and every claim,
  settle and price update with it. Use a dedicated wallet for this.
- the **box key** (Curve25519). Clients seal job payloads to its public half, and the daemon
  decrypts with the private half.

Create the wallet with any wallet tool you trust. With
[Foundry](https://getfoundry.sh)'s `cast`:

```bash
cast wallet new
```

`Private key` is your `VORQ_WALLET_KEY`; `Address` is the wallet address.

Create the box key with `openssl`:

```bash
openssl genpkey -algorithm X25519 -out box.pem
# VORQ_BOX_KEY
openssl pkey -in box.pem -outform DER | tail -c 32 | od -An -tx1 | tr -d ' \n'; echo
# box public key
openssl pkey -in box.pem -pubout -outform DER | tail -c 32 | od -An -tx1 | tr -d ' \n'; echo
```

Each prints 64 hex characters. Delete `box.pem` once `VORQ_BOX_KEY` is stored.

Keep the two private values secret. Send the **wallet address** and the **box public key** to
VORQ provider onboarding. Onboarding registers them and issues your provider id. You never
configure that id: the daemon looks it up by wallet address at startup.

You can start the daemon before registration is complete. Until then it logs
`not registered with the coordinator; waiting for admin provisioning` and retries.

## 2. Start a backend

`vorqd` does not run models. It sends jobs to a backend you operate:

```bash
vllm serve deepseek-ai/DeepSeek-V4-Pro --port 8000
```

This serves an OpenAI-compatible API at `http://localhost:8000/v1`. Any server that speaks the
same protocol works the same way, and a hosted API needs no start at all.

## 3. Write `vorqd.yaml`

```yaml
provider:
  wallet_key: env:VORQ_WALLET_KEY
  box_key: env:VORQ_BOX_KEY
  capacity: 4

models:
  - model: deepseek-ai/deepseek-v4-pro:fp8
    modality: text
    slas:
      "24h": { rate_in: "0.16", rate_out: "0.55" }
      "1h":  { rate_in: "0.22", rate_out: "0.75" }
    backend:
      preset: openai-chat
      base_url: http://host.docker.internal:8000/v1
      model: deepseek-ai/DeepSeek-V4-Pro
      health: { path: http://host.docker.internal:8000/health }
```

- `env:NAME` reads a value from the environment, so no secret sits in the file.
- `capacity` is how many jobs the daemon may hold at once.
- `models[].model` is the name clients submit against. It must be a model in the
  coordinator's catalog, or the daemon refuses to start. `backend.model` is your runtime's own
  name for it.
- `slas` publishes one ask per SLA window. Rates are USD per million units of work, written as
  quoted decimal strings. For a text model that is per million input tokens (`rate_in`) and
  per million output tokens (`rate_out`), so `"0.55"` is 0.55 USD per million output tokens.
  The daemon claims only jobs whose rates are at least these.
- `host.docker.internal` is this machine as the container sees it. For a hosted API, set
  `base_url` to its URL and add `api_key: env:BACKEND_API_KEY`.
- `health` gates the asks: while the probe fails, the model is off the order book.

The full schema is in the [configuration reference](./reference/configuration.md).

## 4. Run

Put the secrets in `.env`, beside `vorqd.yaml`:

```bash
VORQ_WALLET_KEY=<your wallet key>
VORQ_BOX_KEY=<your box key>
```

Add `compose.yaml`
([example](https://github.com/vorq-ai/vorq-provider-sdk/blob/main/docs/examples/compose.yaml)):

```yaml
services:
  vorqd:
    image: ghcr.io/vorq-ai/vorq-provider-sdk:0.3.3
    platform: linux/amd64
    restart: unless-stopped
    stop_grace_period: 600s
    env_file: .env
    volumes:
      - ./vorqd.yaml:/etc/vorqd/vorqd.yaml:ro
      - vorqd-state:/home/vorqd
    ports:
      - "127.0.0.1:9090:9090"
    extra_hosts:
      - "host.docker.internal:host-gateway"
    read_only: true
    cap_drop: [ALL]
    security_opt: [no-new-privileges]

volumes:
  vorqd-state:
```

Start the daemon and follow its log:

```bash
docker compose up -d
docker compose logs -f vorqd
```

The daemon looks up its provider id, binds your models to the catalog, checks that your box key matches the
one on record, requests capacity, publishes its asks and starts polling. It logs one JSON
object per line:

```json
{"level": "info", "logger": "vorqd", "event": "the network grants 4 slots"}
```

Check that it is healthy:

```bash
curl -s localhost:9090/healthz    # ok
```

### Run it with pip

`vorqd` is also a Python package, for Python 3.11 or newer. A backend on the same machine is
then `localhost` in `vorqd.yaml`, not `host.docker.internal`.

```bash
pip install vorq-provider
export VORQ_WALLET_KEY=<your wallet key>
export VORQ_BOX_KEY=<your box key>
vorqd --config vorqd.yaml
```

## 5. Settle a first job

Submit a job for the same model with the
[Python client SDK](https://github.com/vorq-ai/vorq-client-sdk-python), using a separate,
funded client wallet:

```python
import asyncio

import vorq


async def main():
    # Reads the client's own VORQ_WALLET_KEY from the environment.
    client = vorq.Client()
    handle = await client.submit(
        model="deepseek-ai/deepseek-v4-pro:fp8",
        input="Summarize the plot of Hamlet in three bullet points.",
    )
    result = await handle.result()
    print(result.text)
    print(result.usage)


asyncio.run(main())
```

Within a poll interval the daemon logs the claim and then the settle:

```json
{"level": "info", "logger": "vorqd", "event": "claimed", "job_id": "0x7c65…", "model": "deepseek-ai/deepseek-v4-pro:fp8"}
{"level": "info", "logger": "vorqd", "event": "settled", "job_id": "0x7c65…", "model": "deepseek-ai/deepseek-v4-pro:fp8", "result_cid": "bafkrei…"}
```

`handle.result()` returns the text your backend produced.

## Next steps

- [Connect an OpenAI-compatible backend](./guides/connect-an-openai-compatible-backend.md) to tune
  what is forwarded to your runtime.
- [Deploy with Docker](./guides/deploy-with-docker.md) for the image's volumes, health check
  and shutdown.
- [Monitor the daemon](./guides/monitor-the-daemon.md) before you take real traffic.
- [Job lifecycle](./concepts/job-lifecycle.md) to see what happens between claim and settle.
