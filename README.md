# Roach Runtime

Roach is a local-first runtime and versioned message protocol (`roach/1`) for
orchestrating local AI model processes. It provides model routing, memory-aware
loading and eviction, streaming inference, embeddings, health/status reporting,
and an HTTP gateway for explicitly configured remote use.

This repository is a public source mirror. **Public visibility does not grant a
license to use, copy, modify, distribute, sublicense, or sell this software.**
See [`LICENSE`](LICENSE) and obtain written permission from STARK TECHNOLOGISE
before any such use. Third-party engines and model weights are not included and
remain subject to their respective licenses.

## Components

- `src/stark_ai/roach/`: protocol, runtime, worker, transports, model scheduler,
  diagnostics, notifications, and optional web research.
- `sdk/stark-roach/`: Python client for local and HTTP gateway use.
- `tests/`: runtime, transport, policy, web-research, lifecycle, and SDK tests.

The Roach HTTP gateway binds to loopback by default. An external bind requires
TLS and a Bearer token. The current gateway is not a multi-tenant service:
protect operator credentials, set `ROACH_MODEL_ROOTS` to restrict model file
registration, and place public deployments behind an appropriately configured
network proxy. The web research peer-IP verification has a known fail-open
fallback; do not treat it as a complete SSRF defense or expose it as a security
guarantee. A full security audit or penetration test has not been performed.

## SDK quick start

Install the SDK source package:

```powershell
python -m pip install ./sdk/stark-roach
```

For a remote gateway:

```python
from stark_roach import remote_runtime

with remote_runtime("https://your-gateway.example", token="your-token") as roach:
    print(roach.hello())
```

The SDK includes local runtime helpers, `RoachConfig`, model registration,
streaming inference, embeddings, warm-up, status, and diagnostics. Local use
requires the `stark_ai` runtime package and configured model/engine files.
See [`sdk/stark-roach/README.md`](sdk/stark-roach/README.md) and
[`sdk/stark-roach/examples/quickstart.py`](sdk/stark-roach/examples/quickstart.py).

## Tests

From the repository root:

```powershell
python -m pytest tests sdk/stark-roach/tests -q
```

Functional tests are not performance benchmarks, a service-level agreement,
or a guarantee of inference quality or hardware compatibility. Benchmark
results should be published only with reproducible scripts and raw data.

## Service and support

This source repository does not define a commercial license, service-level
agreement, 24/7 support commitment, or update cadence. Confirm those terms
separately with STARK TECHNOLOGISE; do not infer them from this source mirror.


## Update — 2026-12-30

Latest Roach runtime sync (source mirror only):

- **Roach Guardian** (`GUARDIAN`): static security audit for AI-written
  code — 16 rules, secrets always redacted, automatic fixes limited to
  safe mechanical ones (`verify=True`, verified SSL context, debug off).
- **Skills** in `skills/`: `e-token` (context compression), `stark-roach`
  (orchestrator guide) and `roach-guardian` (security workflow for code AIs).
- **Licensing client**: offline Ed25519 license verification (`STARK1...`)
  with the production public key embedded. No private key material is in
  this repository — issuance keys never leave STARK TECHNOLOGISE systems.
- **Gateway roles & tenants**: admin vs per-tenant client keys (hashed at
  rest), daily quotas, `/metrics`, access log without message content.
- **e-token shadow mode**: measure savings without altering traffic.

Still excluded by design: model weights (GGUF), engines, training data,
adapters, logs and any private key material. Public visibility grants no
license — see `LICENSE`.
