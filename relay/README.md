# DraftSage Gemini Relay

Standalone proxy template so friends can share a capped Gemini quota without ever receiving your `GEMINI_API_KEY`.

- Exposes `GET /health`, `POST /v1/interactions`, and `POST /v1beta/interactions`.
- Authenticates callers via `X-DraftSage-Passcode` or `Authorization: Bearer <passcode>` using constant-time `hmac.compare_digest`.
- Enforces `ALLOWED_MODELS`, global `DAILY_REQUEST_CAP` (resets midnight `America/Los_Angeles`), and global `MONTHLY_USD_CAP`, returning HTTP `429` `RESOURCE_EXHAUSTED` so DraftSage falls back to Instant Engine cleanly.
- Stores zero hardcoded secrets. All keys and limits are read from environment variables.

## Environment Variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `GEMINI_API_KEY` | *(required)* | Server-side Google AI Studio API key |
| `FRIEND_PASSCODE` | *(required)* | Shared passcode sent by DraftSage |
| `ALLOWED_MODELS` | `gemini-helium,gemini-3.5-flash-lite` | Comma-separated model allowlist |
| `DAILY_REQUEST_CAP` | `120` | Global PT daily request limit (`0` = unlimited) |
| `MONTHLY_USD_CAP` | `9.0` | Global PT monthly estimated USD limit (`0` = unlimited) |
| `UPSTREAM_BASE_URL` | `https://generativelanguage.googleapis.com` | Upstream Gemini API host |
| `UPSTREAM_PATH` | *(matches incoming path)* | Optional upstream path override (e.g. `/v1/interactions`) |
| `RELAY_DB_PATH` | `/tmp/relay_usage.db` | SQLite usage ledger path (falls back to memory if unwritable) |

## 1-Command Local Run

```bash
GEMINI_API_KEY="your-key" FRIEND_PASSCODE="your-passcode" \
  uvicorn relay.gemini_relay:app --host 127.0.0.1 --port 8080
```

Quick check:

```bash
curl http://127.0.0.1:8080/health
```

## Cloud Run Deploy ($0 Overspend Guardrails)

Build and deploy with a single instance cap, scale-to-zero, and Secret Manager (never commit keys):

```bash
gcloud run deploy draftsage-gemini-relay \
  --source . \
  --region us-west1 \
  --allow-unauthenticated \
  --min-instances=0 \
  --max-instances=1 \
  --concurrency=4 \
  --cpu=1 --memory=256Mi \
  --command uvicorn \
  --args "relay.gemini_relay:app,--host,0.0.0.0,--port,8080" \
  --set-env-vars="ALLOWED_MODELS=gemini-helium,gemini-3.5-flash-lite,DAILY_REQUEST_CAP=120,MONTHLY_USD_CAP=9.0" \
  --set-secrets="GEMINI_API_KEY=GEMINI_API_KEY:latest,FRIEND_PASSCODE=FRIEND_PASSCODE:latest"
```

> **Tip:** Set a GCP Billing Budget alert matching your credit tier, keep `--max-instances=1` (so the in-instance SQLite/memory counter stays consistent across requests), and remember that `/tmp/relay_usage.db` resets on cold start unless backed by persistent storage.

## Connect in DraftSage

1. Open DraftSage **Settings → AI Engine → Limits & Relay**.
2. Paste your Cloud Run URL (`https://...run.app`) into **Gemini Relay URL**.
3. Paste `FRIEND_PASSCODE` into **Friend Passcode**.
4. Leave **Gemini API Key** blank and click **Save**.
