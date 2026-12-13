<div align="center">

# DraftSage

**Riot-Compliant AI Ban & Pick Tactical Assistant for League of Legends**

[![CI & Riot Compliance](https://github.com/XYM-2001/draftsage/actions/workflows/ci.yml/badge.svg)](https://github.com/XYM-2001/draftsage/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![React 19 + TypeScript](https://img.shields.io/badge/Frontend-React%2019%20%2B%20TS-61DAFB?logo=react&logoColor=black)
![OP.GG Official MCP](https://img.shields.io/badge/OP.GG-Official%20MCP-5383E8)
![Riot Compliance](https://img.shields.io/badge/Riot%20Compliance-12%2F12%20Automated-0F9D58)
![License: MIT](https://img.shields.io/badge/License-MIT-F59E0B)

[Architecture](./docs/ARCHITECTURE.md) · [Features & UX](./docs/FEATURES.md) · [LLM Routing & Config](./docs/LLM_ROUTING.md) · [API Reference](./docs/API_REFERENCE.md) · [Riot Compliance](./RIOT_COMPLIANCE.md)

</div>

---

**DraftSage** combines your **personal Riot Match History & Champion Mastery**, real-time **OP.GG Official MCP statistics (win rate prioritized over tier)**, and **full 10-pick team composition analysis** behind a **configurable LLM failover chain** (`Antigravity → Gemini API → OpenAI/Local → Zero-Token Statistical Fallback`) — automatically pushing 3–5 diverse Ban & Pick recommendations over WebSocket the moment it becomes your turn in Champion Select.

---

## Documentation Hub

| Document | What You'll Find |
| :--- | :--- |
| [**System Architecture**](./docs/ARCHITECTURE.md) | Layered topology diagram, end-to-end auto-push sequence diagram, repository module map, SQLite caching TTLs, and frontend sync design. |
| [**Features & UX Guide**](./docs/FEATURES.md) | Win-rate-over-tier OP.GG logic, full 10-pick & enemy threat evaluation, war-room layout, click-to-edit board, simulator scenarios, and keyboard shortcuts. |
| [**LLM Routing & Config**](./docs/LLM_ROUTING.md) | Provider failover state machine (`Antigravity → Gemini API → Fallback`), soft token budgets, heuristic scoring math, `config.yaml` & `.env` reference. |
| [**API & WebSocket Reference**](./docs/API_REFERENCE.md) | Complete CLI flags, all 20 REST endpoints, `/ws/draft` real-time push event contract, and example JSON payloads. |
| [**Riot Compliance Dossier**](./RIOT_COMPLIANCE.md) | Official Riot Developer Portal submission dossier, 3-endpoint read-only LCU allowlist, Champ Select Anonymity, and Oct 6, 2026 memory policy attestation. |

---

## Architecture at a Glance

```mermaid
flowchart LR
    LCU["League Client (LCU)<br/>Read-Only GET Allowlist"] --> Guard["Compliance Layer<br/>Allowlist + Anonymizer"]
    Riot["Riot Official API<br/>Match History & Mastery"] --> Cache["SQLite TTL Cache"]
    OPGG["OP.GG Official MCP<br/>Win Rate over Tier"] --> Cache
    DDragon["Data Dragon CDN"] --> Cache

    Guard --> Agent["DraftAdvisorAgent<br/>Full 10-Pick + Threat Eval"]
    Cache --> Agent

    Agent --> Router["LLMRouter<br/>Auto Quota Failover"]
    Router --> Chain["Antigravity CLI / SDK<br/>→ Gemini 4 API<br/>→ OpenAI / Ollama<br/>→ Zero-Token Fallback"]
    Chain --> WS["FastAPI + /ws/draft"]
    WS <--> UI["React War-Room UI<br/>Auto-Push · Timer · Hotkeys"]
```

---

## Key Capabilities

| Capability | Highlights |
| :--- | :--- |
| **Auto-Push on Your Turn** | Read-only LCU watcher detects your Ban/Pick turns and pushes 3–5 choices immediately over WebSocket with a live urgency countdown, audio chime, OS desktop notifications, and `1`–`4` 1-click copy hotkeys. |
| **OP.GG Win Rate > Tier** | Streams all role rows from OP.GG's official MCP (`https://mcp-api.op.gg/mcp`) without top-25 truncation, strictly prioritizing **patch win rate** over tier labels, plus a built-in **OP.GG Win-Rate Meta** leaderboard tab. |
| **Full 10-Pick Board Awareness** | Evaluates all role, mastery, and recent-form candidates against **all allies (locked & hovered)**, **all 5 enemies across all roles**, **all 10 bans**, allied comp gaps, and enemy threat profiles (`Heavy AD`, `Heavy AP`, `Multi-Tank`, `Heavy Dive/Mobility`, `Assassin Threat`, `Poke/Siege`) — prioritizing **counters, OP.GG win rate, and comp synergy** ahead of mastery. |
| **Personal Riot API Profile** | Syncs your Riot ID (`GameName#TagLine`) through `ACCOUNT-V1`, `CHAMPION-MASTERY-V4`, and `MATCH-V5` (cached in SQLite with `HTTP 429` backoff) as a **secondary tie-breaker** among top-performing draft picks. |
| **Automatic Quota Failover** | Starts on your personal **Antigravity CLI (`agy`)** quota (with `agy usage --json` pre-checks & soft token caps) and seamlessly switches to **Gemini Developer API** (`google-genai` Interactions API · `gemini-4-hydrogen`), **OpenAI-compatible / Ollama**, or the **Zero-Token Statistical Engine**. |
| **Interactive War-Room & Simulator** | Test full Ranked Ban/Pick flows, switch roles in 1 click, click any of the 10 team slots or bans to test custom matchups from Data Dragon, and simulate live Antigravity → Gemini failover without entering queue. |
| **Riot Compliance Built-In** | Runtime LCU `GET`-only allowlist, Ranked Champ Select Anonymity (`You`, `Ally 1–4`, `Enemy 1–5`), multi-choice diversity enforcement, zero game memory access, and automated 12/12 CI compliance auditing. |

---

## Quick Start

### 1. Install Backend & Build Frontend

```bash
# Requires Python 3.11+ and Node.js 20+
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

# Optional: install Google Antigravity Python SDK
# pip install -e ".[antigravity]"

# Build the React/TypeScript War-Room UI
cd frontend
npm install
npm run build
cd ..
```

### 2. Configure Credentials *(Optional for Simulator Mode)*

Copy `.env.example` to `.env` (`.env` and `config.yaml` are gitignored — never commit secrets):

```bash
cp .env.example .env
```

- **Antigravity Quota (Primary)**: Install the official Google Antigravity CLI (`agy`) and sign in once with `agy`. DraftSage invokes the unmodified local binary in headless JSON mode (`--mode plan`) and never reads or extracts credentials.
- **Gemini API (Automatic Fallback)**: Generate a key in [Google AI Studio](https://aistudio.google.com/app/api-keys) and set `GEMINI_API_KEY` in `.env` or the UI Settings Drawer.
- **Riot Games API (Personal Mastery & History)**: Obtain a key at the [Riot Developer Portal](https://developer.riotgames.com/) and set `RIOT_API_KEY` + your Riot ID (`GameName#TagLine`).

See [LLM Routing & Config](./docs/LLM_ROUTING.md) for all YAML and environment options.

### 3. Launch DraftSage

**Single-command mode** (serves API, WebSocket, and built React UI on `http://127.0.0.1:8765`):

```bash
draftsage
```

**Development mode with hot reload** (two terminals):

```bash
# Terminal 1 — FastAPI backend
uvicorn draftsage.api.app:app --reload --host 127.0.0.1 --port 8765

# Terminal 2 — Vite React frontend
cd frontend && npm run dev
```

---

## Testing & Riot Compliance Audit

Run the automated 12-check Riot Games Compliance Audit, full `pytest` suite, and frontend typecheck/build locally:

```bash
python -m draftsage.compliance.audit
pytest -v
cd frontend && npx tsc --noEmit && npm run build
```

> [!IMPORTANT]
> Every push and pull request runs `.github/workflows/ci.yml`, verifying all 12 Riot Games compliance rules, backend/API/failover tests, and a clean TypeScript + Vite production build.

---

## Legal Disclaimer

DraftSage isn't endorsed by Riot Games and doesn't reflect the views or opinions of Riot Games or anyone officially involved in producing or managing Riot Games properties. Riot Games, and all associated properties are trademarks or registered trademarks of Riot Games, Inc.
