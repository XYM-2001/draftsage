# DraftSage — AI Ban & Pick Tactical Assistant

**DraftSage** is a Riot-compliant AI draft advisor for League of Legends Ranked & Normal Draft games. It combines your **personal Riot Match History & Champion Mastery**, real-time **OP.GG Official MCP meta/counter/synergy statistics**, and a **configurable LLM provider chain with automatic Antigravity → Gemini API quota failover** — pushing ranked Ban & Pick choices automatically over WebSocket the moment it is your turn in Champion Select.

---

## Key Features

- **Automatic Turn-Triggered Recommendations**: A strict read-only League Client (LCU) watcher detects when it becomes your turn to **Ban** or **Pick** and pushes 3–5 diverse tactical recommendations instantly over WebSocket with a live countdown clock, optional audio chime, OS desktop turn notifications, and 1-click champion copy (`1`–`4` hotkeys).
- **Personal Mastery + Recent Form**: Syncs your own Riot ID (`GameName#TagLine`) through the official Riot Games API (`ACCOUNT-V1`, `CHAMPION-MASTERY-V4`, `MATCH-V5`) with local SQLite caching and automatic `429 Retry-After` backoff.
- **OP.GG Official MCP (Win Rate > Tier)**: Connects directly to OP.GG's official Streamable HTTP MCP Server (`https://mcp-api.op.gg/mcp`) without truncating lower-tier rows, strictly prioritizing **OP.GG win rate** over tier labels, and includes a built-in **OP.GG Win-Rate Meta** explorer tab.
- **Full 10-Pick Board & Candidate Coverage**: Evaluates all available role/comfort/mastery candidates against **every champion pick on both teams** (allies locked & hovered, all 5 enemy picks across all roles, and all 10 bans), including allied team-comp gaps and enemy threat profiles (Heavy AD/AP, Multi-Tank, Heavy Dive/Mobility, Assassins).
- **Interactive Ranked Draft Simulator & Click-to-Edit Board**: Test Ban/Pick turns, switch roles in 1 click, click any of the 10 team slots or bans to test custom matchups from the full Data Dragon roster, and verify live **Antigravity → Gemini API Failover** without entering a live queue.
- **Configurable LLM Chain + Automatic Quota Failover**:
  1. **Antigravity CLI (`agy`)** — Uses your personal local `agy` CLI account quota (`agy -p --output-format json --json-schema ...`) with `agy usage --json` pre-checks and configurable soft token budget caps.
  2. **Antigravity Python SDK (`google-antigravity`)** — Optional programmatic `LocalAgentConfig` + `BudgetConfig` + direct OP.GG MCP tool mounting.
  3. **Gemini Developer API (`google-genai` Interactions API)** — Automatic failover target using `gemini-4-hydrogen` (configurable to `gemini-4-neon`, `gemini-4-carbon`, `gemini-3.5-flash-lite`) whenever Antigravity quota or soft budget runs out.
  4. **OpenAI-Compatible / Local LLM** — Supports Ollama, LM Studio, OpenRouter, Groq, or OpenAI.
  5. **Statistical Draft Engine (Zero-Token Fallback)** — Deterministic local scorer using Riot mastery, recent win rate, OP.GG counter/synergy deltas, and AD/AP/engage composition balance so you are never left without advice mid-draft.
- **Interactive Ranked Draft Simulator**: Test Ban Turns, Enemy Locks, Counter-Pick Turns, and live **Antigravity → Gemini API Failover** directly in the UI without entering a live League queue.
- **Built-in Riot Compliance Engine & Automated Audit**: Enforces read-only LCU allowlists, Ranked Champion Select Anonymity, multi-choice decision diversity, and zero game memory access — verified automatically via `python -m draftsage.compliance.audit` and GitHub Actions CI.

---

## Quick Start

### 1. Install Backend & Frontend

```bash
# Python 3.11+
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

# Optional: install Google Antigravity Python SDK
# pip install -e ".[antigravity]"

# Build the React/TypeScript frontend
cd frontend
npm install
npm run build
cd ..
```

### 2. Configure Environment (Optional for Simulator Mode)

Copy `.env.example` to `.env` (never commit `.env` or `config.yaml`):

```bash
cp .env.example .env
```

- **Antigravity Quota (Primary)**: Install the official Google Antigravity CLI (`agy`) and sign in once with `agy`. DraftSage invokes the unmodified local `agy` binary in headless JSON mode (`--mode plan`) for personal single-account use and never reads or extracts credentials.
- **Gemini API (Automatic Fallback)**: Create a free/paid API key at [Google AI Studio](https://aistudio.google.com/app/api-keys) and set `GEMINI_API_KEY` in `.env` or the UI Settings Drawer.
- **Riot Games API (Personal Match History & Mastery)**: Get a Personal or Production API key at the [Riot Developer Portal](https://developer.riotgames.com/) and set `RIOT_API_KEY` + your Riot ID (`GameName#TagLine`).

### 3. Run DraftSage

Single-command mode (serves both API/WebSocket and built React UI on `http://127.0.0.1:8765`):

```bash
draftsage
```

Development mode with live reload (two terminals):

```bash
# Terminal 1: FastAPI backend
uvicorn draftsage.api.app:app --reload --host 127.0.0.1 --port 8765

# Terminal 2: Vite React frontend
cd frontend && npm run dev
```

---

## Verifying Riot Games Compliance

Run the automated Riot Games Compliance Audit and full test suite locally:

```bash
python -m draftsage.compliance.audit
pytest -v
```

See [RIOT_COMPLIANCE.md](./RIOT_COMPLIANCE.md) for the complete Riot Developer Portal submission dossier, endpoint allowlist, Champion Select Anonymity architecture, and October 6, 2026 Game Memory Access policy attestation.

---

## Architecture Overview

```text
draftsage/
├── backend/draftsage/
│   ├── compliance/        # Read-only LCU allowlist, anonymity scrubber, automated repo auditor
│   ├── services/          # Data Dragon, Riot API (ACCOUNT-V1/MASTERY-V4/MATCH-V5), OP.GG MCP, LCU Watcher, Simulator
│   ├── llm/               # Configurable LLMRouter + Antigravity CLI/SDK, Gemini Interactions API, OpenAI-compat, Heuristic
│   ├── agent/             # DraftAdvisorAgent combining personal history, OP.GG meta & team comp balance
│   └── api/               # FastAPI REST + WebSocket auto-push server
├── frontend/              # React + TypeScript + Vite tactical war-room UI (Vanilla CSS)
├── tests/                 # Compliance, failover router, LCU anonymity, and API integration tests
└── RIOT_COMPLIANCE.md     # Riot Developer Portal compliance documentation
```

---

## Legal Disclaimer

DraftSage isn't endorsed by Riot Games and doesn't reflect the views or opinions of Riot Games or anyone officially involved in producing or managing Riot Games properties. Riot Games, and all associated properties are trademarks or registered trademarks of Riot Games, Inc.
