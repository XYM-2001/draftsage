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

**DraftSage** combines your **personal Riot Match History & Champion Mastery**, real-time **OP.GG Official MCP statistics (win rate prioritized over tier, live counters, duo synergies, ARAM & ARAM: Mayhem data)**, and **full 10-pick team composition + enemy lane opponent prediction** behind a **two-stage instant + background AI pipeline** (`Instant Non-LLM Engine (<50ms) → Antigravity → Gemini API → OpenAI/Local`) — automatically pushing 3–5 diverse recommendations over WebSocket for **Summoner's Rift Draft**, **ARAM**, and **ARAM: Mayhem**.

---

## Documentation Hub

| Document | What You'll Find |
| :--- | :--- |
| [**System Architecture**](./docs/ARCHITECTURE.md) | Layered topology diagram, end-to-end auto-push sequence diagram, repository module map, SQLite caching TTLs, and frontend sync design. |
| [**Features & UX Guide**](./docs/FEATURES.md) | Win-rate-over-tier OP.GG logic, enemy lane prediction, ARAM & ARAM: Mayhem bench/augment advisor, war-room layout, click-to-edit board, simulator scenarios, and keyboard shortcuts. |
| [**LLM Routing & Config**](./docs/LLM_ROUTING.md) | Provider failover state machine (`Antigravity → Gemini API → Fallback`), soft token budgets, heuristic scoring math, `config.yaml` & `.env` reference. |
| [**API & WebSocket Reference**](./docs/API_REFERENCE.md) | Complete CLI flags, all REST endpoints (including ARAM bench & mode meta), `/ws/draft` real-time push event contract, and example JSON payloads. |
| [**Distribution, Signing & Store Guide**](./docs/DISTRIBUTION.md) | Native GUI desktop app architecture, Microsoft Store MSIX free signing, Windows/macOS GitHub Actions code signing, and low-CPU/RAM tuning. |
| [**Riot Compliance Dossier**](./RIOT_COMPLIANCE.md) | Official Riot Developer Portal submission dossier, 4-endpoint read-only LCU allowlist, Champ Select Anonymity, zero augment win-rate enforcement, and Oct 6, 2026 memory policy attestation. |

---

## Architecture at a Glance

```mermaid
flowchart LR
    LCU["League Client (LCU)<br/>Read-Only GET Allowlist"] --> Guard["Compliance Layer<br/>Allowlist + Anonymizer"]
    Riot["Riot Official API<br/>Match History & Mastery"] --> Cache["SQLite TTL Cache"]
    OPGG["OP.GG Official MCP<br/>WR · Counters · Duo · ARAM"] --> Cache
    DDragon["Data Dragon CDN"] --> Cache

    Guard --> Agent["DraftAdvisorAgent<br/>Lane Prediction · Counters · ARAM/Mayhem"]
    Cache --> Agent

    Agent --> Router["Instant Engine + LLMRouter<br/>Background AI & Auto Failover"]
    Router --> Chain["Instant Non-LLM (<30ms)<br/>→ Antigravity CLI / SDK<br/>→ Gemini 4 API<br/>→ OpenAI / Ollama"]
    Chain --> WS["FastAPI + /ws/draft"]
    WS <--> UI["Native Desktop App (WebView2 / WKWebView)<br/>Auto-Push · AI Ready Alert · Bench"]
```

---

## Key Capabilities

| Capability | Highlights |
| :--- | :--- |
| **Native Desktop App (Zero Terminal · Low RAM/CPU)** | Ships as a windowed desktop app with a custom hextech icon, zero black console window, OS-native **Edge WebView2** (~45–60 MB RAM vs. 300+ MB Electron), single-instance window focus, and **6s power-saving LCU polling while in-game** for zero League FPS impact. |
| **Instant Push (<30ms) + Background AI Ready Alerts** | Pushes an instant statistical recommendation (`<30ms`) the moment your turn, pick-order swap, or ARAM bench update occurs across **Draft**, **ARAM**, and **ARAM: Mayhem**, then runs your configured LLM in the background and alerts you via an **AI Agent Pushed banner**, **rising arpeggio chime**, **OS desktop notification**, and card highlight pulse. |
| **Enemy Role Inference & Lane Prediction** | Automatically infers enemy roles even when live LCU sends blank enemy `assignedPosition` fields. If your direct lane opponent hasn't picked yet (e.g., playing **BOT** after enemies reveal **Nautilus** Support), DraftSage **guesses their top likely lane opponents** via live OP.GG duo synergies & meta pick/win rates, then scores **counters against their inferred/guessed opponent + enemy Support/team** alongside **duo synergy with your Support/ADC**. |
| **ARAM & ARAM: Mayhem Champ Select** | Auto-detects **ARAM** (`queueId=450`) and **ARAM: Mayhem** (`queueId=2400`/`3270`, `KIWI`) via read-only gameflow metadata. Tracks your current roll + **Shared Team Bench**, ranks **Keep Current vs Swap from Bench** to fix 5v5 Howling Abyss comp gaps, and in **ARAM: Mayhem** surfaces Riot-compliant **Target Augments (`S+`/`S`/`A` tier & tooltip descriptions — zero augment win rates)**. |
| **In-Game ARAM: Mayhem Augment & Refresh Advisor (0-LLM)** | Reads live OP.GG ARAM: Mayhem champion augment strength (all ~160–200 augments across **Tiers `S+`–`D`** and **Silver / Gold / Prismatic** rarities) + official read-only Riot **Live Client Data API** (`127.0.0.1:2999`) for active champion & Level `3/7/11/15` milestones. Ranks your 3 offered cards in `<5ms` with **0 AI tokens** and computes exact hypergeometric per-slot **Refresh (Reroll)** guidance (`LOCK IN`, `HOLD · FREE-ROLL`, `REFRESH WEAK SLOTS`, `USE REFRESH!`) + top unseen chase targets. |
| **OP.GG Win Rate > Tier** | Streams all role & ARAM rows from OP.GG's official MCP (`https://mcp-api.op.gg/mcp`) without top-25 truncation, strictly prioritizing **patch win rate** over tier labels, plus live **OP.GG Win-Rate Meta** tabs for Ranked Draft, ARAM, and ARAM: Mayhem. |
| **Personal Riot API Profile** | Syncs your Riot ID (`GameName#TagLine`) through `ACCOUNT-V1`, `CHAMPION-MASTERY-V4`, and `MATCH-V5` (cached in SQLite with `HTTP 429` backoff) as a **secondary tie-breaker** among top-performing picks. |
| **Automatic Quota Failover** | Starts on your personal **Antigravity CLI (`agy`)** quota (with `agy usage --json` pre-checks & soft token caps) and seamlessly switches to **Gemini Developer API** (`google-genai` Interactions API · `gemini-4-hydrogen`), **OpenAI-compatible / Ollama**, or the **Zero-Token Statistical Engine**. |
| **Riot Compliance Built-In** | Runtime 4-endpoint LCU `GET`-only allowlist, Ranked Champ Select Anonymity (`You`, `Ally 1–4`, `Enemy 1–5`), multi-choice diversity enforcement, zero game memory access, zero augment win-rate displays, and automated 12/12 CI compliance auditing. |

---

## Quick Start (Zero Virtual Environment · Zero Terminal)

### Option 1 — Install Native Desktop App *(Easiest · Zero Setup)*

No Python, no Node.js, and no terminal required:

1. Download the latest installer from [**GitHub Releases**](https://github.com/XYM-2001/draftsage/releases/latest):
   - **Windows 10 / 11 (Recommended)**: `DraftSage-Setup-windows-x64.exe` *(per-user installer — zero Admin UAC prompt, installs to Start Menu with native Edge WebView2 window; portable zip `DraftSage-windows-x64-portable.zip` also available)*
   - **macOS (Apple Silicon)**: `DraftSage-macos-arm64.dmg` *(open and drag `DraftSage.app` into Applications)*
   - **Linux**: `DraftSage-linux-x64.tar.gz`
2. **Launch DraftSage** from your Start Menu / Applications — it opens directly in a sleek native desktop window with zero terminal pop-ups.
3. Click **Setup** in the top bar if you want to add an optional Gemini API key or Riot ID (stored safely in `%APPDATA%\DraftSage` so settings survive updates). See [Distribution & Signing](./docs/DISTRIBUTION.md) for Microsoft Store MSIX & Authenticode signing setup.

---

### Option 2 — One-Click Launch From Source *(No Manual `venv` Activation)*

```bash
git clone https://github.com/XYM-2001/draftsage.git
cd draftsage
```

- **Windows**: Double-click **`start.bat`** (or run `.\start.ps1`)
- **macOS**: Double-click **`start.command`** in Finder (or run `./start.sh`)
- **Linux**: Run **`./start.sh`**

On the very first launch, the script automatically creates `.venv`, installs dependencies, builds the React UI, and opens your browser. Every launch after that starts in ~1 second with zero manual virtual environment activation.

> [!TIP]
> Want to type `draftsage` from **any** terminal without activating a virtual environment?
> - **macOS / Linux**: `./start.sh --install-command`
> - **Windows PowerShell**: `.\start.ps1 -InstallCommand`

> [!NOTE]
> **Build your own `.exe` locally**: Run `pip install pyinstaller && python packaging/build_exe.py` to compile `dist/DraftSage.exe` (Windows) or `dist/DraftSage` (macOS/Linux) directly from source.

---

### Optional Credentials (Configure Inside **Quick Setup** UI or `.env`)

- **Antigravity Quota (Primary)**: Install the official Google Antigravity CLI (`agy`) and sign in once with `agy`. DraftSage invokes the unmodified local binary in headless JSON mode (`--mode plan`) and never reads or extracts credentials.
- **Gemini API (Automatic Fallback)**: Generate a key in [Google AI Studio](https://aistudio.google.com/app/api-keys) and paste it in **Quick Setup** (or set `GEMINI_API_KEY` in `.env`).
- **Riot Games API (Optional Personal Mastery Tie-Breaker)**: Obtain a key at the [Riot Developer Portal](https://developer.riotgames.com/) and paste it in **Quick Setup** (which also includes a 1-click **Copy Ready Description** button for Riot Personal Key registration).

See [LLM Routing & Config](./docs/LLM_ROUTING.md) for all YAML and environment options.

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
