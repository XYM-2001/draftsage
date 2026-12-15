# System Architecture

> [Overview](../README.md) · **Architecture** · [Features & UX](./FEATURES.md) · [LLM Routing & Config](./LLM_ROUTING.md) · [API Reference](./API_REFERENCE.md) · [Riot Compliance](../RIOT_COMPLIANCE.md)

**DraftSage** is built as a local-first, event-driven tactical assistant with strict **Riot Games compliance guardrails** enforced in code between the League Client, external APIs, AI reasoning layer, and the real-time browser war-room UI.

---

## 1. High-Level System Topology

```mermaid
flowchart TB
    subgraph External["External Official Services"]
        LCU["League Client (LCU)<br/>Local Read-Only HTTPS"]
        RiotAPI["Riot Games Official API<br/>ACCOUNT-V1 · MASTERY-V4 · MATCH-V5"]
        OpggMCP["OP.GG Official MCP Server<br/>mcp-api.op.gg/mcp"]
        DDragon["Riot Data Dragon CDN<br/>ddragon.leagueoflegends.com"]
    end

    subgraph Compliance["Riot Compliance Guardrail Layer"]
        Allowlist["GET-Only LCU Allowlist<br/>(4 endpoints max)"]
        Anonymizer["Champ Select Anonymizer<br/>(Ally 1-4 / Enemy 1-5)"]
        BundleVal["Diversity & Legality Validator<br/>(3-5 distinct choices)"]
    end

    subgraph Backend["FastAPI + WebSocket Backend (Python 3.11+)"]
        Watcher["LcuWatcher & DraftSimulator<br/>(Draft · ARAM · Mayhem Detector)"]
        CompEngine["Team & Enemy Comp Analyzer<br/>(AD/AP, Frontline, Threats)"]
        Cache["Local SQLite TTL Cache<br/>(data/cache.db)"]
        Agent["DraftAdvisorAgent<br/>(Lane Prediction · Counters · ARAM)"]
        Router["Instant Engine + LLMRouter<br/>(Background AI & Auto Failover)"]
        WS["ConnectionManager<br/>(REST + /ws/draft)"]
    end

    subgraph Providers["Configurable LLM Provider Chain"]
        AgyCLI["1. Antigravity CLI (agy)"]
        AgySDK["2. Antigravity Python SDK"]
        Gemini["3. Gemini Developer API<br/>(Interactions API)"]
        OpenAI["4. OpenAI-Compatible / Ollama"]
        Heuristic["5. Instant Statistical Engine<br/>(Zero-Token Local Scorer)"]
    end

    subgraph Frontend["React 19 + TypeScript War-Room UI"]
        WarRoom["Draft / ARAM Bench + Advice Cards<br/>+ OP.GG Meta Leaderboard"]
        Alerts["Live Countdown · AI Ready Chime<br/>OS Notifications · Hotkeys"]
    end

    LCU -->|"GET allowlist"| Allowlist --> Anonymizer --> Watcher
    RiotAPI -->|"HTTPS + 429 backoff"| Cache
    OpggMCP -->|"Streamable HTTP MCP"| Cache
    DDragon -->|"Champion catalog & icons"| Cache

    Watcher --> CompEngine --> Agent
    Cache --> Agent
    Agent --> Router
    Router --> AgyCLI
    Router --> AgySDK
    Router --> Gemini
    Router --> OpenAI
    Router --> Heuristic
    Router --> BundleVal --> WS

    WS <-->|"WebSocket push + REST"| WarRoom
    WS --> Alerts
```

---

## 2. Core Architectural Principles

| Principle | Implementation |
| :--- | :--- |
| **Strict Read-Only LCU Access** | `ReadOnlyLcuClient` enforces a hard `GET`-only allowlist of 4 paths (`gameflow-phase`, `gameflow/v1/session`, `champ-select/v1/session`, `current-summoner`). Any write or lobby-revealer endpoint immediately raises `RiotComplianceViolationError`. |
| **Zero-Identity Leak Anonymization** | Every raw LCU session payload passes through `anonymize_champ_select_session()` (preserving only non-identifying ARAM bench IDs) and `/lol-gameflow/v1/session` passes through `extract_gameflow_queue_metadata()` *before* parsing, stripping all non-self player identifiers. |
| **Win-Rate-First Meta + Live Counters & Duo Synergy** | `OpggMcpClient` preserves all role & ARAM champions without truncation, defaults to `ranking_priority="win_rate"` over tier, and enriches revealed/predicted lane opponents and duo partners with live OP.GG counters, duo synergies, and Riot-compliant ARAM: Mayhem augments (grade/description only, zero augment win rates). |
| **Full 10-Pick Context & Lane Opponent Prediction** | `DraftAdvisorAgent` infers enemy roles even when live LCU hides enemy `assignedPosition`, guesses unrevealed lane opponents (e.g., predicting enemy BOT from enemy Support + meta), and evaluates every candidate against all allies, all enemies, all bans, allied comp gaps, and enemy threats — or Keep Current vs Shared Bench in ARAM / ARAM: Mayhem. |
| **Two-Stage Instant + Background AI Failover** | Pushes an instant `<50ms` statistical recommendation immediately on every turn or swap while running your LLM chain (`Antigravity → Gemini API → OpenAI/Ollama`) in the background and firing multi-channel AI Ready push alerts when the upgraded analysis arrives. |
| **Local-First & Offline-Resilient** | Riot API profiles, match records, Data Dragon manifests, and OP.GG meta snapshots are cached in local SQLite (`data/cache.db`) with built-in offline snapshots and 6 interactive Draft/ARAM/Mayhem simulator scenarios. |

---

## 3. End-to-End Turn Auto-Push Flow

When a live League of Legends Champion Select session transitions into **your Ban or Pick turn** (or when stepping/editing the Interactive Draft Simulator), DraftSage executes the following real-time pipeline:

```mermaid
sequenceDiagram
    autonumber
    participant Client as League Client (LCU)
    participant Guard as Compliance Layer
    participant Watcher as LcuWatcher
    participant Agent as DraftAdvisorAgent
    participant Data as Cache / Riot / OP.GG
    participant Router as LLMRouter
    participant API as FastAPI + WS Hub
    participant UI as React War-Room UI

    loop Every 1.5s (poll_interval_seconds)
        Watcher->>Guard: assert_lcu_request_compliant("GET", "/lol-champ-select/v1/session")
        Guard->>Client: GET /lol-champ-select/v1/session
        Client-->>Guard: Raw Champ Select JSON
        Guard->>Guard: anonymize_champ_select_session()
        Guard-->>Watcher: Anonymized payload (You, Ally 1-4, Enemy 1-5)
    end

    Watcher->>Watcher: parse_champ_select_session() + compute_team_comp(my & enemy)
    Watcher->>Watcher: Detect new action_id with is_my_turn == true
    Watcher->>API: _handle_draft_update(draft, auto_push=True)
    API-->>UI: WS "draft_state" (updates 10-slot board & countdown clock)
    API-->>UI: WS "recommendation_loading"

    API->>Agent: recommend(draft, player_profile, auto_pushed=True)
    Agent->>Data: Fetch all 5 OP.GG role tables + Data Dragon traits + Riot profile
    Agent->>Agent: Assemble full candidate pool + cross-role counters/synergies
    Agent->>Router: route_recommendation(system_instruction, user_prompt, context)

    alt Primary provider succeeds (e.g., Antigravity CLI)
        Router-->>Agent: Structured JSON (3-5 choices) + TokenUsage
    else Quota exhausted or soft budget reached
        Router-->>API: WS "provider_failover" (live failover banner)
        Router->>Router: Switch to Gemini API -> OpenAI -> Statistical Fallback
        Router-->>Agent: Structured JSON (3-5 choices) + FailoverEvent[]
    end

    Agent->>Guard: validate_recommendation_bundle() (≥ 3 legal, diverse picks)
    Agent-->>API: DraftRecommendationResponse
    API-->>UI: WS "recommendation_pushed" + WS "provider_status"
    UI->>UI: Render cards + play chime + send OS notification
```

---

## 4. Repository & Module Map

```text
draftsage/
├── backend/draftsage/
│   ├── cli.py                        # Single-command `draftsage` Uvicorn launcher
│   ├── config.py                     # AppConfig (YAML + env overlay) & SecretStore (memory/env)
│   ├── compliance/
│   │   ├── policy.py                 # LCU allowlist, Riot ID guard, anonymizer, bundle validator
│   │   └── audit.py                  # Automated 12-check static + runtime Riot compliance auditor
│   ├── services/
│   │   ├── cache.py                  # Thread-safe SQLite TTL key/value cache (data/cache.db)
│   │   ├── ddragon.py                # Data Dragon CDN catalog, champion icons, damage & trait tags
│   │   ├── riot_api.py               # Official Riot API client (ACCOUNT-V1, MASTERY-V4, MATCH-V5)
│   │   ├── opgg_mcp.py               # Official OP.GG Streamable HTTP MCP client + WR-first sorter
│   │   ├── lcu_watcher.py            # Lockfile discovery, read-only LCU poller, TeamCompSummary
│   │   └── draft_simulator.py        # Built-in 3-scenario Ranked Draft Simulator
│   ├── llm/
│   │   ├── schemas.py                # Strict Pydantic contracts (DraftRecommendationResponse, etc.)
│   │   ├── router.py                 # Configurable failover router with budgets & cooldowns
│   │   └── providers/
│   │       ├── base.py               # LLMProvider ABC & quota error classifier
│   │       ├── antigravity_cli.py    # Headless `agy` CLI JSON-schema provider + quota pre-check
│   │       ├── antigravity_sdk.py    # Optional `google-antigravity` SDK + BudgetConfig + MCP
│   │       ├── gemini_api.py         # `google-genai` Interactions API (gemini-4-hydrogen)
│   │       ├── openai_compat.py      # Ollama, LM Studio, OpenRouter, Groq, OpenAI
│   │       └── heuristic.py          # Zero-token multi-factor statistical draft scorer
│   ├── agent/
│   │   └── draft_agent.py            # Full 10-pick context builder, prompt assembly & validation
│   └── api/
│       └── app.py                    # FastAPI REST endpoints, /ws/draft hub & SPA static server
├── frontend/src/
│   ├── App.tsx                       # War-room shell, WS listener, countdown clock, hotkeys, toasts
│   ├── lib/api.ts                    # Typed REST client, WebSocket helper, audio & OS notifications
│   ├── types/draft.ts                # Shared TypeScript interfaces matching Pydantic schemas
│   ├── components/
│   │   ├── TeamRail.tsx              # Blue/Red 5-slot team rail, bans, comp gaps & enemy threats
│   │   ├── ChampionPickerModal.tsx   # Searchable Data Dragon champion picker for board editing
│   │   ├── OpggMetaView.tsx          # Live OP.GG Win-Rate Meta leaderboard tab
│   │   ├── ChampionPortrait.tsx      # Resilient Data Dragon square portrait with fallback initials
│   │   ├── SettingsDrawer.tsx        # Riot ID sync, OP.GG priority, LLM chain & notification drawer
│   │   ├── SetupWizardModal.tsx      # Guided 3-step setup wizard with local .env persistence
│   │   └── ComplianceModal.tsx       # Live 12/12 Riot Compliance Audit viewer
│   └── styles/                       # Vanilla CSS design tokens (tokens.css) & war-room styles (app.css)
├── packaging/                        # PyInstaller spec, icon & build_exe.py for standalone DraftSage.exe
├── start.bat / start.ps1             # Windows one-click launchers (zero manual venv activation)
├── start.sh / start.command          # macOS & Linux one-click launchers (Finder double-click ready)
├── docs/                             # Detailed Architecture, Features, LLM Routing & API docs
├── tests/                            # Pytest suite (compliance, failover router, LCU/agent, API)
└── .github/workflows/                # CI compliance/tests (ci.yml) + standalone .exe Release builder (release.yml)
```

---

## 5. Data Pipeline & Caching Strategy

DraftSage minimizes external API latency and avoids Riot API rate limits (`429`) using a local SQLite TTL cache (`data/cache.db`) managed by [`SqliteCache`](../backend/draftsage/services/cache.py):

| Cached Resource | Cache Key Prefix | Default TTL | Behavior on Miss / Error |
| :--- | :--- | :---: | :--- |
| **Data Dragon Champion Catalog** | `ddragon:catalog` | **24 hours** (`86400s`) | Falls back to built-in core champion roster & traits. |
| **Riot Individual Match Details** | `riot:match:{region}:{match_id}` | **7 days** (`604800s`) | Immutable match history cached long-term; respects `Retry-After` on HTTP 429. |
| **Riot Aggregated Player Profile** | `riot:profile:{platform}:{name}#{tag}` | **15 minutes** (`900s`) | Can be force-refreshed via `POST /api/player/sync`; falls back to demo profile if unconfigured. |
| **OP.GG Role Meta & Matchups** | `opgg:lane_meta:{tier}:{role}` | **6 hours** (`21600s`) | Configurable via `opgg.cache_ttl_seconds`; gracefully falls back to embedded snapshot if offline. |

> [!NOTE]
> **Secret Storage & Hygiene**: API keys (`RIOT_API_KEY`, `GEMINI_API_KEY`, `OPENAI_API_KEY`) are managed exclusively by `SecretStore` using environment variables (`.env`) and in-memory runtime overrides from the Settings Drawer. `save_config()` writes only non-secret settings to the gitignored `config.yaml` and **never** writes API keys to disk.

---

## 6. Frontend Architecture & Single-Command Deployment

The frontend is a zero-framework-CSS (**Vanilla CSS** with semantic design tokens in `frontend/src/styles/tokens.css`) React 19 + TypeScript + Vite single-page application:

- **Single-Command Production Serving**: When `frontend/dist` is built (`npm run build`), FastAPI automatically mounts `/assets` and serves `index.html` for SPA routes, allowing the entire stack to run from one command (`draftsage`) on `http://127.0.0.1:8765`.
- **Real-Time State Synchronization**: On mount, `App.tsx` loads `/api/bootstrap` and `/api/champions`, opens a resilient WebSocket connection to `/ws/draft` (with automatic exponential/fixed reconnect and `ping`/`pong` keep-alive), and reacts to pushed `draft_state`, `recommendation_loading`, `recommendation_pushed`, `provider_failover`, `provider_status`, and `player_profile` events.
- **Live Turn Countdown**: Interpolates `time_left_ms` locally every 250ms and transitions visual urgency states (`normal` → `warning ≤ 12s` → `urgent ≤ 6s`) when it is the player's turn to act.
- **Concurrent Request Guard**: Backend recommendation generation is serialized via `asyncio.Lock` (`_recommend_lock`) in `AppStateContainer` to guarantee consistent ordering of WebSocket broadcasts and provider telemetry updates.

---

*Next: Explore every user-facing feature, scoring rule, and keyboard shortcut in [Features & UX Guide](./FEATURES.md).*
