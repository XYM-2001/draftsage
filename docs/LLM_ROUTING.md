# LLM Routing, Automatic Failover & Configuration

> [Overview](../README.md) · [Architecture](./ARCHITECTURE.md) · [Features & UX](./FEATURES.md) · **LLM Routing & Config** · [API Reference](./API_REFERENCE.md) · [Riot Compliance](../RIOT_COMPLIANCE.md)

DraftSage is designed for players with limited AI API budgets who want to start with their **personal Antigravity quota**, automatically fail over to the **Gemini Developer API** when quota or soft budgets run out, and optionally plug in **local or OpenAI-compatible models** — backed by an always-available **zero-token statistical draft engine**.

---

## 1. Configurable Provider Chain

Providers are attempted sequentially in the user-configured `llm.provider_order`. Every provider enforces the same strict Pydantic JSON schema (`DraftRecommendationPayload`) guaranteeing 3–5 diverse tactical choices.

| Order (Default) | Provider ID | Transport / SDK | Default Model | Credentials Needed | Best Use Case |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **1** | `antigravity_cli` | Local unmodified `agy` binary (`-p --output-format json --json-schema --mode plan`) | `gemini-4-hydrogen-medium` | Local `agy` sign-in | **Primary personal quota** — uses your existing Antigravity allowance without extracting tokens. |
| **2** | `antigravity_sdk` | Optional `google-antigravity` Python SDK (`LocalAgentConfig` + `BudgetConfig` + direct OP.GG MCP) | `gemini-3.8-flash` | `GEMINI_API_KEY` or Vertex ADC | Programmatic agent mode with native `McpStreamableHttpServer` tool calls. |
| **3** | `gemini_api` | Official `google-genai` Interactions API (`client.interactions.create`) | `gemini-4-hydrogen` | `GEMINI_API_KEY` | **Automatic cloud fallback** with structured `response_format` and `thinking_level: "low"`. |
| **4** | `openai_compatible` | Standard `/chat/completions` (`response_format: json_object`) | `qwen2.5:14b` | None for localhost; `OPENAI_API_KEY` for remote | **Local Ollama / LM Studio** or cloud **OpenRouter / Groq / OpenAI**. |
| **5** | `statistical_fallback` | Local deterministic Python scoring engine | `draftsage-heuristic-v1` | **None (0 tokens)** | **Unbreakable safety net** — always appended as final fallback if every LLM fails or is offline. |

> [!IMPORTANT]
> **Gemini 4 Model Guardrail**: `GeminiApiProvider` automatically upgrades deprecated legacy model identifiers (`gemini-2.5-*`, `gemini-2.0-*`, `gemini-1.5-*`, `gemini-1.0-*`, `gemini-4-argon*`) to `gemini-4-hydrogen` and omits legacy sampling parameters (`temperature`, `top_p`, `top_k`) in favor of `thinking_level`.

---

## 2. Automatic Failover Decision Flow

`LLMRouter` (`backend/draftsage/llm/router.py`) evaluates each enabled provider in priority order with **both proactive budget protection and reactive quota failover**:

```mermaid
flowchart TD
    Start(["Turn Triggered: route_recommendation()"]) --> Loop["Select next enabled provider<br/>in llm.provider_order"]

    Loop --> SimCheck{"Simulated exhaustion<br/>enabled for Antigravity?"}
    SimCheck -- Yes --> EmitSim["Emit FailoverEvent<br/>(simulated_quota_exhausted)"] --> NextProv["Advance to next provider"]

    SimCheck -- No --> BudgetCheck{"session_tokens ≥<br/>soft_token_budget?"}
    BudgetCheck -- Yes --> EmitBudget["Emit FailoverEvent<br/>(soft_budget_exceeded)"] --> NextProv

    BudgetCheck -- No --> CooldownCheck{"Provider in 15-min<br/>quota cooldown?"}
    CooldownCheck -- Yes --> EmitCD["Skip directly<br/>(quota_cooldown)"] --> NextProv

    CooldownCheck -- No --> Invoke["Call provider.generate_recommendations()"]

    Invoke -->|"Success"| Record["Update active_provider_id,<br/>requests_served & session_tokens"] --> Done(["Return LLMCallResult + FailoverEvents"])

    Invoke -->|"QuotaExhaustedError<br/>(429 / RESOURCE_EXHAUSTED / agy ≤ 0.5%)"| MarkCD["Set 900s cooldown<br/>Emit FailoverEvent (quota_exhausted)"] --> NextProv

    Invoke -->|"ProviderUnavailableError<br/>(missing CLI / missing key / timeout)"| EmitUnavail["Emit FailoverEvent<br/>(provider_unavailable)"] --> NextProv

    NextProv --> Loop
```

### How Antigravity → Gemini Failover Triggers

1. **Pre-Flight CLI Quota Check (`agy usage --json`)**: Before executing a prompt, `AntigravityCliProvider` inspects remaining quota via `agy usage --json`. If remaining quota is `<= 0.5%`, it raises `QuotaExhaustedError` immediately without waiting for a failed generation.
2. **Proactive Soft Token Budget**: Each provider supports a configurable `soft_token_budget` (default `150,000` tokens for Antigravity, `500,000` for Gemini API, `0` = unlimited). Once `session_tokens_used >= soft_token_budget`, `LLMRouter` switches proactively to the next provider so you don't exhaust your full personal quota.
3. **Reactive Quota & Rate-Limit Detection**: Any `429`, `RESOURCE_EXHAUSTED`, `quota exceeded`, or `rate limit` error from `agy`, the Antigravity SDK, Gemini API, or OpenAI-compatible endpoints marks the provider exhausted for a **15-minute (`900s`) cooldown** and immediately serves the current turn from the next provider in the chain.
4. **Live WebSocket Telemetry**: Every transition broadcasts a `provider_failover` event over `/ws/draft`, displaying a dismissible failover notice in the UI and logging the event in `failover_history`.
5. **Interactive Failover Testing**: Toggle **"Simulate Antigravity Exhausted"** in the Settings Drawer (or `POST /api/providers/simulate-exhaustion`) to verify your Antigravity → Gemini API fallback chain live without burning real tokens. Use **"Reset Quotas"** (`POST /api/providers/reset`) to clear cooldowns and session counters at any time.

---

## 3. Zero-Token Statistical Fallback Scoring

If all LLM providers are exhausted, unconfigured, or offline, `StatisticalFallbackProvider` (`backend/draftsage/llm/providers/heuristic.py`) produces instant, compliant recommendations using a transparent multi-factor formula:

### Pick Turn Scoring Factors (Priority Order)

| Priority | Component | Weight / Logic | Purpose |
| :---: | :--- | :--- | :--- |
| **1** | **Cross-Role Counter Delta & Enemy Threats** | `counter_delta * 5.8` + enemy threat answers (`+8.5` anti-AD/AP, `+7.5` anti-dive/assassin, `+6.5` anti-tank) | Highest impact: directly punishes **every revealed enemy pick across all 5 roles** and neutralizes enemy team-comp win conditions. |
| **2** | **OP.GG Win Rate (Strictly > Tier)** | `(meta_wr - 49.0) * 8.8 + (4 - tier) * 0.25` *(in `win_rate` mode)* | Core patch strength: strongly rewards high OP.GG win rate even for Tier 2/3/4 champions. *(In `tier` mode: `* 4.5` WR + `* 2.8` Tier.)* |
| **3** | **Team Synergy & Allied Comp Gaps** | `synergy_delta * 4.2` + comp balance (`+7.0` damage gap, `+6.0` engage, `+5.0` frontline) | Aggregates OP.GG synergy edges with **all locked & hovered allies** (`ally_board_synergies`) and fixes allied draft holes. |
| **4** | **Personal Riot Mastery & Form *(Secondary Tie-Breaker)*** | Bounded to **`[-2.5, +8.5]` pts total** (max `+5.0` recent form + max `+3.5` mastery points) | Breaks close ties among strong draft picks without ever letting high mastery override a stronger counter, higher OP.GG win rate, or critical comp need. |

> [!TIP]
> **Same Hierarchy for LLM Providers**: `DRAFT_SYSTEM_INSTRUCTION` and `_build_user_prompt` enforce the exact same ranking order across Antigravity, Gemini API, and OpenAI-compatible models — placing full-board matchups and OP.GG win-rate stats first and labeling personal mastery explicitly as a secondary tie-breaker.

### Quality-Bounded Tactical Diversity
To honor Riot Games' **Decision Diversity** policy without sacrificing recommendation quality:
- Candidates are sorted by composite score (tie-broken by `meta_wr`).
- The top-ranked pick is locked in first; slots 2–4 prefer distinct archetype tags (`Hard Counter`, `Top Win Rate`, `Comfort + Meta`, `Team Synergy`, `Blind-Safe Flex`) **only within a competitive quality band** (within 10 score points of the best remaining pick and `meta_wr >= 50.5%`), so weak 50.0% baseline champions never displace high-win-rate counters.

---

## 4. Complete Configuration Reference

DraftSage loads configuration in three layered tiers (later layers override earlier ones):

1. **Built-in defaults** (`backend/draftsage/config.py`)
2. **Local `config.yaml`** (gitignored; copy from [`config.example.yaml`](../config.example.yaml) or edit live in the UI Settings Drawer)
3. **Environment variables / `.env`** (gitignored; copy from [`.env.example`](../.env.example)) and **live UI runtime overrides**

### Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `RIOT_API_KEY` | *(empty)* | Personal or Production Riot Developer API key (never committed or saved to YAML). |
| `GEMINI_API_KEY` | *(empty)* | Google AI Studio API key for `gemini_api` fallback and `antigravity_sdk`. |
| `OPENAI_API_KEY` | *(empty)* | API key for remote OpenAI-compatible endpoints (not needed for local Ollama/LM Studio). |
| `DRAFTSAGE_RIOT_GAME_NAME` | *(empty)* | Your Riot ID Game Name (before `#`). |
| `DRAFTSAGE_RIOT_TAG_LINE` | *(empty)* | Your Riot ID Tag Line (after `#`). |
| `DRAFTSAGE_PLATFORM` | `na1` | Platform shard (`na1`, `euw1`, `eun1`, `kr`, `jp1`, `br1`, `la1`, `la2`, `oc1`, `tr1`, `ru`, `sg2`, `tw2`, `vn2`). |
| `DRAFTSAGE_REGION` | *(auto)* | Regional routing cluster (`americas`, `europe`, `asia`, `sea`), auto-resolved from platform if omitted. |
| `DRAFTSAGE_PREFERRED_ROLE` | `MIDDLE` | Default role (`TOP`, `JUNGLE`, `MIDDLE`, `BOTTOM`, `UTILITY`). |
| `DRAFTSAGE_PROVIDER_ORDER` | `antigravity_cli,antigravity_sdk,gemini_api,openai_compatible,statistical_fallback` | Comma-separated LLM provider failover order. |
| `DRAFTSAGE_OPGG_MCP_URL` | `https://mcp-api.op.gg/mcp` | Official OP.GG Streamable HTTP MCP endpoint. |
| `DRAFTSAGE_OPGG_TIER` | `emerald_plus` | OP.GG rank bracket (`emerald_plus`, `diamond_plus`, `master_plus`, `all`, etc.). |
| `DRAFTSAGE_OPGG_RANKING_PRIORITY` | `win_rate` | `win_rate` (prefers win rate over tier) or `tier` (classic OP.GG tier ordering). |
| `DRAFTSAGE_OPGG_MIN_PICK_RATE` | `1.0` | Minimum pick-rate % threshold so ultra-low-sample outliers don't skew #1 win-rate ranking. |
| `DRAFTSAGE_LCU_LOCKFILE_PATH` | *(auto)* | Optional custom path to League Client `lockfile` (auto-detected on Windows & macOS when blank). |
| `DRAFTSAGE_HOST` | `127.0.0.1` | FastAPI bind address (keep loopback for local safety). |
| `DRAFTSAGE_PORT` | `8765` | FastAPI HTTP + WebSocket port. |

### Sample `config.yaml`

```yaml
riot:
  game_name: "YourName"
  tag_line: "NA1"
  platform: "na1"
  preferred_role: "MIDDLE"
  match_history_count: 20

opgg:
  mcp_url: "https://mcp-api.op.gg/mcp"
  tier: "emerald_plus"
  ranking_priority: "win_rate"   # "win_rate" | "tier"
  min_pick_rate: 1.0
  cache_ttl_seconds: 21600

lcu:
  enabled: true
  lockfile_path: ""
  poll_interval_seconds: 1.5

llm:
  provider_order:
    - antigravity_cli
    - gemini_api
    - statistical_fallback
  providers:
    antigravity_cli:
      enabled: true
      model: "gemini-4-hydrogen-medium"
      soft_token_budget: 150000
      timeout_seconds: 35
      cli_binary: "agy"
    gemini_api:
      enabled: true
      model: "gemini-4-hydrogen"
      soft_token_budget: 500000
      thinking_level: "low"
    statistical_fallback:
      enabled: true
      model: "draftsage-heuristic-v1"
      soft_token_budget: 0

notifications:
  auto_push_on_turn: true
  sound_alerts: true
  browser_notifications: false
```

---

*Next: Explore every endpoint, WebSocket message, and Pydantic schema in the [API Reference](./API_REFERENCE.md).*
