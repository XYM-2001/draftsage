# API, WebSocket & CLI Reference

> [Overview](../README.md) · [Architecture](./ARCHITECTURE.md) · [Features & UX](./FEATURES.md) · [LLM Routing & Config](./LLM_ROUTING.md) · **API Reference** · [Riot Compliance](../RIOT_COMPLIANCE.md)

DraftSage exposes a local FastAPI backend (`http://127.0.0.1:8765`), a real-time WebSocket push channel (`/ws/draft`), and two CLI utilities (`draftsage` and `python -m draftsage.compliance.audit`).

---

## 1. CLI Commands

### Run DraftSage Server & UI

```bash
draftsage [--host 127.0.0.1] [--port 8765] [--reload]
```

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--host` | `127.0.0.1` | Bind host address (reads `DRAFTSAGE_HOST` / `config.yaml`). |
| `--port` | `8765` | Bind TCP port (reads `DRAFTSAGE_PORT` / `config.yaml`). |
| `--reload` | `false` | Enable Uvicorn auto-reload for backend development. |

### Run Riot Games Compliance Audit

```bash
python -m draftsage.compliance.audit [--root /path/to/repo] [--json]
```

Exits with status code `0` when all 12 static + runtime Riot Games policy checks pass, or `1` on any violation. Pass `--json` for CI/machine-readable output.

---

## 2. REST API Endpoints

### Health, Bootstrap & Compliance

| Method | Endpoint | Description |
| :---: | :--- | :--- |
| `GET` | `/api/health` | Service health, `version`, `lcu_connected`, active `ddragon_patch`, and required `legal_disclaimer`. |
| `GET` | `/api/bootstrap` | Full initial UI payload: `config`, `secrets_status`, `providers`, `failover_history`, `player_profile`, `draft_state`, `latest_recommendation`, `simulator_scenarios`, and `legal_disclaimer`. |
| `GET` | `/api/compliance/report` | Runs the live 12-check Riot Games Compliance Audit and returns the structured `ComplianceAuditReport`. |

---

### Draft State, Recommendations & Interactive Board

| Method | Endpoint | Body / Query | Description |
| :---: | :--- | :--- | :--- |
| `GET` | `/api/draft/state` | — | Returns the current anonymized `DraftState` (including `team_comp` and `enemy_comp`). |
| `POST` | `/api/draft/recommend` | `{"turn_type": "ban" \| "pick" \| null}` | Triggers an on-demand recommendation for the current draft board and broadcasts `recommendation_pushed`. |
| `POST` | `/api/draft/role` | `{"role": "TOP"\|"JUNGLE"\|"MIDDLE"\|"BOTTOM"\|"UTILITY", "auto_recommend": true}` | Switches your active draft role, updates demo profile alignment if applicable, and re-evaluates recommendations. |
| `POST` | `/api/draft/board/slot` | `{"team": "my"\|"their", "cell_id": 5, "champion_name": "Malphite", "as_hover": false, "auto_recommend": true}` | Edits any of the 10 team slots (lock, hover, or clear with `""`), recomputes `team_comp` & `enemy_comp`, and re-evaluates. *(Blocked with HTTP 400 during live read-only LCU sessions.)* |
| `POST` | `/api/draft/board/ban` | `{"team": "my"\|"their", "champion_name": "Zed", "action": "add"\|"remove", "auto_recommend": true}` | Adds or removes a ban on either team in Simulator mode and re-evaluates. *(Blocked with HTTP 400 during live LCU sessions.)* |

---

### OP.GG Meta & Data Dragon Catalog

| Method | Endpoint | Query Parameters | Description |
| :---: | :--- | :--- | :--- |
| `GET` | `/api/opgg/meta` | `role` (optional), `force_refresh` (`false`) | Returns full OP.GG role statistics sorted according to `ranking_priority` (`win_rate` by default), enriched with Data Dragon icons, damage types, and your personal mastery/games. |
| `GET` | `/api/champions` | `role` (optional) | Returns the Data Dragon champion catalog (`patch` + `champions[]` with IDs, keys, icons, roles, damage type, and traits). |

---

### Riot Player Sync

| Method | Endpoint | Body | Description |
| :---: | :--- | :--- | :--- |
| `POST` | `/api/player/sync` | `{"game_name": "Faker", "tag_line": "KR1", "platform": "kr", "preferred_role": "MIDDLE", "force_refresh": true}` | Syncs your Riot ID via `ACCOUNT-V1`, `CHAMPION-MASTERY-V4`, and `MATCH-V5`, caches the profile, and broadcasts `player_profile` over WebSocket. |

---

### Configuration & LLM Provider Control

| Method | Endpoint | Body | Description |
| :---: | :--- | :--- | :--- |
| `GET` | `/api/config` | — | Returns current non-secret `AppConfig` and boolean `secrets_status` flags (never leaks secret values). |
| `PUT` | `/api/config` | `{"riot": {...}, "opgg": {...}, "lcu": {...}, "llm": {...}, "notifications": {...}, "secrets": {...}, "persist": true, "persist_secrets": true}` | Merges config updates, applies runtime secrets (`RIOT_API_KEY`, `GEMINI_API_KEY`, `OPENAI_API_KEY`), rebuilds `LLMRouter` + `OpggMcpClient`, persists non-secret YAML (`config.yaml`) and optional local gitignored `.env` secrets, and broadcasts `provider_status`. |
| `GET` | `/api/providers` | — | Lists `provider_order`, `simulate_antigravity_exhausted`, live `ProviderHealth[]`, and `failover_history`. |
| `POST` | `/api/providers/order` | `{"provider_order": ["antigravity_cli", "gemini_api", "statistical_fallback"]}` | Reorders the active LLM failover chain dynamically. |
| `POST` | `/api/providers/simulate-exhaustion` | `{"exhausted": true}` | Toggles simulated Antigravity quota exhaustion to test live Antigravity → Gemini API failover. |
| `POST` | `/api/providers/reset` | — | Clears all provider cooldowns, resets session token counters, and disables simulated exhaustion. |

---

### Interactive Draft Simulator

| Method | Endpoint | Body / Query | Description |
| :---: | :--- | :--- | :--- |
| `GET` | `/api/simulator/scenarios` | — | Lists all built-in scenarios (`mid_ranked_draft`, `top_heavy_ad`, `bot_synergy_adc`) with active scenario & step index. |
| `POST` | `/api/simulator/select` | `{"scenario_id": "top_heavy_ad", "step_index": 1, "auto_recommend": true}` | Loads a specific scenario and step, broadcasting `draft_state` and triggering auto-push if `is_my_turn`. |
| `POST` | `/api/simulator/step` | Query: `direction=next\|prev` | Steps forward or backward through the active scenario and auto-pushes advice on player turns. |

---

## 3. WebSocket Protocol (`/ws/draft`)

Connect to `ws://127.0.0.1:8765/ws/draft` to receive real-time push events. Every server frame uses the envelope:

```json
{
  "type": "<event_type>",
  "payload": {}
}
```

### Server → Client Events

| Event `type` | Trigger | Payload |
| :--- | :--- | :--- |
| `draft_state` | Immediately on connect, on LCU state changes, or on Simulator/board edits | Full `DraftState` object (10 anonymized slots, bans, `team_comp`, `enemy_comp`, `time_left_ms`, `is_my_turn`). |
| `recommendation_loading` | When recommendation generation starts | `{"turn_type": "ban" \| "pick", "role": "MIDDLE", "auto_pushed": true}`. |
| `recommendation_pushed` | On connect (if cached) and whenever a recommendation finishes | Full `DraftRecommendationResponse` (3–5 `ChampionRecommendation` cards, `board_picks_considered`, `evaluated_candidates_count`, `provider_used`, `usage`, `failover_events`). |
| `provider_failover` | Immediately when `LLMRouter` switches providers | `FailoverEvent` (`from_provider`, `to_provider`, `reason`, `detail`, `timestamp`). |
| `provider_status` | After recommendations, config changes, resets, or order updates | Array of `ProviderHealth` objects (status, session tokens used, soft budget, cooldown seconds). |
| `player_profile` | After `POST /api/player/sync` or simulator role alignment | Updated `PlayerProfile` (masteries, recent champions, comfort pool). |
| `pong` | Response to client `"ping"` keep-alive text frame | *(No payload required.)* |

### Client → Server Keep-Alive

Send plain text `"ping"` periodically; server responds with `{"type": "pong"}`.

---

## 4. Key Response Payload Example

### `DraftRecommendationResponse` (abbreviated)

```json
{
  "turn_type": "pick",
  "role": "TOP",
  "strategic_summary": "Enemy locked Heavy AD and Heavy Dive/Mobility (Jax, Viego, Yone, Kai'Sa, Rakan). Armor-scaling engage frontline maximizes both lane counter value and Orianna/Miss Fortune teamfight wombo.",
  "team_comp_gap": "Squishy frontline — consider tank/bruiser. Enemy threats across 5 picks: Heavy AD, Heavy Dive/Mobility.",
  "opgg_ranking_priority": "win_rate",
  "evaluated_candidates_count": 20,
  "board_picks_considered": {
    "allies_locked": ["Lee Sin", "Orianna", "Miss Fortune", "Thresh"],
    "allies_hovered": [],
    "enemies_revealed": ["Jax", "Viego", "Yone", "Kai'Sa", "Rakan"],
    "bans": ["Fiora", "Zed", "Draven", "Nautilus", "Sylas", "Ahri", "Vi", "Darius", "Caitlyn", "Braum"]
  },
  "provider_used": "gemini_api",
  "model_used": "gemini-4-hydrogen",
  "compliance_verified": true,
  "auto_pushed": true,
  "recommendations": [
    {
      "rank": 1,
      "champion_name": "Malphite",
      "tag": "Hard Counter",
      "confidence_score": 96,
      "meta_win_rate": 53.2,
      "win_rate_rank": 1,
      "opgg_tier": 2,
      "matchup_delta": 5.4,
      "personal_win_rate": 60.0,
      "personal_games": 5,
      "mastery_points": 88200,
      "rationale": "Combines 53.2% OP.GG TOP WR (#1 in role), strong armor scaling into 4 physical threats, and game-winning R engage for Orianna and Miss Fortune.",
      "synergy_notes": ["Synergizes with Orianna (+3.2% duo WR)", "Sets up Miss Fortune R"],
      "counter_notes": ["Counters Jax (+3.8% WR)", "Punishes Heavy AD enemy team"],
      "tradeoff": "Weak pre-6 lane prio and mana-constrained early if forced to farm with Q."
    }
  ]
}
```
