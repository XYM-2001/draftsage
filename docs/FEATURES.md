# Features & User Experience Guide

> [Overview](../README.md) · [Architecture](./ARCHITECTURE.md) · **Features & UX** · [LLM Routing & Config](./LLM_ROUTING.md) · [API Reference](./API_REFERENCE.md) · [Riot Compliance](../RIOT_COMPLIANCE.md)

DraftSage is engineered for the high-pressure **30-second Ranked Champion Select clock** — delivering clear, multi-option Ban and Pick recommendations the moment it becomes your turn, grounded in **OP.GG win-rate statistics**, **your personal Riot mastery & recent match history**, and **all 10 champion picks on the draft board**.

---

## 1. Automatic Turn-Triggered Recommendations

When League of Legends is running locally, `LcuWatcher` polls the strictly read-only League Client API every `1.5s`:

- **Instant Turn Detection**: Detects transitions into `ChampSelect` and tracks `turn_action_id` + `is_my_turn` (`ban` or `pick`).
- **Automatic Push over WebSocket**: As soon as a new Ban or Pick turn opens for you, DraftSage generates 3–5 diverse recommendations and broadcasts them directly to the UI — no manual clicking required.
- **Urgency-Aware Countdown Timer**: Displays a live ticking phase countdown (`MM:SS` / `SSs`) that shifts visual states at `<= 12s` (amber warning) and `<= 6s` (urgent red pulse).
- **Audio & OS Desktop Notifications**:
  - Subtle Web Audio chime when your turn pushes (toggleable in top bar or Settings).
  - Native Browser/OS Desktop Notifications (`Your Turn to BAN` / `Your Turn to PICK` with top 3 champions) so you can alt-tab safely during Champion Select.

---

## 2. OP.GG Win Rate Over Tier (No Lower-Tier Truncation)

Most meta trackers sort primarily by editorial tier badges (`Tier 1`, `Tier 2`), which often hides statistically stronger **Tier 2/3/4** sleeper picks with higher patch win rates. DraftSage flips this priority by default:

```mermaid
flowchart LR
    OPGG["OP.GG Official MCP<br/>(All role rows retained,<br/>zero top-25 truncation)"] --> Filter["Minimum Pick-Rate Filter<br/>(default ≥ 1.0%)"]
    Filter --> Sort["Sort by Win Rate DESC<br/>Assign #1..#N win_rate_rank"]
    Sort --> Edges["Sort Counter & Synergy Edges<br/>by Matchup Win Rate"]
    Edges --> Advice["AI & Statistical Recommendations<br/>(#WR badge + WR bar)"]
    Edges --> Table["OP.GG Win-Rate Meta Explorer Tab<br/>(Searchable live role leaderboard)"]
```

- **Full Role Ingestion**: `OpggMcpClient` fetches lane meta via OP.GG's official Streamable HTTP MCP server (`https://mcp-api.op.gg/mcp`) without truncating rows beyond rank 25.
- **`Win Rate > Tier` Priority (Default)**: Computes `win_rate_rank` (`#1`, `#2`, `#3`...) across every eligible champion in the role (above `min_pick_rate`, default `1.0%`) so a `53.2% WR Tier 2` or `52.9% WR Tier 3` champion ranks ahead of a `50.6% WR Tier 1` pick.
- **OP.GG Win-Rate Meta Explorer Tab**: Switch the center workspace from **AI Advice** to **OP.GG Win-Rate Meta** to inspect every champion in any role (`TOP`, `JGL`, `MID`, `BOT`, `SUP`), search by name, overlay your personal games/mastery, and toggle live between `Win Rate > Tier` and `OP.GG Tier` ordering.

---

## 3. Full 10-Pick Board & Complete Candidate Evaluation

DraftSage never evaluates your lane matchup in isolation. Every recommendation turn builds a **full-board tactical snapshot**:

| Signal Dimension | What DraftSage Evaluates |
| :--- | :--- |
| **Allies Locked & Hovered (Slots 1–4)** | Protects teammate hovers during Ban Phase, looks up cross-role OP.GG duo/team synergies (`ally_board_synergies`), and evaluates allied composition balance. |
| **All 5 Enemy Picks (Slots 6–10)** | Looks up cross-role OP.GG weaknesses (`enemy_board_weaknesses`) for *every* revealed opponent — Top, Jungle, Mid, Bot, and Support — not just your direct lane opponent. |
| **All 10 Bans** | Excludes every banned and picked champion from legality checks so no illegal pick or duplicate ban is ever suggested. |
| **Allied Composition Gaps (`team_comp`)** | Detects heavy AD / missing AP magic damage, heavy AP / missing AD, lack of primary engage, and squishy frontlines. |
| **Enemy Threat Profile (`enemy_comp`)** | Separates pure AD, pure AP, and mixed auto-attackers (e.g., Jax, Yone, Kai'Sa) to accurately flag `Heavy AD`, `Heavy AP`, `Multi-Tank`, `Heavy Dive/Mobility`, `Assassin Threat` / `Double Assassin`, and `Poke/Siege`. |
| **Full Candidate Pool** | Unions all OP.GG role champions + all your Riot Mastery & recent match champions + Data Dragon role champions — reporting `evaluated_candidates_count` and exact `board_picks_considered` live in the UI coverage strip. |
| **Priority Hierarchy (Draft Strength > Mastery)** | Ranks **champion counters & enemy threat answers**, **OP.GG patch win rate (over tier)**, and **team synergy / comp balance** first. Personal Riot mastery & recent form act strictly as a **secondary tie-breaker** so a high-mastery comfort pick never overrides a stronger counter or higher-win-rate draft answer. |

> [!TIP]
> **Example — Top Lane Counter vs Heavy AD Dive (`top_heavy_ad`)**: Against enemy `Jax + Viego + Yone + Kai'Sa + Rakan` with allied `Lee Sin + Orianna + Miss Fortune + Thresh`, DraftSage automatically flags enemy **`Heavy AD`** and **`Heavy Dive/Mobility`** on the Red rail and surfaces **`#1 Malphite`** (53.2% WR, `#1` in role, anti-AD + Orianna/MF wombo), **`#2 Poppy`** (52.9% WR, `#2`, shuts down all 5 enemy dashes), **`#3 Shen`** (52.8% WR, `#3`), and **`#4 Ornn`** (52.6% WR, `#4`, comfort + engage) — spanning 4 distinct tactical archetypes without letting mastery override stronger counters/win rates.

---

## 4. Personal Riot Profile Integration

Connect your Riot ID (`GameName#TagLine`) + platform shard in Settings (or `.env`) to personalize every recommendation:

- **Official Riot ID Resolution**: Uses `ACCOUNT-V1` (`by-riot-id`) → PUUID (never deprecated `summoner-v4 by-name`).
- **Champion Mastery (`CHAMPION-MASTERY-V4`)**: Pulls your top mastered champions and mastery points to reward proven comfort picks.
- **Recent Match Form (`MATCH-V5`)**: Analyzes your recent Ranked/Normal Draft matches (excluding Custom, Arena, and Brawl queues) to compute per-champion win rates, KDA, and role comfort — cached locally in SQLite with automatic `HTTP 429 Retry-After` handling.
- **Zero-Setup Demo Profile**: When no Riot API key is configured, DraftSage automatically adapts a realistic role-matched demo player profile so you can explore the full experience immediately.

---

## 5. Tactical War-Room UI & Interactive Controls

The war-room layout is organized into three balanced columns designed for rapid glanceability:

| Zone | Features & Interactions |
| :--- | :--- |
| **Top Command Bar** | Live connection status (`LCU Live` vs `Draft Simulator`), active **Quick Role Switcher** (`TOP` / `JGL` / `MID` / `BOT` / `SUP`), turn status & live countdown clock, **Active LLM Provider pill** with live token budget meter, Riot Compliance badge (`12/12`), Sound & Settings controls. |
| **Left Rail (Blue Team)** | Your team's 5 anonymized slots (`You`, `Ally 1–4`), ban strip, and **Allied Composition Summary** (`AD`/`AP`/`Tank`/`Engage` counts + gap alerts). **Click any slot or `+ Ban`** in Simulator mode to customize picks/hovers/bans. |
| **Center Workspace** | **Tab 1 — AI Advice**: Draft coverage strip (`Allies • Enemies • Bans • Pool evaluated`), strategic summary, archetype filter chips (`All`, `Top Win Rate`, `Hard Counter`, `Comfort + Meta`, `Team Synergy`), 3–5 ranked recommendation cards with `#WR` rank pill, win-rate bar, matchup delta, personal stats, synergy/counter chips, explicit tradeoff, and **1-Click Copy** button.<br/>**Tab 2 — OP.GG Win-Rate Meta**: Live searchable role meta leaderboard with WR/Tier sort toggle. |
| **Right Rail (Red Team)** | Enemy team's 5 anonymized slots (`Enemy 1–5`), enemy ban strip, and **Enemy Threat Profile** card showing detected comp threat tags (`Heavy AD`, `Heavy Dive/Mobility`, etc.). Click any enemy slot or ban in Simulator mode to test live counter-pick reactions. |
| **Champion Picker Modal** | Triggered by clicking any slot or ban in Simulator mode — instant search + role filtering across the full Data Dragon champion catalog, supporting Lock, Hover, Clear, and Add/Remove Ban. |

### Keyboard Shortcuts

Designed for zero-friction use during a live 30-second draft phase (automatically paused when typing inside inputs):

| Key | Action |
| :---: | :--- |
| `1` – `4` | Copy champion name of recommendation `#1` – `#4` to clipboard (paste straight into LoL search bar) |
| `R` | Refresh recommendations for the current draft state |
| `B` | Request Ban-turn advice immediately |
| `P` | Request Pick-turn advice immediately |
| `N` | Advance to the next step in the Interactive Draft Simulator |
| `,` | Open Settings Drawer |
| `Esc` | Close active modal or drawer (Champion Picker, Settings, Compliance Audit) |

---

## 6. Interactive Ranked Draft Simulator

Test every workflow — including **Riot Compliance anonymization** and **Antigravity → Gemini API failover** — without entering a live queue:

| Scenario ID | Title | Steps Included |
| :--- | :--- | :--- |
| `mid_ranked_draft` | **Mid Lane Ranked Draft** | Step 0: Your Ban Turn (allies hovering) → Step 1: Enemy Drafting → Step 2: Your Counter-Pick Turn vs locked `Sylas`, `Lee Sin`, `Aatrox`, `Jinx`, `Thresh`. |
| `top_heavy_ad` | **Top Lane vs Heavy AD & Dive** | Step 0: Your Top Ban Turn → Step 1: Your Top Pick Turn vs `Jax`, `Viego`, `Yone`, `Kai'Sa`, `Rakan`. |
| `bot_synergy_adc` | **Bot Lane Synergy Pick** | Step 0: Your ADC Pick Turn alongside `Ornn` + `Lulu` vs enemy `Camille`, `Lee Sin`, `Syndra`, `Kai'Sa`, `Nautilus`. |

---

*Next: Learn how to configure LLM failover chains and custom settings in [LLM Routing & Config](./LLM_ROUTING.md), or integrate directly via the [API Reference](./API_REFERENCE.md).*
