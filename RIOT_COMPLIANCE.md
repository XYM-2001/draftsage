# Riot Games Third-Party Application Compliance Dossier — DraftSage

> [Overview](./README.md) · [Architecture](./docs/ARCHITECTURE.md) · [Features & UX](./docs/FEATURES.md) · [LLM Routing & Config](./docs/LLM_ROUTING.md) · [API Reference](./docs/API_REFERENCE.md) · **Riot Compliance**

This document maps every technical design decision in **DraftSage** to Riot Games' official Developer Policies, League of Legends Game-Specific Policies, Legal Jibber Jabber, and the October 6, 2026 Game Memory Access Policy. It is structured to be attached directly to a **Riot Developer Portal** product registration application (Personal Key or Production Key).

---

## 1. Required Legal Boilerplate & Trademark Compliance

DraftSage conspicuously displays Riot Games' exact required disclaimer in:
- The persistent footer of the web application (`frontend/src/App.tsx`),
- The in-app Riot Compliance Audit modal (`frontend/src/components/ComplianceModal.tsx`), and
- `README.md`.

> DraftSage isn't endorsed by Riot Games and doesn't reflect the views or opinions of Riot Games or anyone officially involved in producing or managing Riot Games properties. Riot Games, and all associated properties are trademarks or registered trademarks of Riot Games, Inc.

- **No Riot Trademarks in Brand/Domain**: The application name (`DraftSage`) contains no Riot Games, League of Legends, or champion trademarks.
- **No Riot Logo**: Uses a custom original geometric emblem; all champion portraits are loaded exclusively from Riot's official **Data Dragon CDN** (`https://ddragon.leagueoflegends.com`).
- **Distinct Visual Identity**: Does not imitate or closely resemble the League of Legends Client UI.

---

## 2. Official Routes Only — Zero Game Memory Access (Oct 6, 2026 Policy)

DraftSage **never reads or writes game process memory**, **never injects DLLs**, **never modifies game files**, and **never automates mouse/keyboard inputs**.

All game data flows strictly through sanctioned endpoints:

| Data Purpose | Route / Endpoint | Notes |
|---|---|---|
| Player Riot ID → PUUID | Official Riot API: `GET /riot/account/v1/accounts/by-riot-id/{gameName}/{tagLine}` | Uses Riot ID (`GameName#TagLine`). Deprecated `/summoners/by-name/` is blocked in code. |
| Personal Champion Mastery | Official Riot API: `GET /lol/champion-mastery/v4/champion-masteries/by-puuid/{puuid}/top` | Strictly fetches the user's own profile (never hidden teammates). |
| Personal Match History | Official Riot API: `GET /lol/match/v5/matches/by-puuid/{puuid}/ids` & `GET /lol/match/v5/matches/{matchId}` | Excludes Custom matches (`queueId=0`), Arena (`1700`/`1710`), and Brawl (`2300`). Respects HTTP 429 `Retry-After` and caches locally in SQLite. |
| Static Champion Assets | Official Data Dragon: `https://ddragon.leagueoflegends.com` | Cached locally for 24 hours. |
| Aggregate Champion Meta | Official OP.GG MCP Server: `https://mcp-api.op.gg/mcp` | Aggregate champion win/pick/ban rates, counters, and synergies via official MCP API (zero HTML scraping). |
| Live Champ Select Turn State | Local League Client API (LCU) — **Strict Read-Only Allowlist (`GET` only)** | Only the 4 allowlisted endpoints below; zero LCU match-history calls (no Riot API rate-limit bypassing). |
| Active Match Local Champion & Level | Official Riot Live Client Data API: `GET https://127.0.0.1:2999/liveclientdata/allgamedata` | Strictly read-only local active-player champion, level (`3/7/11/15` Mayhem breakpoints), and mode (`KIWI`/`ARAM`). Zero opponent identity/timer tracking and zero game memory reading. |

### Strict Read-Only LCU Endpoint Allowlist

Enforced at runtime in `backend/draftsage/compliance/policy.py` (`assert_lcu_request_compliant`):

1. `GET /lol-gameflow/v1/gameflow-phase` — Detects when the client enters `ChampSelect` vs `Lobby`/`InProgress`.
2. `GET /lol-gameflow/v1/session` — Passed immediately through `extract_gameflow_queue_metadata()` to read **only** non-identifying `queueId`, `gameMode`, `queueName`, and `mapId` (to distinguish Summoner's Rift Draft, ARAM `450`, and ARAM: Mayhem `2400`/`KIWI`); all team/player fields are discarded.
3. `GET /lol-champ-select/v1/session` — Reads current bans, picks, hovers, role assignment, ARAM shared bench champion IDs, and active turn indicator (immediately anonymized).
4. `GET /lol-summoner/v1/current-summoner` — Optional read-only check of the signed-in local user.

Any HTTP method other than `GET` (`POST`, `PUT`, `PATCH`, `DELETE`) or any endpoint outside this allowlist immediately raises `RiotComplianceViolationError`. DraftSage **never** auto-accepts queues, auto-bans, auto-picks, auto-locks, or sends chat messages.

---

## 3. Champion Select Anonymity (Anti-Queue-Dodging Policy)

Riot Games explicitly prohibits de-anonymizing hidden players in Ranked Solo/Duo Champion Select or scouting teammates to encourage dodging.

- Every payload returned from `/lol-champ-select/v1/session` is immediately passed through `anonymize_champ_select_session()` (`backend/draftsage/compliance/policy.py`).
- All identity fields (`summonerName`, `riotId`, `gameName`, `tagLine`, `puuid`, `summonerId`, `accountId`, `obfuscatedPuuid`, `obfuscatedSummonerId`) are **stripped for every non-self slot**.
- Teammates are deterministically rendered as `Ally 1` – `Ally 4` and opponents as `Enemy 1` – `Enemy 5`.
- DraftSage **never** accesses lobby chat participant endpoints (`/chat/v5/participants/champ-select`) and **never** looks up teammates' or enemies' match histories during Champion Select.

---

## 4. Game Integrity & Decision Diversity

Riot Games Game Integrity Policy states:
> *"Products should increase, and not decrease the diversity of game decisions (builds, compositions, characters, decks). Products should not remove game decisions, but may highlight decisions that are important and give multiple choices to help players make good decisions."*
> *"Examples of Unapproved Use Cases: Apps that dictate player decisions."*

DraftSage enforces this both in its LLM JSON schema (`min_length=3, max_length=5`) and in runtime post-validation (`validate_recommendation_bundle`):
- Every turn presents **3 to 5 distinct tactical options** across complementary strategic angles (e.g., *Comfort + Meta*, *Hard Counter*, *Team Synergy*, *Blind-Safe Flex*, or *Keep Current vs Swap from Bench* in ARAM/Mayhem), complete with explicit **tradeoffs** so the player retains full agency.
- Prohibited features are explicitly excluded and statically audited:
  - No Arena or ARAM: Mayhem Augment win rates (Mayhem target augments display only name, qualitative OP.GG grade `S+`/`S`/`A`, and ability description).
  - No MMR / ELO calculator alternatives to Riot's official ranked ladder.
  - No enemy ultimate, ability, or summoner spell cooldown timers.
  - No Brawl or League Classic match aggregation.
  - No advertisements inside Riot properties, no gambling/betting, no crypto/blockchain.

---

## 5. Developer Safety & Secret Hygiene

- `RIOT_API_KEY`, `GEMINI_API_KEY`, and `OPENAI_API_KEY` are never hardcoded in source code or committed to git (`.env` and `config.yaml` are in `.gitignore`).
- All Riot API requests use HTTPS (`https://<region>.api.riotgames.com`, `https://<platform>.api.riotgames.com`).
- Automated compliance check verifies zero `RGAPI-...` keys exist anywhere in tracked files.

---

## 6. Continuous Automated Compliance Verification

DraftSage ships with a runnable compliance auditor (`backend/draftsage/compliance/audit.py`) integrated into `pytest` and GitHub Actions CI:

```bash
python -m draftsage.compliance.audit
```

### Registration Reminder for Public Release

Per Riot Games' Product Registration policy, even apps using only Personal keys or local LCU endpoints must be registered on the [Riot Developer Portal](https://developer.riotgames.com/) before distribution. Use the endpoint manifest and interactive Draft Simulator included in DraftSage as the testable prototype link for Riot's review team.
