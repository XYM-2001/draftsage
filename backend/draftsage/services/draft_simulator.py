"""Interactive Ranked Solo/Duo Draft Simulator for live demo & Riot approval review.

Produces authentic LCU-shaped Champ Select payloads (including intentionally
populated mock teammate identifiers that are immediately scrubbed by the Riot
Compliance Anonymization layer!) so users and Riot reviewers can test auto-push
ban/pick turns without queuing into a live League of Legends match.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from draftsage.services.ddragon import DataDragonService
from draftsage.services.lcu_watcher import DraftState, parse_champ_select_session


@dataclass(frozen=True)
class SimulatorScenario:
    scenario_id: str
    title: str
    role: str
    description: str
    steps: tuple[dict[str, Any], ...]


def _cid(ddragon: DataDragonService, name: str) -> int:
    info = ddragon.get_by_name(name)
    return info.champion_id if info else 0


class DraftSimulator:
    """Drives step-by-step Ranked Solo/Duo Draft scenarios through the exact LCU pipeline."""

    def __init__(self, ddragon: DataDragonService) -> None:
        self.ddragon = ddragon
        self.scenarios = self._build_scenarios()
        self.active_scenario_id: str = "mid_ranked_draft"
        self.step_index: int = 0

    def _build_scenarios(self) -> dict[str, SimulatorScenario]:
        c = lambda name: _cid(self.ddragon, name)

        # Scenario 1: Full Ranked Mid Lane progression (Hover -> YOUR BAN TURN -> Enemy Picks -> YOUR PICK TURN)
        mid_steps = (
            # Step 0: Ban Phase — YOUR TURN TO BAN!
            {
                "label": "Ban Phase — Your Turn to Ban",
                "localPlayerCellId": 2,
                "timer": {"phase": "BAN_PICK", "adjustedTimeLeftInPhase": 27000},
                "bans": {"myTeamBans": [c("Darius"), c("Nautilus")], "theirTeamBans": [c("Vi"), c("Caitlyn")]},
                "myTeam": [
                    {"cellId": 0, "assignedPosition": "top", "championId": 0, "championPickIntent": c("Ornn"), "summonerName": "SecretTopMain", "puuid": "hidden-top"},
                    {"cellId": 1, "assignedPosition": "jungle", "championId": 0, "championPickIntent": c("Jarvan IV"), "summonerName": "SecretJgMain", "puuid": "hidden-jg"},
                    {"cellId": 2, "assignedPosition": "middle", "championId": 0, "championPickIntent": c("Ahri"), "summonerName": "You", "puuid": "self"},
                    {"cellId": 3, "assignedPosition": "bottom", "championId": 0, "championPickIntent": c("Kai'Sa"), "summonerName": "SecretBotMain", "puuid": "hidden-bot"},
                    {"cellId": 4, "assignedPosition": "utility", "championId": 0, "championPickIntent": c("Thresh"), "summonerName": "SecretSupMain", "puuid": "hidden-sup"},
                ],
                "theirTeam": [
                    {"cellId": 5, "assignedPosition": "top", "championId": 0, "summonerName": "EnemyTop"},
                    {"cellId": 6, "assignedPosition": "jungle", "championId": 0, "summonerName": "EnemyJg"},
                    {"cellId": 7, "assignedPosition": "middle", "championId": 0, "summonerName": "EnemyMid"},
                    {"cellId": 8, "assignedPosition": "bottom", "championId": 0, "summonerName": "EnemyBot"},
                    {"cellId": 9, "assignedPosition": "utility", "championId": 0, "summonerName": "EnemySup"},
                ],
                "actions": [
                    [
                        {"id": 101, "actorCellId": 2, "type": "ban", "championId": 0, "completed": False, "isInProgress": True},
                    ]
                ],
            },
            # Step 1: Pick Phase — Waiting on Enemy Mid/Jungle picks
            {
                "label": "Pick Phase — Enemy Drafting",
                "localPlayerCellId": 2,
                "timer": {"phase": "BAN_PICK", "adjustedTimeLeftInPhase": 22000},
                "bans": {
                    "myTeamBans": [c("Darius"), c("Nautilus"), c("Yasuo"), c("Kha'Zix"), c("Draven")],
                    "theirTeamBans": [c("Vi"), c("Caitlyn"), c("Zed"), c("Poppy"), c("Lulu")],
                },
                "myTeam": [
                    {"cellId": 0, "assignedPosition": "top", "championId": c("Ornn"), "summonerName": "SecretTopMain"},
                    {"cellId": 1, "assignedPosition": "jungle", "championId": c("Jarvan IV"), "summonerName": "SecretJgMain"},
                    {"cellId": 2, "assignedPosition": "middle", "championId": 0, "championPickIntent": c("Ahri"), "summonerName": "You"},
                    {"cellId": 3, "assignedPosition": "bottom", "championId": c("Kai'Sa"), "summonerName": "SecretBotMain"},
                    {"cellId": 4, "assignedPosition": "utility", "championId": 0, "championPickIntent": c("Rakan"), "summonerName": "SecretSupMain"},
                ],
                "theirTeam": [
                    {"cellId": 5, "assignedPosition": "top", "championId": c("Aatrox"), "summonerName": "EnemyTop"},
                    {"cellId": 6, "assignedPosition": "jungle", "championId": c("Lee Sin"), "summonerName": "EnemyJg"},
                    {"cellId": 7, "assignedPosition": "middle", "championId": 0, "summonerName": "EnemyMid"},
                    {"cellId": 8, "assignedPosition": "bottom", "championId": c("Jinx"), "summonerName": "EnemyBot"},
                    {"cellId": 9, "assignedPosition": "utility", "championId": 0, "summonerName": "EnemySup"},
                ],
                "actions": [
                    [
                        {"id": 204, "actorCellId": 7, "type": "pick", "championId": 0, "completed": False, "isInProgress": True},
                    ]
                ],
            },
            # Step 2: Pick Phase — Enemy Locked Sylas Mid -> YOUR TURN TO COUNTER-PICK!
            {
                "label": "Pick Phase — Your Turn to Pick (vs Sylas & Lee Sin)",
                "localPlayerCellId": 2,
                "timer": {"phase": "BAN_PICK", "adjustedTimeLeftInPhase": 29000},
                "bans": {
                    "myTeamBans": [c("Darius"), c("Nautilus"), c("Yasuo"), c("Kha'Zix"), c("Draven")],
                    "theirTeamBans": [c("Vi"), c("Caitlyn"), c("Zed"), c("Poppy"), c("Lulu")],
                },
                "myTeam": [
                    {"cellId": 0, "assignedPosition": "top", "championId": c("Ornn"), "summonerName": "SecretTopMain"},
                    {"cellId": 1, "assignedPosition": "jungle", "championId": c("Jarvan IV"), "summonerName": "SecretJgMain"},
                    {"cellId": 2, "assignedPosition": "middle", "championId": 0, "championPickIntent": c("Ahri"), "summonerName": "You"},
                    {"cellId": 3, "assignedPosition": "bottom", "championId": c("Kai'Sa"), "summonerName": "SecretBotMain"},
                    {"cellId": 4, "assignedPosition": "utility", "championId": c("Rakan"), "summonerName": "SecretSupMain"},
                ],
                "theirTeam": [
                    {"cellId": 5, "assignedPosition": "top", "championId": c("Aatrox"), "summonerName": "EnemyTop"},
                    {"cellId": 6, "assignedPosition": "jungle", "championId": c("Lee Sin"), "summonerName": "EnemyJg"},
                    {"cellId": 7, "assignedPosition": "middle", "championId": c("Sylas"), "summonerName": "EnemyMid"},
                    {"cellId": 8, "assignedPosition": "bottom", "championId": c("Jinx"), "summonerName": "EnemyBot"},
                    {"cellId": 9, "assignedPosition": "utility", "championId": c("Thresh"), "summonerName": "EnemySup"},
                ],
                "actions": [
                    [
                        {"id": 209, "actorCellId": 2, "type": "pick", "championId": 0, "completed": False, "isInProgress": True},
                    ]
                ],
            },
            # Step 3: Finalization — All 10 Picks Locked -> 5v5 Team Comp Score!
            {
                "label": "Finalization — All Picks Locked (5v5 Comp Score)",
                "localPlayerCellId": 2,
                "timer": {"phase": "FINALIZATION", "adjustedTimeLeftInPhase": 40000},
                "bans": {
                    "myTeamBans": [c("Darius"), c("Nautilus"), c("Yasuo"), c("Kha'Zix"), c("Draven")],
                    "theirTeamBans": [c("Vi"), c("Caitlyn"), c("Zed"), c("Poppy"), c("Lulu")],
                },
                "myTeam": [
                    {"cellId": 0, "assignedPosition": "top", "championId": c("Ornn"), "summonerName": "SecretTopMain"},
                    {"cellId": 1, "assignedPosition": "jungle", "championId": c("Jarvan IV"), "summonerName": "SecretJgMain"},
                    {"cellId": 2, "assignedPosition": "middle", "championId": c("Ahri"), "summonerName": "You"},
                    {"cellId": 3, "assignedPosition": "bottom", "championId": c("Kai'Sa"), "summonerName": "SecretBotMain"},
                    {"cellId": 4, "assignedPosition": "utility", "championId": c("Rakan"), "summonerName": "SecretSupMain"},
                ],
                "theirTeam": [
                    {"cellId": 5, "assignedPosition": "top", "championId": c("Aatrox"), "summonerName": "EnemyTop"},
                    {"cellId": 6, "assignedPosition": "jungle", "championId": c("Lee Sin"), "summonerName": "EnemyJg"},
                    {"cellId": 7, "assignedPosition": "middle", "championId": c("Sylas"), "summonerName": "EnemyMid"},
                    {"cellId": 8, "assignedPosition": "bottom", "championId": c("Jinx"), "summonerName": "EnemyBot"},
                    {"cellId": 9, "assignedPosition": "utility", "championId": c("Thresh"), "summonerName": "EnemySup"},
                ],
                "actions": [],
            },
        )

        # Scenario 2: Top Lane Counter-Pick vs Enemy Jax & Viego
        top_steps = (
            {
                "label": "Top Ban Phase — Your Turn to Ban",
                "localPlayerCellId": 0,
                "timer": {"phase": "BAN_PICK", "adjustedTimeLeftInPhase": 26000},
                "bans": {"myTeamBans": [c("Zed"), c("Draven")], "theirTeamBans": [c("Ahri"), c("Vi")]},
                "myTeam": [
                    {"cellId": 0, "assignedPosition": "top", "championId": 0, "championPickIntent": c("Aatrox"), "summonerName": "You"},
                    {"cellId": 1, "assignedPosition": "jungle", "championId": 0, "championPickIntent": c("Lillia"), "summonerName": "AllyJg"},
                    {"cellId": 2, "assignedPosition": "middle", "championId": 0, "championPickIntent": c("Orianna"), "summonerName": "AllyMid"},
                    {"cellId": 3, "assignedPosition": "bottom", "championId": 0, "championPickIntent": c("Jinx"), "summonerName": "AllyBot"},
                    {"cellId": 4, "assignedPosition": "utility", "championId": 0, "championPickIntent": c("Lulu"), "summonerName": "AllySup"},
                ],
                "theirTeam": [{"cellId": i, "championId": 0} for i in range(5, 10)],
                "actions": [[{"id": 301, "actorCellId": 0, "type": "ban", "championId": 0, "completed": False, "isInProgress": True}]],
            },
            {
                "label": "Top Pick Phase — Your Turn (vs Jax + Heavy AD)",
                "localPlayerCellId": 0,
                "timer": {"phase": "BAN_PICK", "adjustedTimeLeftInPhase": 28000},
                "bans": {
                    "myTeamBans": [c("Fiora"), c("Zed"), c("Draven"), c("Nautilus"), c("Sylas")],
                    "theirTeamBans": [c("Ahri"), c("Vi"), c("Darius"), c("Caitlyn"), c("Braum")],
                },
                "myTeam": [
                    {"cellId": 0, "assignedPosition": "top", "championId": 0, "summonerName": "You"},
                    {"cellId": 1, "assignedPosition": "jungle", "championId": c("Lee Sin"), "summonerName": "AllyJg"},
                    {"cellId": 2, "assignedPosition": "middle", "championId": c("Orianna"), "summonerName": "AllyMid"},
                    {"cellId": 3, "assignedPosition": "bottom", "championId": c("Miss Fortune"), "summonerName": "AllyBot"},
                    {"cellId": 4, "assignedPosition": "utility", "championId": c("Thresh"), "summonerName": "AllySup"},
                ],
                "theirTeam": [
                    {"cellId": 5, "assignedPosition": "top", "championId": c("Jax")},
                    {"cellId": 6, "assignedPosition": "jungle", "championId": c("Viego")},
                    {"cellId": 7, "assignedPosition": "middle", "championId": c("Yone")},
                    {"cellId": 8, "assignedPosition": "bottom", "championId": c("Kai'Sa")},
                    {"cellId": 9, "assignedPosition": "utility", "championId": c("Rakan")},
                ],
                "actions": [[{"id": 308, "actorCellId": 0, "type": "pick", "championId": 0, "completed": False, "isInProgress": True}]],
            },
        )

        # Scenario 3: Bot Lane Synergy Pick (Lulu Support + Ornn Top vs Kai'Sa/Nautilus)
        bot_steps = (
            {
                "label": "Bot Pick Phase — Your Turn to Pick ADC",
                "localPlayerCellId": 3,
                "timer": {"phase": "BAN_PICK", "adjustedTimeLeftInPhase": 25000},
                "bans": {
                    "myTeamBans": [c("Draven"), c("Zed"), c("Vi"), c("Aatrox"), c("Blitzcrank")],
                    "theirTeamBans": [c("Caitlyn"), c("Orianna"), c("Poppy"), c("Darius"), c("Braum")],
                },
                "myTeam": [
                    {"cellId": 0, "assignedPosition": "top", "championId": c("Ornn")},
                    {"cellId": 1, "assignedPosition": "jungle", "championId": c("Jarvan IV")},
                    {"cellId": 2, "assignedPosition": "middle", "championId": c("Ahri")},
                    {"cellId": 3, "assignedPosition": "bottom", "championId": 0, "summonerName": "You"},
                    {"cellId": 4, "assignedPosition": "utility", "championId": c("Lulu")},
                ],
                "theirTeam": [
                    {"cellId": 5, "assignedPosition": "top", "championId": c("Camille")},
                    {"cellId": 6, "assignedPosition": "jungle", "championId": c("Lee Sin")},
                    {"cellId": 7, "assignedPosition": "middle", "championId": c("Syndra")},
                    {"cellId": 8, "assignedPosition": "bottom", "championId": c("Kai'Sa")},
                    {"cellId": 9, "assignedPosition": "utility", "championId": c("Nautilus")},
                ],
                "actions": [[{"id": 405, "actorCellId": 3, "type": "pick", "championId": 0, "completed": False, "isInProgress": True}]],
            },
        )

        # Scenario 4: Bot Lane Blind/Counter (Enemy revealed Nautilus Support & Lee Sin — Guess Enemy BOT + Synergy w/ Lulu!)
        bot_guess_steps = (
            {
                "label": "Bot Pick Phase — Guess Enemy BOT (Enemy Locked Nautilus + Lee Sin)",
                "localPlayerCellId": 3,
                "timer": {"phase": "BAN_PICK", "adjustedTimeLeftInPhase": 27000},
                "bans": {
                    "myTeamBans": [c("Draven"), c("Zed"), c("Vi"), c("Aatrox"), c("Blitzcrank")],
                    "theirTeamBans": [c("Caitlyn"), c("Orianna"), c("Poppy"), c("Darius"), c("Braum")],
                },
                "myTeam": [
                    {"cellId": 0, "assignedPosition": "top", "championId": c("Ornn")},
                    {"cellId": 1, "assignedPosition": "jungle", "championId": c("Jarvan IV")},
                    {"cellId": 2, "assignedPosition": "middle", "championId": c("Ahri")},
                    {"cellId": 3, "assignedPosition": "bottom", "championId": 0, "summonerName": "You"},
                    {"cellId": 4, "assignedPosition": "utility", "championId": c("Lulu")},
                ],
                # Authentic live LCU shape: enemy assignedPosition is blank AND Enemy BOT hasn't picked yet!
                "theirTeam": [
                    {"cellId": 5, "assignedPosition": "", "championId": c("Aatrox")},
                    {"cellId": 6, "assignedPosition": "", "championId": c("Lee Sin")},
                    {"cellId": 7, "assignedPosition": "", "championId": 0},
                    {"cellId": 8, "assignedPosition": "", "championId": 0},
                    {"cellId": 9, "assignedPosition": "", "championId": c("Nautilus")},
                ],
                "actions": [[{"id": 455, "actorCellId": 3, "type": "pick", "championId": 0, "completed": False, "isInProgress": True}]],
            },
        )

        # Scenario 5: ARAM Champ Select (Shared Bench Swap + 5v5 Howling Abyss Comp Fix)
        aram_steps = (
            {
                "label": "ARAM Champ Select — Shared Bench Swap (Fix Heavy AP & Missing Frontline)",
                "queueId": 450,
                "gameMode": "ARAM",
                "benchEnabled": True,
                "rerollsRemaining": 1,
                "localPlayerCellId": 2,
                "timer": {"phase": "FINALIZATION", "adjustedTimeLeftInPhase": 48000},
                "myTeam": [
                    {"cellId": 0, "assignedPosition": "", "championId": c("Lux"), "summonerName": "AramAlly1"},
                    {"cellId": 1, "assignedPosition": "", "championId": c("Xerath"), "summonerName": "AramAlly2"},
                    {"cellId": 2, "assignedPosition": "", "championId": c("Zed"), "summonerName": "You"},
                    {"cellId": 3, "assignedPosition": "", "championId": c("Ziggs"), "summonerName": "AramAlly3"},
                    {"cellId": 4, "assignedPosition": "", "championId": c("Jinx"), "summonerName": "AramAlly4"},
                ],
                "theirTeam": [{"cellId": i, "assignedPosition": "", "championId": 0} for i in range(5, 10)],
                "benchChampions": [
                    {"championId": c("Amumu"), "isPriority": False},
                    {"championId": c("Ornn"), "isPriority": False},
                    {"championId": c("Seraphine"), "isPriority": False},
                    {"championId": c("Ashe"), "isPriority": False},
                    {"championId": c("Brand"), "isPriority": False},
                    {"championId": c("Malphite"), "isPriority": False},
                ],
                "actions": [],
            },
        )

        # Scenario 6: ARAM: Mayhem (Queue 2400 / KIWI — Bench Pool + Top Augment Synergies)
        aram_mayhem_steps = (
            {
                "label": "ARAM: Mayhem — Bench Swap + High-Roll Augment Targets",
                "queueId": 2400,
                "gameMode": "KIWI",
                "benchEnabled": True,
                "rerollsRemaining": 0,
                "localPlayerCellId": 2,
                "timer": {"phase": "FINALIZATION", "adjustedTimeLeftInPhase": 45000},
                "myTeam": [
                    {"cellId": 0, "assignedPosition": "", "championId": c("Nautilus"), "summonerName": "MayhemAlly1"},
                    {"cellId": 1, "assignedPosition": "", "championId": c("Sona"), "summonerName": "MayhemAlly2"},
                    {"cellId": 2, "assignedPosition": "", "championId": c("Ezreal"), "summonerName": "You"},
                    {"cellId": 3, "assignedPosition": "", "championId": c("Viktor"), "summonerName": "MayhemAlly3"},
                    {"cellId": 4, "assignedPosition": "", "championId": c("Caitlyn"), "summonerName": "MayhemAlly4"},
                ],
                "theirTeam": [{"cellId": i, "assignedPosition": "", "championId": 0} for i in range(5, 10)],
                "benchChampions": [
                    {"championId": c("Jinx"), "isPriority": False},
                    {"championId": c("Swain"), "isPriority": False},
                    {"championId": c("Aurelion Sol"), "isPriority": False},
                    {"championId": c("Tahm Kench"), "isPriority": False},
                    {"championId": c("Brand"), "isPriority": False},
                    {"championId": c("Kog'Maw"), "isPriority": False},
                ],
                "actions": [],
            },
        )

        # Scenario 7: Custom Blank 5v5 Sandbox (Build any draft from scratch)
        blank_steps = (
            {
                "label": "Empty 5v5 Board — Click any slot or ban to build your matchup",
                "localPlayerCellId": 2,
                "timer": {"phase": "BAN_PICK", "adjustedTimeLeftInPhase": 30000},
                "bans": {"myTeamBans": [], "theirTeamBans": []},
                "myTeam": [
                    {"cellId": 0, "assignedPosition": "top", "championId": 0, "summonerName": "AllyTop"},
                    {"cellId": 1, "assignedPosition": "jungle", "championId": 0, "summonerName": "AllyJg"},
                    {"cellId": 2, "assignedPosition": "middle", "championId": 0, "summonerName": "You"},
                    {"cellId": 3, "assignedPosition": "bottom", "championId": 0, "summonerName": "AllyBot"},
                    {"cellId": 4, "assignedPosition": "utility", "championId": 0, "summonerName": "AllySup"},
                ],
                "theirTeam": [
                    {"cellId": 5, "assignedPosition": "top", "championId": 0, "summonerName": "EnemyTop"},
                    {"cellId": 6, "assignedPosition": "jungle", "championId": 0, "summonerName": "EnemyJg"},
                    {"cellId": 7, "assignedPosition": "middle", "championId": 0, "summonerName": "EnemyMid"},
                    {"cellId": 8, "assignedPosition": "bottom", "championId": 0, "summonerName": "EnemyBot"},
                    {"cellId": 9, "assignedPosition": "utility", "championId": 0, "summonerName": "EnemySup"},
                ],
                "actions": [
                    [
                        {"id": 701, "actorCellId": 2, "type": "pick", "championId": 0, "completed": False, "isInProgress": True},
                    ]
                ],
            },
        )

        return {
            "mid_ranked_draft": SimulatorScenario(
                scenario_id="mid_ranked_draft",
                title="Mid Ranked Draft (vs Sylas / Lee Sin)",
                role="MIDDLE",
                description="Full Ranked Solo/Duo draft flow starting on Your Ban Turn, transitioning to Enemy Picks, and auto-pushing Counter-Pick advice vs Sylas & Lee Sin.",
                steps=mid_steps,
            ),
            "top_heavy_ad": SimulatorScenario(
                scenario_id="top_heavy_ad",
                title="Top Draft (vs Jax + Heavy AD)",
                role="TOP",
                description="Ban and Pick scenarios against a skirmish-heavy Jax/Viego/Yone composition where anti-AD frontline and Ornn/Orianna synergy shine.",
                steps=top_steps,
            ),
            "bot_synergy_adc": SimulatorScenario(
                scenario_id="bot_synergy_adc",
                title="Bot Synergy (Lulu vs Kai'Sa / Naut)",
                role="BOTTOM",
                description="Pick an ADC that counters enemy Kai'Sa/Nautilus and maximizes duo synergy with Lulu Support + Ornn/Jarvan IV.",
                steps=bot_steps,
            ),
            "bot_guess_enemy_adc": SimulatorScenario(
                scenario_id="bot_guess_enemy_adc",
                title="Bot Blind Pick (Guess vs Nautilus)",
                role="BOTTOM",
                description="Enemy locked Nautilus & Lee Sin without revealing their BOT yet — DraftSage guesses their likely BOT carry, counters it, and pairs with your Lulu Support.",
                steps=bot_guess_steps,
            ),
            "aram_bench_swap": SimulatorScenario(
                scenario_id="aram_bench_swap",
                title="ARAM Bench Swap (5v5 Comp Fix)",
                role="ARAM",
                description="Howling Abyss ARAM lobby: evaluate your current roll (Zed) vs shared Team Bench (Amumu, Ornn, Seraphine, Ashe, Brand, Malphite) to fix your 5v5 comp.",
                steps=aram_steps,
            ),
            "aram_mayhem_augments": SimulatorScenario(
                scenario_id="aram_mayhem_augments",
                title="ARAM: Mayhem (Bench + Augments)",
                role="ARAM",
                description="ARAM: Mayhem (Queue 2400 / KIWI): rank your current roll vs shared Team Bench by OP.GG ARAM WR, 5v5 comp balance, and top Mayhem Augment synergies.",
                steps=aram_mayhem_steps,
            ),
            "custom_blank_draft": SimulatorScenario(
                scenario_id="custom_blank_draft",
                title="Custom Blank 5v5 Sandbox (Build Any Draft)",
                role="MIDDLE",
                description="Empty 10-slot board with zero bans: click any ally, enemy, or ban slot to build and test any custom Solo Queue matchup.",
                steps=blank_steps,
            ),
        }

    def list_scenarios(self) -> list[dict[str, Any]]:
        return [
            {
                "scenario_id": sc.scenario_id,
                "title": sc.title,
                "role": sc.role,
                "game_mode": (
                    "aram_mayhem"
                    if sc.scenario_id == "aram_mayhem_augments"
                    else ("aram" if sc.scenario_id == "aram_bench_swap" else "draft")
                ),
                "description": sc.description,
                "step_count": len(sc.steps),
            }
            for sc in self.scenarios.values()
        ]

    def current_state(self) -> DraftState:
        sc = self.scenarios[self.active_scenario_id]
        step = sc.steps[self.step_index % len(sc.steps)]
        return parse_champ_select_session(
            step,
            ddragon=self.ddragon,
            default_role=sc.role,
            source="simulator",
            scenario_name=f"{sc.title} · {step['label']}",
            queue_id=int(step.get("queueId", 0) or 0),
            raw_game_mode=str(step.get("gameMode", "") or ""),
        )

    def select_scenario(self, scenario_id: str, step_index: int = 0) -> DraftState:
        if scenario_id not in self.scenarios:
            raise KeyError(f"Unknown simulator scenario: {scenario_id}")
        self.active_scenario_id = scenario_id
        sc = self.scenarios[scenario_id]
        self.step_index = max(0, min(step_index, len(sc.steps) - 1))
        return self.current_state()

    def next_step(self) -> DraftState:
        sc = self.scenarios[self.active_scenario_id]
        self.step_index = (self.step_index + 1) % len(sc.steps)
        return self.current_state()

    def prev_step(self) -> DraftState:
        sc = self.scenarios[self.active_scenario_id]
        self.step_index = (self.step_index - 1) % len(sc.steps)
        return self.current_state()
