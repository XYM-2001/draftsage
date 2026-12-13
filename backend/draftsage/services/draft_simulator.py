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

        return {
            "mid_ranked_draft": SimulatorScenario(
                scenario_id="mid_ranked_draft",
                title="Mid Lane Ranked Draft (Ban -> Enemy Lock -> Counter-Pick)",
                role="MIDDLE",
                description="Full Ranked Solo/Duo draft flow starting on Your Ban Turn, transitioning to Enemy Picks, and auto-pushing Counter-Pick advice vs Sylas & Lee Sin.",
                steps=mid_steps,
            ),
            "top_heavy_ad": SimulatorScenario(
                scenario_id="top_heavy_ad",
                title="Top Lane Draft (vs Jax + Heavy AD Comp)",
                role="TOP",
                description="Ban and Pick scenarios against a skirmish-heavy Jax/Viego/Yone composition where anti-AD frontline and Ornn/Orianna synergy shine.",
                steps=top_steps,
            ),
            "bot_synergy_adc": SimulatorScenario(
                scenario_id="bot_synergy_adc",
                title="Bot Lane Synergy Pick (Ornn + Lulu vs Dive)",
                role="BOTTOM",
                description="Pick an ADC that capitalizes on Ornn + Lulu peel and outscales enemy Kai'Sa/Nautilus dive.",
                steps=bot_steps,
            ),
        }

    def list_scenarios(self) -> list[dict[str, Any]]:
        return [
            {
                "scenario_id": sc.scenario_id,
                "title": sc.title,
                "role": sc.role,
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
