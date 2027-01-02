"""Tests for DraftSage v0.5.19: Antigravity CLI token limit controls & post-ban/pick Team Comp Scoring."""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from draftsage.api.app import create_app
from draftsage.config import AppConfig, SecretStore, load_config
from draftsage.services.comp_scorer import score_team_comps, should_score_comp
from draftsage.services.ddragon import DataDragonService
from draftsage.services.draft_simulator import DraftSimulator
from draftsage.services.lcu_watcher import DraftSlot, DraftState
from draftsage.services.opgg_mcp import ChampionMetaStats, MatchupEdge, OpggMcpClient, SynergyEdge
from draftsage.services.playstyle import PlaystyleAxes, PlayerPlaystyleProfile
from draftsage.services.riot_api import ChampionMasterySummary, PlayerProfile, RecentChampionPerf


class _StaticOpggStub(OpggMcpClient):
    """Deterministic in-memory OP.GG stub with zero network access."""

    def __init__(self, all_roles: dict[str, list[ChampionMetaStats]]) -> None:
        super().__init__(mcp_url="http://127.0.0.1:1/offline")
        self._all_roles = all_roles

    async def get_all_roles_meta(self, force_refresh: bool = False) -> dict[str, list[ChampionMetaStats]]:
        return {k: [m.model_copy(deep=True) for m in v] for k, v in self._all_roles.items()}

    async def get_champion_analysis(self, champion_name: str, role: str) -> ChampionMetaStats | None:
        for m in self._all_roles.get(role.upper(), []):
            if m.champion_name.lower() == champion_name.lower():
                return m.model_copy(deep=True)
        return None

    async def get_champion_synergies(
        self, champion_name: str, my_role: str, target_role: str
    ) -> list[SynergyEdge]:
        stat = await self.get_champion_analysis(champion_name, my_role)
        return list(stat.synergies) if stat else []


def _make_draft(
    my_picks: list[tuple[str, str]],
    enemy_picks: list[tuple[str, str]],
    ddragon: DataDragonService,
    *,
    phase: str = "FINALIZATION",
    game_mode: str = "draft",
    self_idx: int = 2,
) -> DraftState:
    def _build(picks: list[tuple[str, str]], start_cell: int, is_my: bool) -> list[DraftSlot]:
        slots: list[DraftSlot] = []
        for idx, (cname, role) in enumerate(picks):
            info = ddragon.get_by_name(cname) if cname else None
            slots.append(
                DraftSlot(
                    cell_id=start_cell + idx,
                    display_label=("You" if (is_my and idx == self_idx) else f"{'Ally' if is_my else 'Enemy'} {idx + 1}"),
                    is_self=(is_my and idx == self_idx),
                    assigned_role=role,
                    champion_id=info.champion_id if info else 0,
                    champion_name=info.name if info else cname,
                    champion_key=info.key if info else "",
                    locked_in=bool(cname),
                )
            )
        return slots

    return DraftState(
        source="simulator",
        game_mode=game_mode,  # type: ignore[arg-type]
        phase=phase,
        local_role=my_picks[self_idx][1] if len(my_picks) > self_idx else "MIDDLE",
        my_team=_build(my_picks, 0, True),
        their_team=_build(enemy_picks, 5, False),
    )


def _baseline_meta() -> dict[str, list[ChampionMetaStats]]:
    return {
        "TOP": [
            ChampionMetaStats(champion_name="Ornn", role="TOP", win_rate=51.8, pick_rate=6.0),
            ChampionMetaStats(champion_name="Aatrox", role="TOP", win_rate=50.1, pick_rate=8.0),
            ChampionMetaStats(champion_name="Jax", role="TOP", win_rate=50.4, pick_rate=7.0),
            ChampionMetaStats(champion_name="Tryndamere", role="TOP", win_rate=48.0, pick_rate=3.0),
        ],
        "JUNGLE": [
            ChampionMetaStats(
                champion_name="Jarvan IV",
                role="JUNGLE",
                win_rate=51.5,
                pick_rate=7.0,
                synergies=[SynergyEdge(ally="Ahri", win_rate=55.5, synergy_delta=3.2)],
            ),
            ChampionMetaStats(champion_name="Lee Sin", role="JUNGLE", win_rate=49.2, pick_rate=12.0),
            ChampionMetaStats(champion_name="Zed", role="JUNGLE", win_rate=47.2, pick_rate=2.0),
        ],
        "MIDDLE": [
            ChampionMetaStats(
                champion_name="Ahri",
                role="MIDDLE",
                win_rate=52.3,
                pick_rate=11.0,
                strong_against=[MatchupEdge(opponent="Sylas", win_rate=54.6, delta=3.5)],
                synergies=[SynergyEdge(ally="Jarvan IV", win_rate=55.5, synergy_delta=3.2)],
            ),
            ChampionMetaStats(
                champion_name="Sylas",
                role="MIDDLE",
                win_rate=49.6,
                pick_rate=9.0,
                weak_against=[MatchupEdge(opponent="Ahri", win_rate=45.4, delta=-3.5)],
            ),
            ChampionMetaStats(champion_name="Yasuo", role="MIDDLE", win_rate=48.8, pick_rate=8.0),
        ],
        "BOTTOM": [
            ChampionMetaStats(
                champion_name="Kai'Sa",
                role="BOTTOM",
                win_rate=51.0,
                pick_rate=18.0,
                synergies=[SynergyEdge(ally="Rakan", win_rate=55.0, synergy_delta=2.8)],
            ),
            ChampionMetaStats(champion_name="Jinx", role="BOTTOM", win_rate=51.2, pick_rate=12.0),
            ChampionMetaStats(champion_name="Draven", role="BOTTOM", win_rate=49.4, pick_rate=5.0),
        ],
        "UTILITY": [
            ChampionMetaStats(
                champion_name="Rakan",
                role="UTILITY",
                win_rate=52.0,
                pick_rate=8.0,
                synergies=[SynergyEdge(ally="Kai'Sa", win_rate=55.0, synergy_delta=2.8)],
            ),
            ChampionMetaStats(champion_name="Thresh", role="UTILITY", win_rate=50.3, pick_rate=11.0),
            ChampionMetaStats(champion_name="Senna", role="UTILITY", win_rate=49.0, pick_rate=6.0),
        ],
    }


def test_load_config_antigravity_budget_default_and_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_path = tmp_path / "config.yaml"
    monkeypatch.delenv("DRAFTSAGE_ANTIGRAVITY_SOFT_TOKEN_BUDGET", raising=False)
    default_cfg = load_config(cfg_path)
    assert default_cfg.llm.providers["antigravity_cli"].soft_token_budget == 500000

    monkeypatch.setenv("DRAFTSAGE_ANTIGRAVITY_SOFT_TOKEN_BUDGET", "0")
    unlimited_cfg = load_config(cfg_path)
    assert unlimited_cfg.llm.providers["antigravity_cli"].soft_token_budget == 0

    monkeypatch.setenv("DRAFTSAGE_ANTIGRAVITY_SOFT_TOKEN_BUDGET", "275000")
    custom_cfg = load_config(cfg_path)
    assert custom_cfg.llm.providers["antigravity_cli"].soft_token_budget == 275000


def test_put_config_raises_or_disables_agy_budget_and_resets_tokens(tmp_path: Path) -> None:
    cfg = AppConfig(data_dir=str(tmp_path))
    cfg.llm.providers["antigravity_cli"].soft_token_budget = 150000
    app = create_app(config=cfg, secrets=SecretStore(), cache_path=tmp_path / "c.db", start_lcu=False)
    state = app.state.container
    state.router._session_tokens["antigravity_cli"] = 180000
    state.router._emitted_budget_events.add(("antigravity_cli", "2027-01-01", "soft_budget_exceeded"))
    assert state.router._budget_block_reason("antigravity_cli")

    with TestClient(app) as client:
        # 1. Raising cap immediately unblocks WITHOUT zeroing session tokens
        r1 = client.put(
            "/api/config",
            json={
                "llm": {"providers": {"antigravity_cli": {"soft_token_budget": 500000}}},
                "persist": False,
            },
        )
        assert r1.status_code == 200
        assert r1.json()["config"]["llm"]["providers"]["antigravity_cli"]["soft_token_budget"] == 500000
        assert state.router._session_tokens["antigravity_cli"] == 180000
        assert state.router._budget_block_reason("antigravity_cli") == ""
        assert not any(k[0] == "antigravity_cli" for k in state.router._emitted_budget_events)

        # 2. Lowering cap below usage blocks again; setting 0 (unlimited) unblocks immediately
        r2 = client.put(
            "/api/config",
            json={
                "llm": {"providers": {"antigravity_cli": {"soft_token_budget": 100000}}},
                "persist": False,
            },
        )
        assert r2.status_code == 200
        assert state.router._budget_block_reason("antigravity_cli")

        r3 = client.put(
            "/api/config",
            json={
                "llm": {"providers": {"antigravity_cli": {"soft_token_budget": 0}}},
                "persist": False,
            },
        )
        assert r3.status_code == 200
        assert state.router._budget_block_reason("antigravity_cli") == ""
        assert state.router._session_tokens["antigravity_cli"] == 180000

        # 3. Targeted reset clears antigravity_cli session tokens without touching gemini_api
        state.router._session_tokens["gemini_api"] = 12345
        r4 = client.post("/api/providers/reset", json={"provider_id": "antigravity_cli"})
        assert r4.status_code == 200
        assert state.router._session_tokens["antigravity_cli"] == 0
        assert state.router._session_tokens["gemini_api"] == 12345

        # 4. Empty body reset clears all providers (backward compatible)
        state.router._session_tokens["antigravity_cli"] = 999
        r5 = client.post("/api/providers/reset")
        assert r5.status_code == 200
        assert state.router._session_tokens.get("antigravity_cli", 0) == 0
        assert state.router._session_tokens.get("gemini_api", 0) == 0


def test_should_score_comp_gating() -> None:
    dd = DataDragonService(cache=None)
    my_5 = [("Ornn", "TOP"), ("Jarvan IV", "JUNGLE"), ("Ahri", "MIDDLE"), ("Kai'Sa", "BOTTOM"), ("Rakan", "UTILITY")]
    en_5 = [("Aatrox", "TOP"), ("Lee Sin", "JUNGLE"), ("Sylas", "MIDDLE"), ("Jinx", "BOTTOM"), ("Thresh", "UTILITY")]

    assert should_score_comp(_make_draft(my_5[:2], en_5[:2], dd, phase="BAN_PICK")) is False
    assert should_score_comp(_make_draft(my_5, en_5, dd, phase="FINALIZATION", game_mode="aram")) is False
    assert should_score_comp(_make_draft(my_5, en_5, dd, phase="FINALIZATION", game_mode="aram_mayhem")) is False
    assert should_score_comp(_make_draft(my_5, en_5, dd, phase="FINALIZATION")) is True
    assert should_score_comp(_make_draft(my_5, en_5, dd, phase="GAME_STARTING")) is True
    assert should_score_comp(_make_draft(my_5, en_5, dd, phase="BAN_PICK")) is True


@pytest.mark.asyncio
async def test_score_team_comps_symmetry_and_factors() -> None:
    dd = DataDragonService(cache=None)
    opgg = _StaticOpggStub(_baseline_meta())

    strong = [("Ornn", "TOP"), ("Jarvan IV", "JUNGLE"), ("Ahri", "MIDDLE"), ("Kai'Sa", "BOTTOM"), ("Rakan", "UTILITY")]
    weak_ad = [("Tryndamere", "TOP"), ("Zed", "JUNGLE"), ("Yasuo", "MIDDLE"), ("Draven", "BOTTOM"), ("Senna", "UTILITY")]
    enemy_mid = [("Aatrox", "TOP"), ("Lee Sin", "JUNGLE"), ("Sylas", "MIDDLE"), ("Jinx", "BOTTOM"), ("Thresh", "UTILITY")]

    # 1. Exact symmetry when swapping my_team and their_team with no real profile
    d_fwd = _make_draft(strong, enemy_mid, dd)
    d_rev = _make_draft(enemy_mid, strong, dd)
    sc_fwd = await score_team_comps(d_fwd, dd, opgg, profile=None, fetch_live_matchups=True)
    sc_rev = await score_team_comps(d_rev, dd, opgg, profile=None, fetch_live_matchups=True)

    assert sc_fwd.my_team.score == sc_rev.enemy_team.score
    assert sc_fwd.enemy_team.score == sc_rev.my_team.score
    assert sc_fwd.edge_score == -sc_rev.edge_score
    assert sc_fwd.personal_delta == 0.0
    assert sc_fwd.my_team.matchup_score - 70 == -(sc_fwd.enemy_team.matchup_score - 70)

    # 2. Strong balanced synergy comp clearly beats skewed low-CC all-AD comp (symmetrically!)
    sc_good = await score_team_comps(_make_draft(strong, weak_ad, dd), dd, opgg, fetch_live_matchups=True)
    sc_good_rev = await score_team_comps(_make_draft(weak_ad, strong, dd), dd, opgg, fetch_live_matchups=True)
    assert sc_good.my_team.score > sc_good.enemy_team.score
    assert sc_good.my_team.structure_score > sc_good.enemy_team.structure_score
    assert sc_good.my_team.synergy_score > sc_good.enemy_team.synergy_score
    assert sc_good.my_team.win_rate_score > sc_good.enemy_team.win_rate_score
    assert sc_good.my_team.score == sc_good_rev.enemy_team.score
    assert sc_good.enemy_team.score == sc_good_rev.my_team.score
    assert sc_good.enemy_team.structure_score == sc_good_rev.my_team.structure_score
    assert any("skew" in w.lower() for w in sc_good.enemy_team.warnings)
    assert any("skew" in w.lower() for w in sc_good_rev.my_team.warnings)

    # 3. demo_profile has zero personal effect
    demo = PlayerProfile(
        riot_id="Demo#NA1",
        game_name="Demo",
        tag_line="NA1",
        platform="na1",
        region="americas",
        puuid="demo",
        data_source="demo_profile",
        masteries=[
            ChampionMasterySummary(
                champion_id=103, champion_name="Ahri", champion_key="Ahri", icon_url="", mastery_level=30, mastery_points=500000
            )
        ],
    )
    sc_demo = await score_team_comps(d_fwd, dd, opgg, profile=demo, fetch_live_matchups=True)
    assert sc_demo.personal_delta == 0.0
    assert sc_demo.my_team.score == sc_fwd.my_team.score

    # 4. Real personal profile boosts ONLY my_team (and ignores enemy/teammate champions)
    now_ms = int(time.time() * 1000)
    real_prof = PlayerProfile(
        riot_id="Real#NA1",
        game_name="Real",
        tag_line="NA1",
        platform="na1",
        region="americas",
        puuid="real-puuid",
        data_source="riot_api",
        masteries=[
            ChampionMasterySummary(
                champion_id=103,
                champion_name="Ahri",
                champion_key="Ahri",
                icon_url="",
                mastery_level=35,
                mastery_points=320000,
                last_play_time=now_ms - 86_400_000,
            ),
            ChampionMasterySummary(
                champion_id=517,
                champion_name="Sylas",
                champion_key="Sylas",
                icon_url="",
                mastery_level=20,
                mastery_points=400000,
                last_play_time=now_ms - 86_400_000,
            ),
        ],
        recent_champions=[
            RecentChampionPerf(
                champion_id=103,
                champion_name="Ahri",
                champion_key="Ahri",
                icon_url="",
                games=18,
                wins=13,
                losses=5,
                win_rate=72.2,
                avg_kills=7.2,
                avg_deaths=3.1,
                avg_assists=8.4,
                kda=5.0,
                avg_cs_per_min=7.8,
                primary_role="MIDDLE",
                recent_streak="W4",
            )
        ],
        playstyle=PlayerPlaystyleProfile(
            confidence=0.8,
            overall_axes=PlaystyleAxes(teamfight=0.8, roam=0.7),
        ),
    )
    sc_real = await score_team_comps(d_fwd, dd, opgg, profile=real_prof, fetch_live_matchups=True)
    assert sc_real.personal_delta > 0.0
    assert sc_real.personal_champion == "Ahri"
    assert "Ahri" in sc_real.personal_note
    assert sc_real.enemy_team.score == sc_fwd.enemy_team.score
    assert sc_real.my_team.score >= sc_fwd.my_team.score

    await opgg.aclose()


def test_simulator_step3_and_comp_score_endpoint(tmp_path: Path) -> None:
    cfg = AppConfig(data_dir=str(tmp_path))
    app = create_app(config=cfg, secrets=SecretStore(), cache_path=tmp_path / "c.db", start_lcu=False)
    dd = app.state.container.ddragon
    sim = DraftSimulator(dd)
    step3 = sim.select_scenario("mid_ranked_draft", 3)
    assert step3.phase == "FINALIZATION"
    assert sum(1 for s in step3.my_team if s.champion_name) == 5
    assert sum(1 for s in step3.their_team if s.champion_name) == 5

    with TestClient(app) as client:
        sel = client.post(
            "/api/simulator/select",
            json={"scenario_id": "mid_ranked_draft", "step_index": 3, "auto_recommend": False},
        )
        assert sel.status_code == 200
        ds = sel.json()["draft_state"]
        assert ds["comp_scorecard"] is not None
        sc = ds["comp_scorecard"]
        assert 20 <= sc["my_team"]["score"] <= 99
        assert 20 <= sc["enemy_team"]["score"] <= 99

        ep = client.get("/api/draft/comp-score")
        assert ep.status_code == 200
        ep_sc = ep.json()["comp_scorecard"]
        assert ep_sc is not None
        assert ep_sc["my_team"]["score"] == sc["my_team"]["score"]
        assert ep_sc["enemy_team"]["score"] == sc["enemy_team"]["score"]
