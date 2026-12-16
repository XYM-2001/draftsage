"""Regression tests for ban-aware enemy role inference, ban-clue pick prediction, and Windows auto-updater fixes."""

from __future__ import annotations

import asyncio
import hashlib
import subprocess
import zipfile
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import pytest

from draftsage.agent.draft_agent import DraftAdvisorAgent
from draftsage.config import AppConfig, SecretStore, UpdateConfig
from draftsage.llm.router import LLMRouter
from draftsage.services.ddragon import DataDragonService
from draftsage.services.lcu_watcher import (
    DraftSlot,
    DraftState,
    infer_team_role_assignments,
    parse_champ_select_session,
)
from draftsage.services.opgg_mcp import ChampionMetaStats, MatchupEdge, OpggMcpClient, SynergyEdge
from draftsage.services.riot_api import build_demo_player_profile
from draftsage.services.updater import AutoUpdater, validate_download_url


def _cid(dd: DataDragonService, name: str) -> int:
    info = dd.get_by_name(name)
    assert info is not None, f"Missing Data Dragon champion: {name}"
    return info.champion_id


def test_lcu_parser_tracks_per_slot_bans_and_infers_enemy_roles_before_picks() -> None:
    """In Ranked Solo/Duo LCU payloads, enemy assignedPosition is blank, but actions link each ban to actorCellId."""
    dd = DataDragonService()
    raw_session = {
        "localPlayerCellId": 0,
        "timer": {"phase": "BAN_PICK", "adjustedTimeLeftInPhase": 25000},
        "bans": {
            "myTeamBans": [_cid(dd, "Jax"), _cid(dd, "Viego"), _cid(dd, "Syndra"), _cid(dd, "Draven"), _cid(dd, "Lulu")],
            "theirTeamBans": [_cid(dd, "Darius"), _cid(dd, "Lee Sin"), _cid(dd, "Ahri"), _cid(dd, "Caitlyn"), _cid(dd, "Thresh")],
        },
        "myTeam": [
            {"cellId": 0, "assignedPosition": "top", "championId": 0, "summonerName": "You"},
            {"cellId": 1, "assignedPosition": "jungle", "championId": 0, "summonerName": "SecretJg"},
            {"cellId": 2, "assignedPosition": "middle", "championId": 0, "summonerName": "SecretMid"},
            {"cellId": 3, "assignedPosition": "bottom", "championId": 0, "summonerName": "SecretBot"},
            {"cellId": 4, "assignedPosition": "utility", "championId": 0, "summonerName": "SecretSup"},
        ],
        "theirTeam": [
            {"cellId": 5, "assignedPosition": "", "championId": 0, "summonerName": "EnemyTopName"},
            {"cellId": 6, "assignedPosition": "", "championId": 0, "summonerName": "EnemyJgName"},
            {"cellId": 7, "assignedPosition": "", "championId": 0, "summonerName": "EnemyMidName"},
            {"cellId": 8, "assignedPosition": "", "championId": 0, "summonerName": "EnemyBotName"},
            {"cellId": 9, "assignedPosition": "", "championId": 0, "summonerName": "EnemySupName"},
        ],
        "actions": [
            [
                {"id": 1, "actorCellId": 5, "type": "ban", "championId": _cid(dd, "Darius"), "completed": True, "isInProgress": False},
                {"id": 2, "actorCellId": 6, "type": "ban", "championId": _cid(dd, "Lee Sin"), "completed": True, "isInProgress": False},
                {"id": 3, "actorCellId": 7, "type": "ban", "championId": _cid(dd, "Ahri"), "completed": True, "isInProgress": False},
                {"id": 4, "actorCellId": 8, "type": "ban", "championId": _cid(dd, "Caitlyn"), "completed": True, "isInProgress": False},
                {"id": 5, "actorCellId": 9, "type": "ban", "championId": _cid(dd, "Thresh"), "completed": True, "isInProgress": False},
            ],
            [
                {"id": 6, "actorCellId": 0, "type": "pick", "championId": 0, "completed": False, "isInProgress": True},
            ],
        ],
    }

    state = parse_champ_select_session(raw_session, dd, default_role="TOP", source="lcu")
    assert state.anonymized is True
    by_cell = {s.cell_id: s for s in state.their_team}
    assert by_cell[5].display_label == "Enemy 1"
    assert by_cell[5].banned_champion_name == "Darius"
    assert by_cell[5].inferred_role == "TOP"
    assert by_cell[6].banned_champion_name == "Lee Sin"
    assert by_cell[6].inferred_role == "JUNGLE"
    assert by_cell[7].banned_champion_name == "Ahri"
    assert by_cell[7].inferred_role == "MIDDLE"
    assert by_cell[8].banned_champion_name == "Caitlyn"
    assert by_cell[8].inferred_role == "BOTTOM"
    assert by_cell[9].banned_champion_name == "Thresh"
    assert by_cell[9].inferred_role == "UTILITY"

    ban_actors = {b.champion_name: b.actor_cell_id for b in state.their_bans}
    assert ban_actors["Darius"] == 5
    assert ban_actors["Caitlyn"] == 8


def test_ban_aware_joint_role_inference_resolves_flex_picks_and_protects_against_offrole_bans() -> None:
    dd = DataDragonService()
    all_roles_meta = {
        "TOP": [
            ChampionMetaStats(champion_name="Aurora", role="TOP", pick_rate=5.2, win_rate=51.0),
            ChampionMetaStats(champion_name="Darius", role="TOP", pick_rate=8.5, win_rate=51.2),
            ChampionMetaStats(champion_name="Malphite", role="TOP", pick_rate=6.0, win_rate=51.5),
        ],
        "JUNGLE": [
            ChampionMetaStats(champion_name="Lee Sin", role="JUNGLE", pick_rate=11.0, win_rate=50.5),
        ],
        "MIDDLE": [
            ChampionMetaStats(champion_name="Aurora", role="MIDDLE", pick_rate=4.6, win_rate=51.3),
            ChampionMetaStats(champion_name="Ziggs", role="MIDDLE", pick_rate=3.2, win_rate=50.8),
            ChampionMetaStats(champion_name="Orianna", role="MIDDLE", pick_rate=6.8, win_rate=50.9),
        ],
        "BOTTOM": [
            ChampionMetaStats(champion_name="Ziggs", role="BOTTOM", pick_rate=2.4, win_rate=52.1),
            ChampionMetaStats(champion_name="Caitlyn", role="BOTTOM", pick_rate=13.0, win_rate=50.6),
            ChampionMetaStats(champion_name="Jinx", role="BOTTOM", pick_rate=15.0, win_rate=51.8),
        ],
        "UTILITY": [
            ChampionMetaStats(champion_name="Thresh", role="UTILITY", pick_rate=9.5, win_rate=50.8),
        ],
    }

    # Case 1: Enemy 4 banned Caitlyn (BOT) and locked Ziggs (MID/BOT flex where MID PR > BOT PR!)
    slots_flex_self_ban = [
        DraftSlot(cell_id=5, display_label="Enemy 1"),
        DraftSlot(cell_id=6, display_label="Enemy 2"),
        DraftSlot(cell_id=7, display_label="Enemy 3"),
        DraftSlot(cell_id=8, display_label="Enemy 4", champion_name="Ziggs", banned_champion_name="Caitlyn"),
        DraftSlot(cell_id=9, display_label="Enemy 5"),
    ]
    res1 = infer_team_role_assignments(slots_flex_self_ban, dd, all_roles_meta)
    assert res1["BOTTOM"]["champion"] == "Ziggs"
    assert res1["BOTTOM"]["source"] == "inferred_pick_and_ban"
    assert "Caitlyn" in res1["BOTTOM"]["reason"]

    # Case 2: Enemy 1 banned Darius (unpicked!), Enemy 2 locked Aurora (TOP PR 5.2 > MID PR 4.6) with no ban.
    # Joint 5-slot optimization must place Enemy 1 -> TOP and push Aurora -> MIDDLE!
    slots_joint_elim = [
        DraftSlot(cell_id=5, display_label="Enemy 1", banned_champion_name="Darius"),
        DraftSlot(cell_id=6, display_label="Enemy 2", champion_name="Aurora"),
        DraftSlot(cell_id=7, display_label="Enemy 3"),
        DraftSlot(cell_id=8, display_label="Enemy 4"),
        DraftSlot(cell_id=9, display_label="Enemy 5"),
    ]
    res2 = infer_team_role_assignments(slots_joint_elim, dd, all_roles_meta)
    assert res2["TOP"]["cell_id"] == 5
    assert res2["TOP"]["source"] == "inferred_from_ban"
    assert res2["MIDDLE"]["champion"] == "Aurora"

    # Case 3: Cross-role comfort ban safety — a Jinx player who banned Darius MUST still resolve to BOTTOM!
    slots_cross_ban = [
        DraftSlot(cell_id=5, display_label="Enemy 1"),
        DraftSlot(cell_id=6, display_label="Enemy 2"),
        DraftSlot(cell_id=7, display_label="Enemy 3"),
        DraftSlot(cell_id=8, display_label="Enemy 4", champion_name="Jinx", banned_champion_name="Darius"),
        DraftSlot(cell_id=9, display_label="Enemy 5"),
    ]
    res3 = infer_team_role_assignments(slots_cross_ban, dd, all_roles_meta)
    assert res3["BOTTOM"]["champion"] == "Jinx"
    assert "TOP" not in res3 or res3["TOP"]["champion"] != "Jinx"

    # Case 4: Process of elimination — 4 locked roles determine the 5th unpicked slot even with no ban!
    slots_elim = [
        DraftSlot(cell_id=5, display_label="Enemy 1", champion_name="Malphite"),
        DraftSlot(cell_id=6, display_label="Enemy 2", champion_name="Lee Sin"),
        DraftSlot(cell_id=7, display_label="Enemy 3", champion_name="Orianna"),
        DraftSlot(cell_id=8, display_label="Enemy 4"),
        DraftSlot(cell_id=9, display_label="Enemy 5", champion_name="Thresh"),
    ]
    res4 = infer_team_role_assignments(slots_elim, dd, all_roles_meta)
    assert res4["BOTTOM"]["cell_id"] == 8
    assert res4["BOTTOM"]["source"] == "inferred_by_elimination"


@pytest.mark.asyncio
async def test_enemy_ban_clue_drives_unpicked_lane_prediction_and_duo_confirmation() -> None:
    """When enemy TOP bans Malphite (who counters Jax & Fiora), DraftSage predicts Jax/Fiora as likely TOP picks."""
    dd = DataDragonService()
    profile = build_demo_player_profile(ddragon=dd, preferred_role="TOP")
    cfg = AppConfig()
    cfg.llm.provider_order = ["statistical_fallback"]
    router = LLMRouter(cfg, SecretStore())
    opgg = OpggMcpClient(mcp_url="http://127.0.0.1:1/unreachable", ranking_priority="win_rate")

    top_meta = [
        ChampionMetaStats(
            champion_name="Malphite",
            role="TOP",
            tier=1,
            win_rate=52.1,
            win_rate_rank=2,
            pick_rate=7.0,
            strong_against=[
                MatchupEdge(opponent="Jax", win_rate=55.4, delta=4.8),
                MatchupEdge(opponent="Fiora", win_rate=54.6, delta=3.9),
            ],
        ),
        ChampionMetaStats(
            champion_name="Jax",
            role="TOP",
            tier=1,
            win_rate=51.4,
            win_rate_rank=4,
            pick_rate=9.2,
            weak_against=[MatchupEdge(opponent="Malphite", win_rate=44.6, delta=-4.8)],
        ),
        ChampionMetaStats(
            champion_name="Fiora",
            role="TOP",
            tier=2,
            win_rate=51.2,
            win_rate_rank=5,
            pick_rate=6.8,
            weak_against=[MatchupEdge(opponent="Malphite", win_rate=45.4, delta=-3.9)],
        ),
        ChampionMetaStats(champion_name="Aatrox", role="TOP", tier=1, win_rate=50.9, win_rate_rank=6, pick_rate=11.0),
        ChampionMetaStats(champion_name="Ornn", role="TOP", tier=2, win_rate=51.5, win_rate_rank=3, pick_rate=5.0),
        ChampionMetaStats(champion_name="Garen", role="TOP", tier=2, win_rate=52.3, win_rate_rank=1, pick_rate=7.5),
    ]

    async def _mock_role_meta(role: str, include_low_pick_rate: bool = False) -> list[ChampionMetaStats]:
        return top_meta if role.upper() == "TOP" else []

    async def _mock_all_roles() -> dict[str, list[ChampionMetaStats]]:
        return {"TOP": top_meta, "JUNGLE": [], "MIDDLE": [], "BOTTOM": [], "UTILITY": []}

    opgg.get_role_meta = _mock_role_meta  # type: ignore[method-assign]
    opgg.get_all_roles_meta = _mock_all_roles  # type: ignore[method-assign]
    agent = DraftAdvisorAgent(dd, opgg, router)

    draft = DraftState(
        source="lcu",
        lcu_connected=True,
        gameflow_phase="ChampSelect",
        game_mode="draft",
        phase="BAN_PICK",
        my_side="blue",
        local_cell_id=0,
        local_role="TOP",
        is_my_turn=True,
        turn_action_type="pick",
        my_team=[
            DraftSlot(cell_id=0, display_label="You", is_self=True, assigned_role="TOP", is_acting_now=True, action_type="pick"),
            DraftSlot(cell_id=1, display_label="Ally 1", assigned_role="JUNGLE", champion_name="Lee Sin", locked_in=True),
            DraftSlot(cell_id=2, display_label="Ally 2", assigned_role="MIDDLE", champion_name="Orianna", locked_in=True),
            DraftSlot(cell_id=3, display_label="Ally 3", assigned_role="BOTTOM"),
            DraftSlot(cell_id=4, display_label="Ally 4", assigned_role="UTILITY"),
        ],
        their_team=[
            # Enemy 1 banned Malphite -> inferred enemy TOP laner who likely wants Jax or Fiora!
            DraftSlot(cell_id=5, display_label="Enemy 1", banned_champion_name="Malphite"),
            DraftSlot(cell_id=6, display_label="Enemy 2", champion_name="Viego", locked_in=True),
            DraftSlot(cell_id=7, display_label="Enemy 3"),
            DraftSlot(cell_id=8, display_label="Enemy 4"),
            DraftSlot(cell_id=9, display_label="Enemy 5"),
        ],
        their_bans=[],
    )
    # Mark Malphite as banned in their_bans as well
    from draftsage.services.lcu_watcher import BanEntry

    draft.their_bans = [BanEntry(champion_id=_cid(dd, "Malphite"), champion_name="Malphite", actor_cell_id=5)]

    rec = await agent.recommend_non_llm(draft, profile, refining_with_ai=False)
    lane_read = rec.lane_matchup_read
    assert lane_read["enemy_lane_status"] == "predicted"
    assert lane_read["enemy_lane_ban_clue"]["banned_champion"] == "Malphite"
    assert lane_read["enemy_slot_inferences"]["5"]["role"] == "TOP"
    predicted_names = [p["champion"] for p in lane_read["predicted_lane_opponents"][:2]]
    assert set(predicted_names) == {"Jax", "Fiora"}, f"Expected Jax & Fiora from Malphite ban clue, got {lane_read['predicted_lane_opponents']}"
    assert lane_read["predicted_lane_opponents"][0]["signal"] == "ban"

    # Also verify BOT dual-confirmation (Enemy Support Lulu + Enemy BOT banned Caitlyn -> Vayne ranks #1 with duo+ban!)
    bot_meta = [
        ChampionMetaStats(
            champion_name="Caitlyn",
            role="BOTTOM",
            tier=1,
            win_rate=51.0,
            win_rate_rank=4,
            pick_rate=12.0,
            strong_against=[MatchupEdge(opponent="Vayne", win_rate=54.8, delta=4.3)],
        ),
        ChampionMetaStats(
            champion_name="Vayne",
            role="BOTTOM",
            tier=2,
            win_rate=51.3,
            win_rate_rank=3,
            pick_rate=6.0,
            weak_against=[MatchupEdge(opponent="Caitlyn", win_rate=45.2, delta=-4.3)],
        ),
        ChampionMetaStats(champion_name="Jinx", role="BOTTOM", tier=1, win_rate=52.0, win_rate_rank=1, pick_rate=14.0),
        ChampionMetaStats(champion_name="Kog'Maw", role="BOTTOM", tier=2, win_rate=51.6, win_rate_rank=2, pick_rate=3.0),
    ]
    sup_meta = [
        ChampionMetaStats(
            champion_name="Lulu",
            role="UTILITY",
            tier=1,
            win_rate=51.4,
            pick_rate=11.0,
            synergies=[
                SynergyEdge(ally="Jinx", win_rate=53.5, synergy_delta=2.4),
                SynergyEdge(ally="Vayne", win_rate=53.4, synergy_delta=2.3),
                SynergyEdge(ally="Kog'Maw", win_rate=53.6, synergy_delta=2.5),
            ],
        )
    ]

    async def _mock_bot_role(role: str, include_low_pick_rate: bool = False) -> list[ChampionMetaStats]:
        if role.upper() == "BOTTOM":
            return bot_meta
        if role.upper() == "UTILITY":
            return sup_meta
        return []

    async def _mock_bot_all() -> dict[str, list[ChampionMetaStats]]:
        return {"TOP": [], "JUNGLE": [], "MIDDLE": [], "BOTTOM": bot_meta, "UTILITY": sup_meta}

    opgg.get_role_meta = _mock_bot_role  # type: ignore[method-assign]
    opgg.get_all_roles_meta = _mock_bot_all  # type: ignore[method-assign]

    bot_draft = DraftState(
        source="lcu",
        lcu_connected=True,
        gameflow_phase="ChampSelect",
        game_mode="draft",
        phase="BAN_PICK",
        my_side="blue",
        local_cell_id=3,
        local_role="BOTTOM",
        is_my_turn=True,
        turn_action_type="pick",
        my_team=[
            DraftSlot(cell_id=0, display_label="Ally 1", assigned_role="TOP", champion_name="Ornn", locked_in=True),
            DraftSlot(cell_id=1, display_label="Ally 2", assigned_role="JUNGLE"),
            DraftSlot(cell_id=2, display_label="Ally 3", assigned_role="MIDDLE"),
            DraftSlot(cell_id=3, display_label="You", is_self=True, assigned_role="BOTTOM", is_acting_now=True, action_type="pick"),
            DraftSlot(cell_id=4, display_label="Ally 4", assigned_role="UTILITY", champion_name="Thresh", locked_in=True),
        ],
        their_team=[
            DraftSlot(cell_id=5, display_label="Enemy 1"),
            DraftSlot(cell_id=6, display_label="Enemy 2"),
            DraftSlot(cell_id=7, display_label="Enemy 3"),
            DraftSlot(cell_id=8, display_label="Enemy 4", banned_champion_name="Caitlyn"),
            DraftSlot(cell_id=9, display_label="Enemy 5", champion_name="Lulu", locked_in=True),
        ],
        their_bans=[BanEntry(champion_id=_cid(dd, "Caitlyn"), champion_name="Caitlyn", actor_cell_id=8)],
    )
    bot_profile = build_demo_player_profile(ddragon=dd, preferred_role="BOTTOM")
    bot_rec = await agent.recommend_non_llm(bot_draft, bot_profile, refining_with_ai=False)
    assert bot_rec.lane_matchup_read["predicted_lane_opponents"][0]["champion"] == "Vayne"
    assert bot_rec.lane_matchup_read["predicted_lane_opponents"][0]["signal"] == "duo+ban"

    await opgg.aclose()
    await router.aclose()


@pytest.mark.asyncio
async def test_windows_auto_updater_fixes_script_popen_flags_and_nonblocking_install(tmp_path: Path) -> None:
    """Verify all Windows auto-updater fixes: no WinError 87 flags, no broken timeout, start /wait, chcp 65001, non-blocking install."""
    # 1. Verify GitHub CDN subdomain trust
    assert validate_download_url("https://release-assets.githubusercontent.com/github-production-release-asset/abc")
    assert validate_download_url("https://github-releases.githubusercontent.com/123/asset.exe")
    assert not validate_download_url("https://evil-githubusercontent.com/asset.exe")

    # 2. Verify Windows Popen flags NEVER combine CREATE_NO_WINDOW and DETACHED_PROCESS
    flags = AutoUpdater._windows_popen_flags()
    detached = getattr(subprocess, "DETACHED_PROCESS", 0)
    if detached:
        assert not (flags & detached), "DETACHED_PROCESS must never be combined with CREATE_NO_WINDOW (WinError 87)"

    # 3. End-to-end test of non-blocking apply_update(wait_for_download=False) after defer_update()
    installer_bytes = b"MZ-DRAFTSAGE-v0.4.5-INSTALLER" * 128
    good_sha = hashlib.sha256(installer_bytes).hexdigest()
    release_payload = {
        "tag_name": "v0.4.5",
        "name": "DraftSage v0.4.5",
        "html_url": "https://github.com/XYM-2001/draftsage/releases/tag/v0.4.5",
        "assets": [
            {
                "name": "DraftSage-Setup-windows-x64.exe",
                "browser_download_url": "https://github.com/XYM-2001/draftsage/releases/download/v0.4.5/DraftSage-Setup-windows-x64.exe",
                "size": len(installer_bytes),
            },
            {
                "name": "SHA256SUMS.txt",
                "browser_download_url": "https://github.com/XYM-2001/draftsage/releases/download/v0.4.5/SHA256SUMS.txt",
                "size": 120,
            },
        ],
    }

    def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("/releases/latest"):
            return httpx.Response(200, json=release_payload, request=request)
        if url.endswith("SHA256SUMS.txt"):
            return httpx.Response(200, text=f"{good_sha}  DraftSage-Setup-windows-x64.exe\n", request=request)
        if url.endswith("DraftSage-Setup-windows-x64.exe"):
            return httpx.Response(
                200,
                content=installer_bytes,
                headers={"content-length": str(len(installer_bytes))},
                request=request,
            )
        return httpx.Response(404, request=request)

    install_dir = tmp_path / "Program Files (x86)" / "DraftSage"
    install_dir.mkdir(parents=True)
    (install_dir / "unins000.exe").write_bytes(b"unins")
    exe_path = install_dir / "DraftSage.exe"
    exe_path.write_bytes(b"old-exe")

    shutdown_hits = {"n": 0}
    popen_calls: list[dict[str, Any]] = []

    updater = AutoUpdater(
        config=UpdateConfig(enabled=True, auto_install=False),
        current_version="0.4.4",
        is_match_busy=lambda: False,
        request_shutdown=lambda: shutdown_hits.__setitem__("n", shutdown_hits["n"] + 1),
        updates_dir=tmp_path / "updates",
        frozen=True,
        platform_name="win32",
        exe_path=exe_path,
        countdown_seconds=5,
    )
    updater._client = httpx.AsyncClient(transport=httpx.MockTransport(_handler), follow_redirects=True)

    try:
        st = await updater.check_for_updates(force=True, trigger_auto_download=False)
        assert st.state == "available"

        # User defers first, then clicks "Download & Install" manually (wait_for_download=False)
        await updater.defer_update()
        assert updater._user_deferred is True

        def _fake_popen(cmd, **kwargs):
            popen_calls.append({"cmd": list(cmd), "kwargs": kwargs})
            return None

        with patch("draftsage.services.updater.subprocess.Popen", side_effect=_fake_popen):
            st_click = await updater.apply_update(wait_for_download=False)
            assert st_click.state in {"downloading", "verifying", "ready_to_install", "installing"}
            # Let background download + immediate apply finish
            for _ in range(30):
                if updater.status.state == "installing":
                    break
                await asyncio.sleep(0.05)

            assert updater.status.state == "installing"
            assert updater.status.sha256_verified is True
            assert len(popen_calls) == 1
            assert popen_calls[0]["cmd"][:3] == ["cmd.exe", "/d", "/c"]

            cmd_text = (tmp_path / "updates" / "apply_update.cmd").read_text(encoding="utf-8")
            assert "chcp 65001" in cmd_text
            assert "timeout " not in cmd_text.lower()
            assert "ping -n 2 127.0.0.1" in cmd_text
            assert 'start "" /wait "%INST_PATH%"' in cmd_text
            assert "/CURRENTUSER" in cmd_text
            assert "/SP-" in cmd_text
            assert "taskkill /F /T /PID %TARGET_PID%" in cmd_text
            assert "if not errorlevel 1 (" not in cmd_text
            assert "if exist " not in cmd_text  # uses linear `if not exist ... goto cleanup` (parenthesis-free!)

            # Also verify portable zip script uses the exact same safe linear pattern
            zip_path = tmp_path / "updates" / "0.4.5_DraftSage-windows-x64-portable.zip"
            with zipfile.ZipFile(zip_path, "w") as zf:
                zf.writestr("DraftSage/DraftSage.exe", b"new-exe")
            updater._spawn_windows_portable(zip_path)
            port_cmd = (tmp_path / "updates" / "apply_update.cmd").read_text(encoding="utf-8")
            assert "chcp 65001" in port_cmd
            assert "timeout " not in port_cmd.lower()
            assert "robocopy " in port_cmd
            assert "if not errorlevel 1 (" not in port_cmd
    finally:
        await updater.aclose()
