"""Targeted regression tests for DraftSage v0.5.9 OP.GG data fidelity & team-comp upgrades."""

from __future__ import annotations

from typing import Any

import pytest

from draftsage.services.ddragon import DataDragonService
from draftsage.services.lcu_watcher import DraftSlot, compute_team_comp
from draftsage.services.opgg_mcp import ChampionMetaStats, OpggMcpClient


def _slot(cell_id: int, role: str, champ: str, *, team: str = "Ally") -> DraftSlot:
    return DraftSlot(
        cell_id=cell_id,
        display_label=f"{team} {cell_id + 1}",
        assigned_role=role,
        champion_name=champ,
        locked_in=bool(champ),
    )


@pytest.mark.asyncio
async def test_lane_meta_rpcs_pass_tier_when_not_all() -> None:
    calls: list[tuple[str, dict[str, Any]]] = []

    async def _mock_call(tool_name: str, arguments: dict[str, Any]) -> Any:
        calls.append((tool_name, dict(arguments)))
        pos = arguments.get("position")
        if pos == "all":
            return {"data": {"positions": {"mid": [{"champion": "Ahri", "play": 1000, "win": 520, "win_rate": 0.52}]}}}
        return {"data": [{"champion": "Darius", "play": 1000, "win": 510, "win_rate": 0.51}]}

    # Explicit tier must be forwarded to both batch and single-lane fallback RPCs
    client = OpggMcpClient(mcp_url="http://127.0.0.1:1/offline", tier="diamond_plus")
    client.call_tool = _mock_call  # type: ignore[method-assign]
    top_stats = await client.get_lane_meta("TOP", force_refresh=True)
    assert top_stats[0].champion_name == "Darius"
    assert len(calls) == 2
    assert calls[0][0] == "lol_list_lane_meta_champions"
    assert calls[0][1]["position"] == "all"
    assert calls[0][1]["tier"] == "diamond_plus"
    assert calls[1][0] == "lol_list_lane_meta_champions"
    assert calls[1][1]["position"] == "top"
    assert calls[1][1]["tier"] == "diamond_plus"

    # tier="all" omits tier parameter
    calls.clear()
    all_client = OpggMcpClient(mcp_url="http://127.0.0.1:1/offline", tier="all")
    all_client.call_tool = _mock_call  # type: ignore[method-assign]
    await all_client.get_lane_meta("TOP", force_refresh=True)
    assert len(calls) == 2
    assert "tier" not in calls[0][1]
    assert "tier" not in calls[1][1]


@pytest.mark.asyncio
async def test_champion_analysis_requests_top_synergy_lane() -> None:
    captured_args: dict[str, dict[str, Any]] = {}

    async def _mock_call(tool_name: str, arguments: dict[str, Any]) -> Any:
        if tool_name == "lol_get_champion_analysis":
            captured_args[arguments["position"]] = dict(arguments)
            return {
                "data": {
                    "summary": {"average_stats": {"win_rate": 0.52, "play": 5000}},
                    "strong_counters": [],
                    "weak_counters": [],
                    "synergies": {"top": [{"synergy_champion_name": "Malphite", "play": 500, "win": 270}]},
                }
            }
        return {"data": {"positions": {}}}

    async def _mock_web(*_args: Any, **_kwargs: Any) -> tuple[list[Any], list[Any]]:
        return ([], [])

    client = OpggMcpClient(mcp_url="http://127.0.0.1:1/offline", tier="emerald_plus")
    client.call_tool = _mock_call  # type: ignore[method-assign]
    client._fetch_opgg_counters_page = _mock_web  # type: ignore[method-assign]

    await client.get_champion_analysis("Ahri", "MIDDLE")
    mid_fields = captured_args["mid"]["desired_output_fields"]
    assert any(f.startswith("data.synergies.top[") for f in mid_fields)
    assert not any(f.startswith("data.synergies.mid[") for f in mid_fields)

    await client.get_champion_analysis("Malphite", "TOP")
    top_fields = captured_args["top"]["desired_output_fields"]
    assert not any(f.startswith("data.synergies.top[") for f in top_fields)
    for lane in ("jungle", "mid", "adc", "support"):
        assert any(f.startswith(f"data.synergies.{lane}[") for f in top_fields)


@pytest.mark.asyncio
async def test_get_champion_synergies_preserves_negative_anti_synergies() -> None:
    rows = [
        {"synergy_champion_name": f"PosChamp{i}", "play": 1000, "win": 550 - i}
        for i in range(20)
    ] + [
        {"synergy_champion_name": f"NegChamp{i}", "play": 1000, "win": 440 + i}
        for i in range(10)
    ]

    async def _mock_call(tool_name: str, arguments: dict[str, Any]) -> Any:
        assert tool_name == "lol_get_champion_synergies"
        return {"data": {"synergies": rows}}

    client = OpggMcpClient(mcp_url="http://127.0.0.1:1/offline")
    client.call_tool = _mock_call  # type: ignore[method-assign]

    edges = await client.get_champion_synergies("Ezreal", "BOTTOM", "UTILITY")
    assert len(edges) == 24
    names = [e.ally for e in edges]
    assert len(names) == len(set(names))
    # Worst 8 anti-synergies (NegChamp0..NegChamp7) must be retained instead of truncated
    for i in range(8):
        assert f"NegChamp{i}" in names
    neg_edges = [e for e in edges if e.ally.startswith("NegChamp")]
    assert all(e.synergy_delta < 0 for e in neg_edges)


@pytest.mark.asyncio
async def test_get_champion_synergies_baseline_adjusted_and_sample_shrunk() -> None:
    import time

    rows = [
        # wr_a=52, wr_b=53 -> expected=55.0; s_wr=57.0 -> raw=+2.0; play=1000 -> 2.0*(1000/1200)=+1.7
        {"synergy_champion_name": "Lulu", "play": 1000, "win": 570},
        # wr_b unknown -> expected=50.0; s_wr=55.0 -> raw=+5.0; play=200 -> 5.0*(200/400)=+2.5
        {"synergy_champion_name": "Braum", "play": 200, "win": 110},
        # wr_a=52, wr_b=50 -> expected=52.0; s_wr=48.0 -> raw=-4.0; play=200 -> -4.0*(200/400)=-2.0
        {"synergy_champion_name": "Milio", "play": 200, "win": 96},
        # Tiny 4-game 100% WR outlier: expected=50.0; raw=+50.0; shrink=4/204 -> +1.0 (must not beat Braum/Lulu)
        {"synergy_champion_name": "Karma", "play": 4, "win": 4},
    ]

    async def _mock_call(tool_name: str, arguments: dict[str, Any]) -> Any:
        return {"data": {"synergies": rows}}

    client = OpggMcpClient(mcp_url="http://127.0.0.1:1/offline")
    client.call_tool = _mock_call  # type: ignore[method-assign]
    client._mem_lanes = {
        "BOTTOM": [ChampionMetaStats(champion_name="Jinx", role="BOTTOM", win_rate=52.0)],
        "UTILITY": [
            ChampionMetaStats(champion_name="Lulu", role="UTILITY", win_rate=53.0),
            ChampionMetaStats(champion_name="Milio", role="UTILITY", win_rate=50.0),
        ],
    }
    client._mem_lanes_expires_at = time.monotonic() + 600.0

    edges = await client.get_champion_synergies("Jinx", "BOTTOM", "UTILITY")
    by_name = {e.ally: e for e in edges}

    assert by_name["Lulu"].win_rate == 57.0
    assert by_name["Lulu"].synergy_delta == 1.7
    assert by_name["Braum"].win_rate == 55.0
    assert by_name["Braum"].synergy_delta == 2.5
    assert by_name["Milio"].win_rate == 48.0
    assert by_name["Milio"].synergy_delta == -2.0
    assert by_name["Karma"].synergy_delta == 1.0
    # Solid high-sample live synergies must rank ahead of 4-game 100% WR noise (Thresh=2.2 is curated UTILITY)
    order = [e.ally for e in edges]
    assert order.index("Braum") < order.index("Lulu") < order.index("Karma") < order.index("Milio")
    assert "Thresh" in by_name
    assert "Ornn" not in by_name
    assert "Jarvan IV" not in by_name


@pytest.mark.asyncio
async def test_get_champion_synergies_keeps_curated_nilah_taric_via_ddragon() -> None:
    async def _mock_call(tool_name: str, arguments: dict[str, Any]) -> Any:
        return {"data": {"synergies": [{"synergy_champion_name": "Karma", "play": 400, "win": 212}]}}

    client = OpggMcpClient(mcp_url="http://127.0.0.1:1/offline")
    client.call_tool = _mock_call  # type: ignore[method-assign]

    bot_sup_edges = await client.get_champion_synergies("Nilah", "BOTTOM", "UTILITY")
    sup_names = {e.ally for e in bot_sup_edges}
    # Taric and Sona exist in Data Dragon UTILITY even though omitted from _OFFLINE_META["UTILITY"]
    assert "Taric" in sup_names
    assert "Sona" in sup_names
    assert "Karma" in sup_names

    # Cross-role filtering must still exclude support-only Taric from JUNGLE synergies
    bot_jg_edges = await client.get_champion_synergies("Nilah", "BOTTOM", "JUNGLE")
    jg_names = {e.ally for e in bot_jg_edges}
    assert "Taric" not in jg_names


def test_parse_champion_analysis_baseline_and_sample_shrinkage() -> None:
    # With summary win_rate (52.0%): delta = (c_wr - 52.0) * (play / (play + 150.0))
    parsed = OpggMcpClient._parse_champion_analysis(
        "Ahri",
        "MIDDLE",
        {
            "summary": {"average_stats": {"win_rate": 0.52, "play": 5000}},
            "strong_counters": [
                {"champion_name": "Kassadin", "play": 150, "win": 90},  # c_wr=60.0 -> (8.0)*0.5 = 4.0
            ],
            "weak_counters": [
                {"champion_name": "Galio", "play": 150, "win": 84, "my_win_rate": 0.44},  # 44.0 -> (-8.0)*0.5 = -4.0
            ],
            "synergies": {
                "jungle": [{"synergy_champion_name": "Vi", "play": 200, "win": 112}],  # 56.0 -> (6.0)*0.5 = 3.0
            },
        },
        fallback=None,
    )
    assert parsed.strong_against[0].win_rate == 60.0
    assert parsed.strong_against[0].delta == 4.0
    assert parsed.weak_against[0].win_rate == 44.0
    assert parsed.weak_against[0].delta == -4.0
    assert parsed.synergies[0].win_rate == 56.0
    assert parsed.synergies[0].synergy_delta == 3.0

    # Fallback opgg_mcp baseline takes precedence when games > 0
    fb = ChampionMetaStats(
        champion_name="Ahri",
        role="MIDDLE",
        win_rate=54.0,
        games=8000,
        data_source="opgg_mcp",
    )
    parsed_fb = OpggMcpClient._parse_champion_analysis(
        "Ahri",
        "MIDDLE",
        {
            "summary": {"average_stats": {"win_rate": 0.52, "play": 5000}},
            "strong_counters": [{"champion_name": "Kassadin", "play": 150, "win": 90}],  # 60 - 54 = 6 * 0.5 = 3.0
            "weak_counters": [],
        },
        fallback=fb,
    )
    assert parsed_fb.strong_against[0].delta == 3.0


def test_compute_team_comp_dive_and_enchanter_refinements() -> None:
    dd = DataDragonService()

    # Pure engage + dash bot lane (Nautilus + Lucian) must NOT falsely trigger Heavy Dive/Mobility
    bot_lane = compute_team_comp(
        [_slot(0, "UTILITY", "Nautilus"), _slot(1, "BOTTOM", "Lucian")],
        dd,
        is_enemy=True,
    )
    assert bot_lane.dive_count == 0
    assert "Heavy Dive/Mobility" not in bot_lane.threat_tags

    # Real dive/skirmisher core (Jax + Viego + Yone + Kai'Sa + Rakan) keeps Heavy Dive/Mobility
    heavy_dive = compute_team_comp(
        [
            _slot(0, "TOP", "Jax", team="Enemy"),
            _slot(1, "JUNGLE", "Viego", team="Enemy"),
            _slot(2, "MIDDLE", "Yone", team="Enemy"),
            _slot(3, "BOTTOM", "Kai'Sa", team="Enemy"),
            _slot(4, "UTILITY", "Rakan", team="Enemy"),
        ],
        dd,
        is_enemy=True,
    )
    assert heavy_dive.dive_count == 3
    assert "Heavy Dive/Mobility" in heavy_dive.threat_tags

    # Protect Carry preserved for 2-pick Jinx+Lulu and 3-pick Jinx+Lulu+Shen
    protect_2 = compute_team_comp(
        [_slot(0, "BOTTOM", "Jinx"), _slot(1, "UTILITY", "Lulu")],
        dd,
        is_enemy=False,
    )
    assert protect_2.peel_count == 1
    assert protect_2.enchanter_count == 1
    assert protect_2.comp_archetype == "Protect Carry"

    protect_3 = compute_team_comp(
        [_slot(0, "BOTTOM", "Jinx"), _slot(1, "UTILITY", "Lulu"), _slot(2, "TOP", "Shen")],
        dd,
        is_enemy=False,
    )
    assert protect_3.comp_archetype == "Protect Carry"

    # Without double-counting enchanter inside peel, Wombo frontline clearly wins over single enchanter
    wombo_with_lulu = compute_team_comp(
        [
            _slot(0, "TOP", "Malphite"),
            _slot(1, "JUNGLE", "Jarvan IV"),
            _slot(2, "BOTTOM", "Jinx"),
            _slot(3, "UTILITY", "Lulu"),
        ],
        dd,
        is_enemy=False,
    )
    assert wombo_with_lulu.comp_archetype == "Teamfight / Wombo"
