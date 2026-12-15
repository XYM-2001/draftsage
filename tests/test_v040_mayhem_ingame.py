"""Comprehensive v0.4.0 tests for ARAM: Mayhem In-Game Augment & Refresh Advisor (0-LLM)."""

from __future__ import annotations

import json
import pytest
from fastapi.testclient import TestClient

from draftsage.api.app import create_app
from draftsage.config import AppConfig, SecretStore
from draftsage.services.ddragon import DataDragonService
from draftsage.services.live_game import (
    ReadOnlyLiveGameClient,
    compute_augment_milestones,
    parse_live_client_payload,
)
from draftsage.services.mayhem_advisor import evaluate_augment_offer
from draftsage.services.opgg_mcp import (
    AramAugmentInfo,
    _build_offline_mayhem_catalog,
    _to_opgg_mayhem_slug,
    compute_augment_strength_score,
    parse_opgg_mayhem_page_augments,
)


def _make_offline_client(tmp_path) -> TestClient:
    cfg = AppConfig()
    cfg.opgg.mcp_url = "http://127.0.0.1:1/offline"
    cfg.llm.provider_order = ["statistical_fallback"]
    app = create_app(
        config=cfg,
        secrets=SecretStore(),
        cache_path=tmp_path / "cache.db",
        start_lcu=False,
    )
    return TestClient(app)


def test_opgg_mayhem_rsc_json_parser_and_bayesian_noise_suppression():
    """Verify OP.GG Next.js RSC JSON decoding, true 0..5 tier order, HTML/WR scrubbing, and Tier-5 noise suppression."""
    rows = [
        # Noisy 1-game Tier 5 outlier that MUST NOT outrank real Tier 0/1 augments
        {
            "id": 9999,
            "tier": 5,
            "performance": 170.0,
            "popular": 0.0,
            "name": "Noisy One Game Junk",
            "key": "ARAM_Junk",
            "rarity": 4,
            "desc": "<scaleAD>Bad augment</scaleAD> with fake win rate mention",
        },
        {
            "id": 1008,
            "tier": 0,
            "performance": 89.2,
            "popular": 5.4,
            "name": "Scopier Weapons",
            "key": "ARAM_ScopierWeapons",
            "largeIcon": "https://opgg-static.akamaized.net/meta/images/lol/latest/aram-augment/scopier.png",
            "rarity": 4,
            "desc": "Gain <scaleRange>100 Attack Range</scaleRange>.",
        },
        {
            "id": 1336,
            "tier": 0,
            "performance": 85.7,
            "popular": 4.5,
            "name": "Upgrade Infinity Edge",
            "key": "ARAM_Upgrade_IE",
            "largeIcon": "https://opgg-static.akamaized.net/meta/images/lol/latest/aram-augment/ie.png",
            "rarity": 4,
            "desc": "Supercharges Infinity Edge.",
        },
        {
            "id": 1084,
            "tier": 0,
            "performance": 88.0,
            "popular": 3.8,
            "name": "Dual Wield",
            "key": "ARAM_DualWield",
            "rarity": 8,
            "desc": "Fire an extra bolt on attack.",
        },
        {
            "id": 1012,
            "tier": 1,
            "performance": 78.5,
            "popular": 2.9,
            "name": "Deft",
            "key": "ARAM_Deft",
            "rarity": 1,
            "desc": "Gain 60% Attack Speed.",
        },
        {
            "id": 1116,
            "tier": 2,
            "performance": 70.0,
            "popular": 1.6,
            "name": "Vulnerability",
            "key": "ARAM_Vulnerability",
            "rarity": 4,
            "desc": "DoTs can crit.",
        },
        # Null name entry that OP.GG occasionally emits should be skipped safely
        {"id": 1234, "tier": 5, "performance": 0.0, "popular": 0.0, "name": None, "rarity": 4},
    ]

    inner = f'1a:["$","$L2",null,{{"augments":{json.dumps(rows)}}}]'
    fake_html = f"<html><script>self.__next_f.push([1,{json.dumps(inner)}])</script></html>"

    parsed = parse_opgg_mayhem_page_augments(fake_html)
    assert len(parsed) == 6
    # Tier 0 S+ cards MUST be at the very top; noisy Tier 5 outlier MUST be dead last
    assert parsed[0].tier == 0 and parsed[0].grade == "S+"
    assert parsed[-1].name == "Noisy One Game Junk"
    assert parsed[-1].tier == 5 and parsed[-1].grade == "D"
    assert parsed[0].strength_score > parsed[-1].strength_score + 50.0

    # Verify rarity mapping (1->silver, 4->gold, 8->prismatic)
    by_name = {a.name: a for a in parsed}
    assert by_name["Deft"].rarity == "silver"
    assert by_name["Scopier Weapons"].rarity == "gold"
    assert by_name["Dual Wield"].rarity == "prismatic"
    assert "<" not in by_name["Scopier Weapons"].description
    assert "win rate" not in by_name["Noisy One Game Junk"].description.lower()

    # Verify strength score Bayesian monotonicity across all tiers
    t0 = compute_augment_strength_score(0, 88.0, 4.0)
    t1 = compute_augment_strength_score(1, 84.0, 2.5)
    t5_outlier = compute_augment_strength_score(5, 170.0, 0.0)
    assert t0 > t1 > t5_outlier


def test_opgg_mayhem_slug_resolution_special_champions():
    assert _to_opgg_mayhem_slug("Jinx") == "jinx"
    assert _to_opgg_mayhem_slug("Wukong") == "monkeyking"
    assert _to_opgg_mayhem_slug("Wukong", champion_key="MonkeyKing") == "monkeyking"
    assert _to_opgg_mayhem_slug("Aurelion Sol") == "aurelionsol"
    assert _to_opgg_mayhem_slug("Renata Glasc") == "renata"
    assert _to_opgg_mayhem_slug("Dr. Mundo") == "drmundo"
    assert _to_opgg_mayhem_slug("Kai'Sa") == "kaisa"
    assert _to_opgg_mayhem_slug("Lee Sin") == "leesin"


def test_mayhem_advisor_verdicts_all_branches_and_zero_llm():
    catalog = _build_offline_mayhem_catalog("Jinx", traits=["marksman", "hypercarry"], damage_type="AD")

    # 1. LOCK_IN when top S+ (Tier 0) is offered
    res_lock = evaluate_augment_offer(
        champion_name="Jinx",
        catalog=catalog,
        offered=["Scopier Weapons", "Bread And Jam", "Shrink Ray"],
        rarity="gold",
        refreshes_available=[True, True, True],
    )
    assert res_lock.uses_llm is False
    assert res_lock.engine == "opgg_augment_math"
    assert res_lock.verdict == "LOCK_IN"
    assert res_lock.should_refresh is False
    assert res_lock.recommended_pick == "Scopier Weapons"
    assert res_lock.recommended_pick_grade == "S+"
    assert res_lock.ranked_options[0].slot_action == "LOCK_IN"

    # 2. KEEP_OR_FREE_ROLL when best is S (Tier 1) and weak slots still have refreshes
    res_free = evaluate_augment_offer(
        champion_name="Jinx",
        catalog=catalog,
        offered=["Vulnerability", "Bread And Jam", "Shrink Ray"],
        rarity="gold",
        refreshes_available=[True, True, True],
    )
    assert res_free.verdict == "KEEP_OR_FREE_ROLL"
    assert res_free.should_refresh is True
    assert res_free.recommended_pick == "Vulnerability"
    assert 0 not in res_free.slots_to_refresh  # Never risk the S-tier slot!
    assert set(res_free.slots_to_refresh) == {1, 2}
    assert res_free.s_plus_hit_pct > 0.0

    # 3. REFRESH_WEAK_SLOTS when best is A (Tier 2) and weaker slots can refresh
    res_partial = evaluate_augment_offer(
        champion_name="Jinx",
        catalog=catalog,
        offered=["Skilled Sniper", "Bread And Jam", "Shrink Ray"],
        rarity="gold",
        refreshes_available=[True, True, True],
    )
    assert res_partial.verdict == "REFRESH_WEAK_SLOTS"
    assert res_partial.should_refresh is True
    assert 0 not in res_partial.slots_to_refresh
    assert set(res_partial.slots_to_refresh) == {1, 2}
    assert res_partial.upgrade_probability_pct > 50.0

    # 4. REFRESH_ALL when all 3 offered cards are weak (B/C/D)
    res_refresh = evaluate_augment_offer(
        champion_name="Jinx",
        catalog=catalog,
        offered=["Recursion", "Bread And Jam", "Shrink Ray"],
        rarity="gold",
        refreshes_available=[True, True, True],
    )
    assert res_refresh.verdict == "REFRESH_ALL"
    assert res_refresh.should_refresh is True
    assert res_refresh.upgrade_probability_pct >= 80.0
    assert res_refresh.top_tier_hit_pct >= 65.0
    assert len(res_refresh.top_chase_targets) >= 3
    assert res_refresh.top_chase_targets[0].grade == "S+"

    # 5. PICK_BEST_NO_REFRESH when all refreshes are spent
    res_no_ref = evaluate_augment_offer(
        champion_name="Jinx",
        catalog=catalog,
        offered=["Recursion", "Bread And Jam", "Shrink Ray"],
        rarity="gold",
        refreshes_available=[False, False, False],
    )
    assert res_no_ref.verdict == "PICK_BEST_NO_REFRESH"
    assert res_no_ref.should_refresh is False
    assert res_no_ref.slots_to_refresh == []
    assert res_no_ref.recommended_pick == "Recursion"

    # 6. `already_seen` strictly removes augments from remaining pool & adjusts probabilities
    res_with_seen = evaluate_augment_offer(
        champion_name="Jinx",
        catalog=catalog,
        offered=["Recursion", "Bread And Jam", "Shrink Ray"],
        rarity="gold",
        refreshes_available=[True, True, True],
        already_seen=["Scopier Weapons", "Upgrade Infinity Edge", "Soul Siphon", "Critical Rhythm"],
    )
    assert res_with_seen.pool_remaining == res_refresh.pool_remaining - 4
    assert res_with_seen.s_plus_remaining_count < res_refresh.s_plus_remaining_count

    # 7. Command Line Headliner upgrades refresh target rarity (Silver -> Gold)
    res_cmd = evaluate_augment_offer(
        champion_name="Jinx",
        catalog=catalog,
        offered=["Pat On The Back", "Cast To Last", "Frost Wraith"],
        rarity="silver",
        refreshes_available=[True, True, True],
        command_line_headliner=True,
    )
    assert res_cmd.active_rarity == "silver"
    assert res_cmd.refresh_target_rarity == "gold"
    assert res_cmd.should_refresh is True
    assert all(t.rarity == "gold" for t in res_cmd.top_chase_targets)

    # 8. Strict Riot compliance: zero augment win rate text anywhere
    for res in (res_lock, res_free, res_partial, res_refresh, res_no_ref, res_cmd):
        serialized = res.model_dump_json().lower()
        assert "augment win rate" not in serialized
        assert "win rate" not in serialized
        assert res.compliance_verified is True


@pytest.mark.asyncio
async def test_live_client_data_api_parser_mayhem_and_anonymity():
    ddragon = DataDragonService()
    assert compute_augment_milestones(2) == (0, 0, 3)
    assert compute_augment_milestones(3) == (1, 3, 7)
    assert compute_augment_milestones(7) == (2, 7, 11)
    assert compute_augment_milestones(11) == (3, 11, 15)
    assert compute_augment_milestones(16) == (4, 15, None)

    sample_payload = {
        "activePlayer": {
            "level": 7,
            "riotId": "MayhemHero#NA1",
            "riotIdGameName": "MayhemHero",
        },
        "allPlayers": [
            {
                "championName": "LocalizedWukongName",
                "rawChampionName": "game_character_displayname_MonkeyKing",
                "riotId": "MayhemHero#NA1",
                "isDead": True,
                "level": 7,
                "items": [{"displayName": "Trinity Force", "itemID": 3078}],
            },
            {
                "championName": "Lux",
                "riotId": "EnemySecretPlayer#NA1",
                "isDead": False,
                "level": 7,
                "items": [{"displayName": "Luden's Companion"}],
            },
        ],
        "gameData": {
            "gameMode": "KIWI",
            "gameTime": 342.4,
            "mapName": "Map12",
            "mapNumber": 12,
        },
    }
    state = parse_live_client_payload(sample_payload, ddragon=ddragon)
    assert state.in_game is True
    assert state.source == "live_client_api"
    assert state.is_mayhem is True
    assert state.normalized_mode == "aram_mayhem"
    assert state.champion_name == "Wukong"
    assert state.champion_key == "MonkeyKing"
    assert state.level == 7
    assert state.is_dead is True
    assert state.can_select_augment_now is True
    assert state.unlocked_augment_slots == 2
    assert state.current_augment_milestone == 7
    assert state.next_augment_level == 11
    assert state.items == ["Trinity Force"]
    # Zero opponent data leaked into sanitized LiveGameState
    dumped = state.model_dump_json()
    assert "EnemySecretPlayer" not in dumped
    assert "Luden's Companion" not in dumped

    # Offline localhost probe fails cleanly without raising
    client = ReadOnlyLiveGameClient(ddragon, timeout=0.3)
    offline = await client.fetch_live_game()
    assert offline.in_game is False
    assert offline.source == "offline"
    await client.aclose()


def test_api_mayhem_endpoints_zero_llm_and_edge_cases(tmp_path):
    with _make_offline_client(tmp_path) as client:
        # 1. Live game probe returns truthful offline status + default suggested champion
        lg = client.get("/api/mayhem/live-game")
        assert lg.status_code == 200
        lg_body = lg.json()
        assert lg_body["live_game"]["in_game"] is False
        assert lg_body["suggested_champion"]

        # 2. Full champion augment catalog endpoint (strictly 0-LLM)
        cat = client.get("/api/mayhem/augments", params={"champion": "Jinx", "rarity": "gold"})
        assert cat.status_code == 200
        cat_body = cat.json()
        assert cat_body["champion_name"] == "Jinx"
        assert cat_body["uses_llm"] is False
        assert cat_body["total_count"] >= 30
        assert cat_body["filtered_count"] >= 10
        assert all(a["rarity"] == "gold" for a in cat_body["augments"])
        assert cat_body["augments"][0]["grade"] == "S+"

        # Unknown champion -> clean 404
        bad_cat = client.get("/api/mayhem/augments", params={"champion": "NotARealChampionXYZ"})
        assert bad_cat.status_code == 404

        # 3. Evaluate weak 3-card hand -> REFRESH_ALL (0 LLM requests served!)
        ev_weak = client.post(
            "/api/mayhem/evaluate",
            json={
                "champion_name": "Jinx",
                "offered": ["Recursion", "Bread And Jam", "Shrink Ray"],
                "rarity": "gold",
                "refreshes_available": [True, True, True],
            },
        )
        assert ev_weak.status_code == 200
        weak_body = ev_weak.json()
        assert weak_body["uses_llm"] is False
        assert weak_body["verdict"] == "REFRESH_ALL"
        assert weak_body["should_refresh"] is True
        assert weak_body["upgrade_probability_pct"] >= 70.0
        assert "win rate" not in ev_weak.text.lower()

        # Verify ZERO calls went through the LLM router
        router = client.app.state.container.router
        assert sum(router._requests_served.values()) == 0

        # 4. Evaluate strong S+ hand -> LOCK_IN
        ev_strong = client.post(
            "/api/mayhem/evaluate",
            json={
                "champion_name": "Jinx",
                "offered": ["Scopier Weapons", "Bread And Jam", "Shrink Ray"],
                "rarity": "gold",
                "refreshes_available": [True, True, True],
            },
        )
        assert ev_strong.status_code == 200
        strong_body = ev_strong.json()
        assert strong_body["verdict"] == "LOCK_IN"
        assert strong_body["should_refresh"] is False
        assert strong_body["recommended_pick"] == "Scopier Weapons"

        # 5. Empty offer returns clean guidance, unknown champ returns 404
        ev_empty = client.post("/api/mayhem/evaluate", json={"champion_name": "Jinx", "offered": []})
        assert ev_empty.status_code == 200
        assert ev_empty.json()["ranked_options"] == []

        ev_bad = client.post(
            "/api/mayhem/evaluate",
            json={"champion_name": "NoSuchChamp999", "offered": ["Deft"]},
        )
        assert ev_bad.status_code == 404


@pytest.mark.asyncio
async def test_v041_sparse_slots_typos_kiwi_jade_and_live_monitor(tmp_path):
    """Regression suite for v0.4.1 deep sanity audit fixes."""
    catalog = _build_offline_mayhem_catalog("Jinx", traits=["marksman", "hypercarry"], damage_type="AD")

    # 1. Sparse slots (Slot 1 empty after 'I Refreshed This', Slot 2 = S, Slot 3 = C)
    # Must preserve real 0..2 slot indices so Slot 2 stays Slot 2 and Slot 3 stays Slot 3!
    sparse = evaluate_augment_offer(
        champion_name="Jinx",
        catalog=catalog,
        offered=["", "Vulnerability", "Bread And Jam"],
        rarity="gold",
        refreshes_available=[False, True, True],
    )
    assert sparse.recommended_pick == "Vulnerability"
    assert sparse.recommended_pick_slot == 1
    assert sparse.slots_to_refresh == [2]
    assert "Slot 3" in sparse.headline
    assert "Keep Slot 2 untouched" in sparse.detail
    assert "Slot 1" not in sparse.headline

    # 2. All-unmatched typo input returns helpful guidance instead of bogus REFRESH math
    typo = evaluate_augment_offer(
        champion_name="Jinx",
        catalog=catalog,
        offered=["zzznonexistent1", "zzznonexistent2", ""],
        rarity="gold",
        refreshes_available=[True, True, True],
    )
    assert typo.should_refresh is False
    assert typo.verdict == "PICK_BEST_NO_REFRESH"
    assert typo.recommended_pick == ""
    assert "autocomplete" in typo.headline.lower() or "matching" in typo.headline.lower()

    # 3. Live Client Data API detects KIWI_JADE and queue_id=3270 as ARAM: Mayhem
    ddragon = DataDragonService()
    jade = parse_live_client_payload(
        {
            "activePlayer": {"level": 11, "riotId": "Hero#NA1"},
            "allPlayers": [
                {
                    "championName": "Jinx",
                    "rawChampionName": "game_character_displayname_Jinx",
                    "riotId": "Hero#NA1",
                    "isDead": False,
                    "level": 11,
                }
            ],
            "gameData": {"gameMode": "KIWI_JADE", "gameTime": 612.0, "mapNumber": 12},
        },
        ddragon=ddragon,
    )
    assert jade.is_mayhem is True
    assert jade.unlocked_augment_slots == 3
    assert jade.current_augment_milestone == 11
    assert jade.next_augment_level == 15

    q3270 = parse_live_client_payload(
        {
            "activePlayer": {"level": 3, "riotId": "Hero#NA1"},
            "allPlayers": [
                {"championName": "Jinx", "riotId": "Hero#NA1", "isDead": False, "level": 3}
            ],
            "gameData": {"gameMode": "ARAM", "gameTime": 20.0, "mapNumber": 12},
        },
        ddragon=ddragon,
        hint_queue_id=3270,
    )
    assert q3270.is_mayhem is True
    assert q3270.can_select_augment_now is True

    # 4. Continuous InProgress live-game monitor starts on InProgress, pushes level changes, stops on Lobby
    import asyncio
    from draftsage.api.app import AppStateContainer
    from draftsage.services.lcu_watcher import build_non_draft_state
    from draftsage.services.live_game import LiveGameState

    cfg = AppConfig()
    cfg.opgg.mcp_url = "http://127.0.0.1:1/offline"
    state = AppStateContainer(config=cfg, secrets=SecretStore(), cache_path=tmp_path / "mon.db", start_lcu=False)
    broadcasts: list[tuple[str, dict]] = []

    async def fake_broadcast(ev: str, payload):
        broadcasts.append((ev, payload))

    state.ws_manager.broadcast = fake_broadcast  # type: ignore[method-assign]

    levels = iter([3, 7, 7])

    async def fake_fetch_live_game(**_kwargs):
        lvl = next(levels, 7)
        return LiveGameState(
            in_game=True,
            source="live_client_api",
            game_mode="KIWI",
            normalized_mode="aram_mayhem",
            is_mayhem=True,
            champion_name="Jinx",
            champion_key="Jinx",
            level=lvl,
            unlocked_augment_slots=1 if lvl == 3 else 2,
            current_augment_milestone=lvl,
            next_augment_level=7 if lvl == 3 else 11,
            can_select_augment_now=True,
        )

    state.live_game.fetch_live_game = fake_fetch_live_game  # type: ignore[method-assign]
    state.current_draft = build_non_draft_state(gameflow_phase="InProgress", lcu_connected=True)
    state._start_live_game_monitor(poll_seconds=0.05)
    await asyncio.sleep(0.18)

    live_events = [p for ev, p in broadcasts if ev == "live_game_state"]
    # Broadcasted on initial Lvl 3 AND on Lvl 7 level-up, NOT duplicated when Lvl 7 stayed unchanged!
    assert [e["level"] for e in live_events] == [3, 7]

    # Exiting InProgress -> Lobby cancels monitor cleanly and clears in_game
    lobby_draft = build_non_draft_state(gameflow_phase="Lobby", lcu_connected=True)
    await state._handle_lcu_update(lobby_draft, auto_push=False)
    assert state._live_sync_task is None
    assert state.current_live_game.in_game is False
    await state.shutdown()

