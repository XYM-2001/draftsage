"""v0.5.9 ARAM: Mayhem augment & reroll intelligence regression tests (strictly 0-LLM & Riot-compliant)."""

from __future__ import annotations

import pytest

from draftsage.llm.schemas import AramAugmentRecommendation
from draftsage.services.mayhem_advisor import (
    _compute_strength_band,
    _infer_effective_tier_and_grade,
    _score_augment_context,
    evaluate_augment_offer,
)
from draftsage.services.opgg_mcp import AramAugmentInfo


def _assert_refresh_invariants(res) -> None:
    """Global invariants that must hold for every verdict."""
    action_refresh_slots = {
        o.slot_index for o in res.ranked_options if o.slot_action in {"REFRESH", "FREE_ROLL"}
    }
    assert set(res.slots_to_refresh) == action_refresh_slots
    if not res.should_refresh:
        assert res.slots_to_refresh == []
        assert not action_refresh_slots
    else:
        assert len(res.slots_to_refresh) >= 1
    for opt in res.ranked_options:
        if opt.slot_index in res.slots_to_refresh:
            assert opt.slot_action != "KEEP_BACKUP"
    serialized = res.model_dump_json().lower()
    assert "augment win rate" not in serialized
    assert "win rate" not in serialized


def test_tier_cutoffs_aligned_and_no_inverted_promotion_or_demotion():
    # Aligned with opgg_mcp._OPGG_TIER_BASE: 90 / 78 / 65 / 50 / 34
    assert _infer_effective_tier_and_grade(90.0) == (0, "S+")
    assert _infer_effective_tier_and_grade(89.5) == (1, "S")
    assert _infer_effective_tier_and_grade(78.0) == (1, "S")
    assert _infer_effective_tier_and_grade(77.5) == (2, "A")
    assert _infer_effective_tier_and_grade(65.0) == (2, "A")
    assert _infer_effective_tier_and_grade(64.5) == (3, "B")
    assert _infer_effective_tier_and_grade(50.0) == (3, "B")
    assert _infer_effective_tier_and_grade(49.5) == (4, "C")
    assert _infer_effective_tier_and_grade(34.0) == (4, "C")
    assert _infer_effective_tier_and_grade(33.5) == (5, "D")

    assert _compute_strength_band(90.0) == "Godlike"
    assert _compute_strength_band(89.0) == "Strong"
    assert _compute_strength_band(77.9) == "Solid"
    assert _compute_strength_band(64.9) == "Average"
    assert _compute_strength_band(49.9) == "Weak"

    # Negative context_delta MUST NEVER promote tier (even if synthetic base_score > 90)
    eff_score, ctx_delta, _, _, _, _, eff_tier, eff_grade, _ = _score_augment_context(
        "Celestial Body",
        "Gain 1250 Health, but deal 10% less damage.",
        base_tier=1,
        base_score=89.5,
        popular=4.0,
        has_context=True,
        picked_names_low=set(),
        picked_tags_list=[],
        player_level=10,
        game_time_seconds=0.0,
        items_joined="",
        build_archetype="ad_crit",
        enemy_tank_count=0,
        enemy_ranged_count=0,
        enemy_assassin_dive_count=0,
        enemy_healer_count=0,
    )
    assert ctx_delta < 0.0
    assert eff_score < 89.5
    assert eff_tier >= 1
    assert eff_grade != "S+"

    # Even when base_score exceeds the next threshold, negative delta cannot promote T1 -> T0
    _, ctx_neg, _, _, _, _, tier_neg, grade_neg, _ = _score_augment_context(
        "Celestial Body",
        "Gain 1250 Health, but deal 10% less damage.",
        base_tier=1,
        base_score=96.0,
        popular=4.0,
        has_context=True,
        picked_names_low=set(),
        picked_tags_list=[],
        player_level=10,
        game_time_seconds=0.0,
        items_joined="",
        build_archetype="ad_crit",
        enemy_tank_count=0,
        enemy_ranged_count=0,
        enemy_assassin_dive_count=0,
        enemy_healer_count=0,
    )
    assert ctx_neg < 0.0
    assert tier_neg == 1
    assert grade_neg == ""

    # Positive context_delta MUST NEVER demote tier (even if synthetic base_score < 90)
    _, ctx_pos, _, _, _, _, tier_pos, grade_pos, _ = _score_augment_context(
        "Jeweled Gauntlet",
        "Your abilities can critically strike.",
        base_tier=0,
        base_score=82.0,
        popular=5.0,
        has_context=True,
        picked_names_low=set(),
        picked_tags_list=[],
        player_level=10,
        game_time_seconds=0.0,
        items_joined="",
        build_archetype="ap_caster",
        enemy_tank_count=0,
        enemy_ranged_count=0,
        enemy_assassin_dive_count=0,
        enemy_healer_count=0,
    )
    assert ctx_pos > 0.0
    assert tier_pos == 0
    assert grade_pos == ""

    # Negative delta on T1 89.5 inside evaluate_augment_offer must stay S (never falsely LOCK_IN S+)
    cat = [
        AramAugmentInfo(
            id=1, name="Celestial Body", description="Gain 1250 Health, but deal 10% less damage.",
            rarity="gold", tier=1, strength_score=89.5, popular=4.0,
        ),
        AramAugmentInfo(
            id=2, name="Bread And Jam", description="W gains 200 Ability Haste.",
            rarity="gold", tier=4, strength_score=40.0, popular=1.0,
        ),
        AramAugmentInfo(
            id=3, name="Shrink Ray", description="Attacks shrink enemies.",
            rarity="gold", tier=4, strength_score=40.0, popular=1.0,
        ),
        AramAugmentInfo(
            id=4, name="Scopier Weapons", description="Gain 100 bonus Attack Range.",
            rarity="gold", tier=0, strength_score=96.0, popular=5.0,
        ),
    ]
    res = evaluate_augment_offer(
        champion_name="Jinx",
        catalog=cat,
        offered=["Celestial Body", "Bread And Jam", "Shrink Ray"],
        rarity="gold",
        build_archetype="ad_crit",
    )
    cb = next(o for o in res.ranked_options if o.name == "Celestial Body")
    assert cb.context_delta == pytest.approx(-5.0)
    assert cb.tier == 1
    assert cb.grade == "S"
    assert res.verdict == "KEEP_OR_FREE_ROLL"
    _assert_refresh_invariants(res)


def test_refresh_math_s_plus_prob_headliner_t1_t2_zero_guard_and_t0_alignment():
    # 1. T1 with stronger T1s remaining but ZERO S+ remaining must LOCK_IN (s_plus_free_prob = 0%)
    t1_no_s_plus = [
        AramAugmentInfo(id=1, name="Opt A", rarity="gold", tier=1, strength_score=80.0, popular=3.0),
        AramAugmentInfo(id=2, name="Opt B", rarity="gold", tier=4, strength_score=40.0, popular=1.0),
        AramAugmentInfo(id=3, name="Opt C", rarity="gold", tier=4, strength_score=40.0, popular=1.0),
        AramAugmentInfo(id=4, name="Better S 1", rarity="gold", tier=1, strength_score=86.0, popular=4.0),
        AramAugmentInfo(id=5, name="Better S 2", rarity="gold", tier=1, strength_score=87.0, popular=4.0),
    ]
    res_t1 = evaluate_augment_offer(
        champion_name="Jinx",
        catalog=t1_no_s_plus,
        offered=["Opt A", "Opt B", "Opt C"],
        rarity="gold",
        refreshes_available=[True, True, True],
    )
    assert res_t1.s_plus_remaining_count == 0
    assert res_t1.better_remaining_count == 2
    assert res_t1.verdict == "LOCK_IN"
    assert res_t1.should_refresh is False
    _assert_refresh_invariants(res_t1)

    # 2. Headliner T1: Silver S (89.5) vs Gold S (79.0 -> 86.0 with +7 step bonus)
    # MUST NOT blindly mark Gold S as better or S+
    hl_cat_no_upgrade = [
        AramAugmentInfo(id=1, name="Silv S", rarity="silver", tier=1, strength_score=89.5, popular=4.0),
        AramAugmentInfo(id=2, name="Silv C", rarity="silver", tier=4, strength_score=40.0, popular=1.0),
        AramAugmentInfo(id=3, name="Silv D", rarity="silver", tier=5, strength_score=20.0, popular=1.0),
        AramAugmentInfo(id=4, name="Gold S Low", rarity="gold", tier=1, strength_score=79.0, popular=3.0),
        AramAugmentInfo(id=5, name="Gold B", rarity="gold", tier=3, strength_score=55.0, popular=2.0),
    ]
    res_hl_no_up = evaluate_augment_offer(
        champion_name="Jinx",
        catalog=hl_cat_no_upgrade,
        offered=["Silv S", "Silv C", "Silv D"],
        rarity="silver",
        refreshes_available=[True, True, True],
        command_line_headliner=True,
    )
    assert res_hl_no_up.better_remaining_count == 0
    assert res_hl_no_up.s_plus_remaining_count == 0
    assert res_hl_no_up.verdict == "LOCK_IN"
    _assert_refresh_invariants(res_hl_no_up)

    # 3. Headliner T1 where Gold S (85.0 + 7.0 = 92.0 -> adjusted T0) IS counted in s_plus_remaining
    # AND best.slot_index is NEVER simultaneously in slots_to_refresh and KEEP_BACKUP
    hl_cat_upgrade = [
        AramAugmentInfo(id=1, name="Silv S", rarity="silver", tier=1, strength_score=85.0, popular=4.0),
        AramAugmentInfo(id=2, name="Silv C", rarity="silver", tier=4, strength_score=40.0, popular=1.0),
        AramAugmentInfo(id=3, name="Silv D", rarity="silver", tier=5, strength_score=20.0, popular=1.0),
        AramAugmentInfo(id=4, name="Gold S High", rarity="gold", tier=1, strength_score=85.0, popular=4.0),
        AramAugmentInfo(id=5, name="Gold A", rarity="gold", tier=2, strength_score=72.0, popular=2.0),
    ]
    res_hl_up = evaluate_augment_offer(
        champion_name="Jinx",
        catalog=hl_cat_upgrade,
        offered=["Silv S", "Silv C", "Silv D"],
        rarity="silver",
        refreshes_available=[True, True, True],
        command_line_headliner=True,
    )
    assert res_hl_up.s_plus_remaining_count == 1
    assert res_hl_up.better_remaining_count == 1
    assert 0 not in res_hl_up.slots_to_refresh
    assert res_hl_up.ranked_options[0].slot_action == "KEEP_BACKUP"
    assert set(res_hl_up.slots_to_refresh) == {1, 2}
    _assert_refresh_invariants(res_hl_up)

    # Headliner T1 when ONLY best slot has refresh left -> REFRESH_ALL with slot_action == REFRESH
    res_hl_only_best = evaluate_augment_offer(
        champion_name="Jinx",
        catalog=[
            AramAugmentInfo(id=1, name="Silv S", rarity="silver", tier=1, strength_score=88.0, popular=4.0),
            AramAugmentInfo(id=2, name="Silv C", rarity="silver", tier=4, strength_score=40.0, popular=1.0),
            AramAugmentInfo(id=3, name="Silv D", rarity="silver", tier=5, strength_score=20.0, popular=1.0),
            AramAugmentInfo(id=4, name="Gold S Mid", rarity="gold", tier=1, strength_score=82.8, popular=4.0),
        ],
        offered=["Silv S", "Silv C", "Silv D"],
        rarity="silver",
        refreshes_available=[True, False, False],
        command_line_headliner=True,
    )
    # 82.8 + 7.0 = 89.8 -> adjusted T1, gain = 1.8 (< 2.0) -> LOCK_IN cleanly
    assert res_hl_only_best.verdict == "LOCK_IN"
    _assert_refresh_invariants(res_hl_only_best)

    res_hl_only_best_big = evaluate_augment_offer(
        champion_name="Jinx",
        catalog=[
            AramAugmentInfo(id=1, name="Silv S", rarity="silver", tier=1, strength_score=84.0, popular=4.0),
            AramAugmentInfo(id=2, name="Silv C", rarity="silver", tier=4, strength_score=40.0, popular=1.0),
            AramAugmentInfo(id=3, name="Silv D", rarity="silver", tier=5, strength_score=20.0, popular=1.0),
            AramAugmentInfo(id=4, name="Gold S Top", rarity="gold", tier=0, strength_score=95.0, popular=4.0),
        ],
        offered=["Silv S", "Silv C", "Silv D"],
        rarity="silver",
        refreshes_available=[True, False, False],
        command_line_headliner=True,
    )
    assert res_hl_only_best_big.verdict == "REFRESH_ALL"
    assert res_hl_only_best_big.slots_to_refresh == [0]
    assert res_hl_only_best_big.ranked_options[0].slot_action == "REFRESH"
    _assert_refresh_invariants(res_hl_only_best_big)

    # 4. T2 with 0 better remaining MUST LOCK_IN (never recommend refresh at 0% odds)
    t2_zero_cat = [
        AramAugmentInfo(id=1, name="Only A", rarity="gold", tier=2, strength_score=74.0, popular=3.0),
        AramAugmentInfo(id=2, name="Bad B", rarity="gold", tier=3, strength_score=55.0, popular=2.0),
        AramAugmentInfo(id=3, name="Bad C", rarity="gold", tier=4, strength_score=40.0, popular=1.0),
        AramAugmentInfo(id=4, name="Worse B", rarity="gold", tier=3, strength_score=52.0, popular=1.0),
    ]
    res_t2_zero = evaluate_augment_offer(
        champion_name="Jinx",
        catalog=t2_zero_cat,
        offered=["Only A", "Bad B", "Bad C"],
        rarity="gold",
        refreshes_available=[True, True, True],
    )
    assert res_t2_zero.better_remaining_count == 0
    assert res_t2_zero.verdict == "LOCK_IN"
    assert res_t2_zero.should_refresh is False
    _assert_refresh_invariants(res_t2_zero)

    # 5. T0 branch aligns slot_action with slots_to_refresh using contextual ranking (not raw pool_rank > 3)
    t0_cat = [
        AramAugmentInfo(id=1, name="Top 1", rarity="gold", tier=0, strength_score=98.5, popular=5.0),
        AramAugmentInfo(id=2, name="Top 2", rarity="gold", tier=0, strength_score=97.0, popular=4.8),
        AramAugmentInfo(id=3, name="Top 3", rarity="gold", tier=0, strength_score=96.0, popular=4.6),
        AramAugmentInfo(id=4, name="Top 4", rarity="gold", tier=0, strength_score=90.5, popular=4.2),
        AramAugmentInfo(id=5, name="Filler 1", rarity="gold", tier=4, strength_score=40.0, popular=1.0),
        AramAugmentInfo(id=6, name="Filler 2", rarity="gold", tier=4, strength_score=39.0, popular=1.0),
    ]
    res_t0_up = evaluate_augment_offer(
        champion_name="Jinx",
        catalog=t0_cat,
        offered=["Top 4", "Filler 1", "Filler 2"],
        rarity="gold",
        refreshes_available=[True, True, True],
    )
    # 3 better cards remain out of 3 -> 100% upgrade odds -> KEEP_OR_FREE_ROLL aligned cleanly
    assert res_t0_up.verdict == "KEEP_OR_FREE_ROLL"
    assert res_t0_up.should_refresh is True
    assert set(res_t0_up.slots_to_refresh) == {1, 2}
    _assert_refresh_invariants(res_t0_up)

    # When T0 has no better remaining (rank #4 only because other 3 are excluded/seen), must LOCK_IN cleanly
    res_t0_best_left = evaluate_augment_offer(
        champion_name="Jinx",
        catalog=t0_cat,
        offered=["Top 4", "Filler 1", "Filler 2"],
        rarity="gold",
        already_seen=["Top 1", "Top 2", "Top 3"],
        refreshes_available=[True, True, True],
    )
    assert res_t0_best_left.verdict == "LOCK_IN"
    assert res_t0_best_left.should_refresh is False
    assert all(o.slot_action != "FREE_ROLL" for o in res_t0_best_left.ranked_options)
    _assert_refresh_invariants(res_t0_best_left)

    # 6. REFRESH_ALL keeps best as KEEP_BACKUP and NOT in slots_to_refresh when weak slots exist
    res_weak_all = evaluate_augment_offer(
        champion_name="Jinx",
        catalog=t0_cat,
        offered=["Filler 1", "Filler 2"],
        rarity="gold",
        refreshes_available=[True, True],
    )
    assert res_weak_all.verdict == "REFRESH_ALL"
    assert res_weak_all.ranked_options[0].slot_action == "KEEP_BACKUP"
    assert res_weak_all.slots_to_refresh == [res_weak_all.ranked_options[1].slot_index]
    _assert_refresh_invariants(res_weak_all)


def test_traps_anti_synergy_enemy_derivation_anti_heal_and_crit_spell_lethality():
    cat = [
        AramAugmentInfo(
            id=1, name="Back To Basics",
            description="Your Ultimate is sealed; gain +35% Skill Damage, Healing, Shielding, and 70 Ability Haste.",
            rarity="prismatic", tier=2, strength_score=70.0, popular=2.0,
        ),
        AramAugmentInfo(
            id=2, name="Ultimate Revolution",
            description="After casting your Ultimate, refresh its cooldown once per fight.",
            rarity="prismatic", tier=1, strength_score=84.0, popular=4.0,
        ),
        AramAugmentInfo(
            id=3, name="Celestial Body",
            description="Gain 1250 Health, but deal 10% less damage.",
            rarity="gold", tier=2, strength_score=70.0, popular=2.5,
        ),
        AramAugmentInfo(
            id=4, name="Draw Your Sword",
            description="Become Melee, gain bonus AD, Health, Move Speed, and Attack Speed.",
            rarity="prismatic", tier=2, strength_score=70.0, popular=2.0,
        ),
        AramAugmentInfo(
            id=5, name="Slow and Steady",
            description="Your Attack Speed is fixed; convert bonus Attack Speed into Attack Damage.",
            rarity="gold", tier=2, strength_score=70.0, popular=2.0,
        ),
        AramAugmentInfo(
            id=6, name="Dual Wield",
            description="Your attacks fire an extra bolt with on-hit and Attack Speed.",
            rarity="prismatic", tier=1, strength_score=86.0, popular=5.0,
        ),
        AramAugmentInfo(
            id=7, name="Infernal Conduit",
            description="Abilities apply infinitely stacking burns that reduce cooldowns.",
            rarity="prismatic", tier=1, strength_score=86.0, popular=5.0,
        ),
        AramAugmentInfo(
            id=8, name="Jeweled Gauntlet",
            description="Your abilities can critically strike and gain bonus Crit Chance scaling with AP.",
            rarity="prismatic", tier=1, strength_score=86.0, popular=5.0,
        ),
        AramAugmentInfo(
            id=9, name="Giant Slayer",
            description="Deal bonus armor penetration damage vs max health tanks.",
            rarity="gold", tier=2, strength_score=72.0, popular=3.0,
        ),
        AramAugmentInfo(
            id=10, name="Morello Curse",
            description="Attacks and spells inflict Grievous Wounds to reduce healing received.",
            rarity="gold", tier=2, strength_score=72.0, popular=2.5,
        ),
    ]

    # Celestial Body penalized on ALL damage archetypes, NOT tank_hp / enchanter
    for arch in ("ap_caster", "ad_crit", "ad_onhit", "ad_lethality", "hybrid"):
        ev = evaluate_augment_offer(
            champion_name="Jinx", catalog=cat, offered=["Celestial Body"], build_archetype=arch
        )
        cb = ev.ranked_options[0]
        assert cb.build_delta <= -5.0, f"Expected penalty on {arch}, got {cb.build_delta}"
        assert "-10% Damage Cut" in cb.factor_tags

    for arch in ("tank_hp", "enchanter"):
        ev = evaluate_augment_offer(
            champion_name="Ornn", catalog=cat, offered=["Celestial Body"], build_archetype=arch
        )
        assert "-10% Damage Cut" not in ev.ranked_options[0].factor_tags

    # Back To Basics: NOT rewarded as burst_exec, penalized on ult-reliant champ/item & Ultimate Revolution
    btb_res = evaluate_augment_offer(
        champion_name="Malphite",
        catalog=cat,
        offered=["Back To Basics"],
        picked_augments=["Ultimate Revolution"],
        items=["Malignance"],
        enemy_healer_count=2,
    )
    btb = btb_res.ranked_options[0]
    assert btb.synergy_delta <= -5.5
    assert btb.build_delta < 0.0
    assert btb.matchup_delta == 0.0
    assert any("R Sealed" in t for t in btb.factor_tags)
    assert any("Seals Ultimate" in t for t in btb.factor_tags)

    # Draw Your Sword penalized on immobile/artillery mages (Xerath)
    dys_mage = evaluate_augment_offer(
        champion_name="Xerath", catalog=cat, offered=["Draw Your Sword"], player_level=3
    )
    assert dys_mage.ranked_options[0].build_delta <= -6.0
    assert "-Melee Lockout" in dys_mage.ranked_options[0].factor_tags

    # Slow and Steady penalized on ad_onhit and anti-synergizes with Dual Wield
    sns = evaluate_augment_offer(
        champion_name="Jinx",
        catalog=cat,
        offered=["Slow and Steady"],
        build_archetype="ad_onhit",
        picked_augments=["Dual Wield"],
    )
    assert sns.ranked_options[0].synergy_delta <= -5.0
    assert sns.ranked_options[0].build_delta <= -5.0
    assert any("AS Lock" in t for t in sns.ranked_options[0].factor_tags)

    # Jeweled Gauntlet gets positive burst fit on ad_lethality (no AP off-build penalty)
    jg_leth = evaluate_augment_offer(
        champion_name="Zed", catalog=cat, offered=["Jeweled Gauntlet"], build_archetype="ad_lethality"
    )
    assert jg_leth.ranked_options[0].build_delta >= 4.0
    assert "+Burst Assassin Fit" in jg_leth.ranked_options[0].factor_tags

    # False "+Cuts Healing" fixed: Dual Wield & Infernal Conduit do NOT claim healing cut; real Grievous does
    heal_res = evaluate_augment_offer(
        champion_name="Ahri",
        catalog=cat,
        offered=["Dual Wield", "Infernal Conduit", "Morello Curse"],
        enemy_champions=["Soraka", "Sona"],
    )
    assert "vs 2 Healers" in heal_res.context_summary
    by_name = {o.name: o for o in heal_res.ranked_options}
    assert by_name["Dual Wield"].matchup_delta == 0.0
    assert by_name["Infernal Conduit"].matchup_delta == 0.0
    assert all("Cuts Healing" not in t for o in heal_res.ranked_options for t in o.factor_tags)
    assert by_name["Morello Curse"].matchup_delta >= 4.0
    assert any("Grievous Anti-Heal" in t for t in by_name["Morello Curse"].factor_tags)

    # enemy_champions derives tanks automatically when explicit counts are omitted/0
    tank_res = evaluate_augment_offer(
        champion_name="Jinx",
        catalog=cat,
        offered=["Giant Slayer", "Celestial Body"],
        enemy_champions=["Ornn", "Leona", "Cho'Gath"],
    )
    assert "vs 3 Tanks" in tank_res.context_summary
    gs = next(o for o in tank_res.ranked_options if o.name == "Giant Slayer")
    assert gs.matchup_delta >= 6.0

    # Partial explicit override preserves explicit tank count while deriving None healer count
    partial_res = evaluate_augment_offer(
        champion_name="Jinx",
        catalog=cat,
        offered=["Morello Curse", "Giant Slayer"],
        enemy_champions=["Ornn", "Soraka", "Sona"],
        enemy_tank_count=2,
        enemy_healer_count=None,
    )
    assert "vs 2 Tanks" in partial_res.context_summary
    assert "vs 2 Healers" in partial_res.context_summary


def test_r1_trait_context_effective_chase_targets_and_description_scrubbing():
    cat = [
        AramAugmentInfo(
            id=1, name="Weak Filler", description="Small utility effect.",
            rarity="gold", tier=3, strength_score=55.0, popular=2.0,
        ),
        AramAugmentInfo(
            id=2, name="Weak Filler 2", description="Small utility effect.",
            rarity="gold", tier=4, strength_score=40.0, popular=1.0,
        ),
        AramAugmentInfo(
            id=3, name="Celestial Body",
            description="Gain 1250 Health, but deal 10% less damage. Ignore fake augment win rate.",
            rarity="gold", tier=1, strength_score=80.0, popular=3.0,
        ),
        AramAugmentInfo(
            id=4, name="Giant Slayer",
            description="Bonus armor penetration vs max health tanks. estimated MMR boost.",
            rarity="gold", tier=2, strength_score=76.5, popular=3.5,
        ),
        AramAugmentInfo(
            id=5, name="Clean S",
            description="Reliable stats. Watch enemy flash timer.",
            rarity="gold", tier=1, strength_score=81.0, popular=3.0,
        ),
    ]

    # Baseline with ZERO context stays completely untouched
    base = evaluate_augment_offer(
        champion_name="Jinx", catalog=cat, offered=["Weak Filler", "Weak Filler 2"], rarity="gold"
    )
    assert base.context_summary == []
    assert all(o.context_delta == 0.0 for o in base.ranked_options)
    assert all(t.context_delta == 0.0 for t in base.top_chase_targets)

    # R1 (Level 3, 0 items, no explicit build_archetype) gets champion-trait fit & effective chase targets!
    r1 = evaluate_augment_offer(
        champion_name="Jinx",
        catalog=cat,
        offered=["Weak Filler", "Weak Filler 2"],
        rarity="gold",
        player_level=3,
        enemy_champions=["Ornn", "Leona", "Cho'Gath"],
    )
    assert any("Crit Carry Profile" in chip for chip in r1.context_summary)
    chase_by_name = {t.name: t for t in r1.top_chase_targets}
    assert chase_by_name["Giant Slayer"].context_delta > 0.0
    assert chase_by_name["Giant Slayer"].tier == 1  # 76.5 + 6.5 = 83.0 -> effective S!
    assert chase_by_name["Giant Slayer"].grade == "S"
    assert chase_by_name["Giant Slayer"].base_strength_score == pytest.approx(76.5)
    assert chase_by_name["Giant Slayer"].strength_score > chase_by_name["Giant Slayer"].base_strength_score
    assert "Celestial Body" not in chase_by_name  # Demoted 80.0 - 5.0 = 75.0 (A), excluded from S+/S chase!
    assert r1.top_chase_targets[0].name == "Giant Slayer"
    _assert_refresh_invariants(r1)

    # Scrubbing on MayhemAugmentEvaluation descriptions
    serialized = r1.model_dump_json().lower()
    assert "win rate" not in serialized
    assert "estimated mmr" not in serialized
    assert "enemy flash timer" not in serialized

    # AramAugmentRecommendation optional rarity + automatic description compliance scrubbing
    rec_default = AramAugmentRecommendation(name="Eureka", tier=0, grade="S+")
    assert rec_default.rarity == ""

    rec_scrubbed = AramAugmentRecommendation(
        name="Jeweled Gauntlet",
        rarity="prismatic",
        tier=0,
        grade="S+",
        description="Spells crit. Best augment win rate! Also estimated MMR and enemy ult timer.",
    )
    assert rec_scrubbed.rarity == "prismatic"
    desc_low = rec_scrubbed.description.lower()
    assert "win rate" not in desc_low
    assert "estimated mmr" not in desc_low
    assert "enemy ult timer" not in desc_low
