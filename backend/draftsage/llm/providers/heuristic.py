"""Zero-token deterministic statistical Draft Engine (final resilient fallback).

Combines Riot Champion Mastery, recent personal match history win rate & form,
OP.GG win-rate-first patch statistics (preferring win rate over tier), full-board
cross-role counter deltas against ALL revealed enemy picks, synergies with ALL
ally picks & hovers, and both allied & enemy 5-champion composition profiles.
"""

from __future__ import annotations

import math
import re
import time
from typing import Any

from draftsage.llm.providers.base import LLMCallResult, LLMProvider
from draftsage.llm.schemas import (
    AramAugmentRecommendation,
    ChampionRecommendation,
    DraftRecommendationPayload,
    TokenUsage,
)


# Curated iconic Bot + Support 2v2 duo pairings (used to enrich Bot/Sup synergy when live OP.GG's
# top-10 popularity list omits a partner; live OP.GG negative duo deltas always override these!).
_ICONIC_BOT_DUOS: dict[frozenset[str], tuple[float, str]] = {
    frozenset({"lucian", "nami"}): (2.8, "Electro/Vigilance burst duo"),
    frozenset({"lucian", "milio"}): (2.6, "Range + Vigilance lane bully duo"),
    frozenset({"lucian", "braum"}): (2.5, "Instant passive stun all-in duo"),
    frozenset({"xayah", "rakan"}): (2.8, "Iconic Xayah+Rakan W/E synergy"),
    frozenset({"kog'maw", "lulu"}): (3.0, "Iconic Protect-the-Kog hypercarry duo"),
    frozenset({"kog'maw", "milio"}): (2.6, "Range-boosted hypercarry duo"),
    frozenset({"jinx", "lulu"}): (2.7, "Hypercarry peel + attack-speed duo"),
    frozenset({"jinx", "milio"}): (2.6, "Hypercarry range + cleanse duo"),
    frozenset({"jinx", "thresh"}): (2.4, "Lantern safety + chompers chain CC"),
    frozenset({"jinx", "braum"}): (2.2, "Frontline shield + reset protection"),
    frozenset({"twitch", "lulu"}): (2.7, "Stealth ambush + Whimsy hypercarry"),
    frozenset({"twitch", "yuumi"}): (2.4, "Stealth ambush buff duo"),
    frozenset({"vayne", "lulu"}): (2.4, "Anti-tank hypercarry peel duo"),
    frozenset({"vayne", "milio"}): (2.2, "Range + cleanse hypercarry duo"),
    frozenset({"zeri", "yuumi"}): (2.6, "Hyper-mobile enchanter duo"),
    frozenset({"zeri", "lulu"}): (2.5, "Hyper-mobile peel duo"),
    frozenset({"kai'sa", "nautilus"}): (2.9, "Point-click plasma stack + all-in"),
    frozenset({"kai'sa", "rell"}): (2.7, "AoE CC plasma stack engage"),
    frozenset({"kai'sa", "leona"}): (2.7, "Triple-CC plasma stack all-in"),
    frozenset({"kai'sa", "alistar"}): (2.5, "Combo knockup plasma stack"),
    frozenset({"kai'sa", "blitzcrank"}): (2.4, "Pick hook + isolated burst"),
    frozenset({"kai'sa", "thresh"}): (2.4, "Hook + lantern dive follow-up"),
    frozenset({"samira", "nautilus"}): (3.0, "Guaranteed knockup passive + all-in"),
    frozenset({"samira", "rell"}): (2.9, "AoE knockup + Samira passive reset"),
    frozenset({"samira", "alistar"}): (2.8, "Point-click knockup all-in duo"),
    frozenset({"samira", "leona"}): (2.7, "Lockdown dive all-in duo"),
    frozenset({"samira", "thresh"}): (2.4, "Hook + flay knockup trigger"),
    frozenset({"nilah", "taric"}): (2.9, "Double melee invulnerable heal duo"),
    frozenset({"nilah", "soraka"}): (2.5, "Amplified heal/shield XP lane"),
    frozenset({"nilah", "sona"}): (2.5, "Amplified shield + aura scaling"),
    frozenset({"nilah", "rell"}): (2.5, "AoE pull + melee engage combo"),
    frozenset({"draven", "nautilus"}): (2.7, "Level 2 kill-lane snowball duo"),
    frozenset({"draven", "thresh"}): (2.6, "Aggressive hook + lantern snowball"),
    frozenset({"draven", "leona"}): (2.5, "Heavy CC kill-lane duo"),
    frozenset({"draven", "janna"}): (2.4, "AD shield + disengage trade bully"),
    frozenset({"caitlyn", "lux"}): (2.8, "Snare-into-trap 100-0 siege lane"),
    frozenset({"caitlyn", "morgana"}): (2.6, "Bind-into-trap siege lane"),
    frozenset({"caitlyn", "karma"}): (2.4, "Double-range turret plate poke"),
    frozenset({"caitlyn", "neeko"}): (2.4, "Root-into-trap poke lane"),
    frozenset({"jhin", "xerath"}): (2.5, "Long-range artillery + W snare"),
    frozenset({"jhin", "lux"}): (2.5, "Root-into-W chain poke duo"),
    frozenset({"jhin", "zyra"}): (2.4, "Plant poke + root catch lane"),
    frozenset({"jhin", "karma"}): (2.4, "Move speed + root lane pressure"),
    frozenset({"jhin", "nami"}): (2.3, "E slow + W snare catch duo"),
    frozenset({"jhin", "swain"}): (2.4, "E pull + W chain lockdown"),
    frozenset({"ezreal", "karma"}): (2.6, "Dominant 2v2 poke + push duo"),
    frozenset({"ezreal", "lux"}): (2.3, "Long-range double-poke lane"),
    frozenset({"ezreal", "nami"}): (2.2, "Poke trade + sustain lane"),
    frozenset({"miss fortune", "leona"}): (2.7, "Lockdown into Bullet Time wombo"),
    frozenset({"miss fortune", "amumu"}): (2.7, "AoE stun into Bullet Time wombo"),
    frozenset({"miss fortune", "nautilus"}): (2.5, "Point-click CC into Bullet Time"),
    frozenset({"miss fortune", "rell"}): (2.6, "AoE group-up into Bullet Time"),
    frozenset({"miss fortune", "seraphine"}): (2.5, "Encore charm into Bullet Time"),
    frozenset({"miss fortune", "neeko"}): (2.4, "Pop Blossom into Bullet Time"),
    frozenset({"ashe", "seraphine"}): (2.6, "Frost slow into instant E root combo"),
    frozenset({"ashe", "braum"}): (2.5, "Perma-slow + passive stun lockdown"),
    frozenset({"ashe", "milio"}): (2.4, "Long-range chase + cleanse duo"),
    frozenset({"ashe", "zyra"}): (2.4, "Oppressive level 1 poke + slow"),
    frozenset({"varus", "karma"}): (2.4, "High-pressure poke + push lane"),
    frozenset({"varus", "lulu"}): (2.3, "On-hit attack speed + peel duo"),
    frozenset({"kalista", "thresh"}): (2.6, "Fate's Call + lantern playmaking"),
    frozenset({"kalista", "renata glasc"}): (2.6, "Bailout + Fate's Call skirmish"),
    frozenset({"kalista", "alistar"}): (2.5, "Fate's Call double-knockup engage"),
    frozenset({"tristana", "nautilus"}): (2.6, "Explosive level 2 all-in duo"),
    frozenset({"tristana", "rell"}): (2.5, "Jump-in + AoE lockdown all-in"),
    frozenset({"tristana", "leona"}): (2.5, "Level 2 burst all-in duo"),
    frozenset({"sivir", "yuumi"}): (2.4, "Safe waveclear + late-game zoomies"),
    frozenset({"sivir", "karma"}): (2.4, "Double-speed shove + skirmish duo"),
    frozenset({"sivir", "lulu"}): (2.3, "Teamfight speed + hyper-waveclear"),
    frozenset({"aphelios", "thresh"}): (2.6, "Lantern mobility for immobile carry"),
    frozenset({"aphelios", "lulu"}): (2.5, "Peel + attack speed scaling duo"),
    frozenset({"aphelios", "milio"}): (2.5, "Range + cleanse scaling duo"),
    frozenset({"smolder", "milio"}): (2.4, "Safe stacking + late-game range"),
    frozenset({"smolder", "lulu"}): (2.3, "Safe stacking + peel scaling"),
    frozenset({"ziggs", "lux"}): (2.3, "Double siege turret-melt lane"),
    frozenset({"ziggs", "nautilus"}): (2.3, "CC setup into Mega Inferno Bomb"),
    frozenset({"seraphine", "sona"}): (2.5, "Double-echo heal/shield teamfight"),
    frozenset({"seraphine", "senna"}): (2.5, "Fasting Senna + AP waveclear duo"),
    frozenset({"swain", "nautilus"}): (2.5, "Hook into guaranteed Swain passive"),
    frozenset({"swain", "leona"}): (2.4, "Chain CC drain-tank bot duo"),
    frozenset({"yunara", "lulu"}): (2.4, "Hypercarry peel + attack-speed duo"),
    frozenset({"yunara", "milio"}): (2.4, "Range + cleanse carry amplification"),
}

_HOOK_ENGAGE_SUPPORTS: set[str] = {
    "nautilus", "blitzcrank", "thresh", "leona", "rell", "pyke", "alistar", "amumu",
}
_POKE_ARTILLERY_SUPPORTS: set[str] = {
    "lux", "xerath", "vel'koz", "karma", "zyra", "brand", "senna", "morgana", "hwei", "mel", "neeko", "seraphine",
}
_ENCHANTER_SUSTAIN_SUPPORTS: set[str] = {
    "lulu", "nami", "soraka", "janna", "milio", "sona", "yuumi", "renata glasc",
}
_DISENGAGE_WARDEN_SUPPORTS: set[str] = {
    "braum", "janna", "renata glasc", "alistar", "morgana", "taric", "tahm kench", "poppy", "lulu", "milio",
}
_ANTI_HOOK_ADCS: set[str] = {
    "sivir", "ezreal", "xayah", "tristana", "lucian", "kai'sa", "vayne", "zeri",
}
_ANTI_POKE_ADCS: set[str] = {
    "sivir", "ezreal", "caitlyn", "jhin", "varus", "samira", "tristana", "draven", "ziggs", "seraphine",
}
_IMMOBILE_HYPERCARRY_ADCS: set[str] = {
    "jinx", "kog'maw", "aphelios", "varus", "jhin", "ashe", "miss fortune", "draven", "twitch", "smolder",
}
_ALLIN_SHORT_RANGE_ADCS: set[str] = {
    "samira", "nilah", "draven", "lucian", "kai'sa", "tristana", "kalista", "vayne",
}
_ALLIN_BOT_ADCS: set[str] = {
    "samira", "kai'sa", "draven", "tristana", "lucian", "nilah", "kalista", "miss fortune",
}
_SIEGE_POKE_ADCS: set[str] = {
    "caitlyn", "jhin", "ezreal", "varus", "ashe", "ziggs", "hwei", "seraphine",
}
_ICONIC_SOLO_JGL_DUOS: dict[frozenset[str], tuple[float, str]] = {
    frozenset({"yasuo", "diana"}): (2.8, "Diana Moonfall into Yasuo Last Breath wombo"),
    frozenset({"yasuo", "malphite"}): (2.7, "Unstoppable Force knockup into Yasuo wombo"),
    frozenset({"yasuo", "gragas"}): (2.5, "Explosive Cask knockup into Yasuo ult"),
    frozenset({"yasuo", "wukong"}): (2.6, "Cyclone knockup into Yasuo Last Breath"),
    frozenset({"yasuo", "vi"}): (2.4, "Point-click Cease and Desist into Yasuo"),
    frozenset({"yasuo", "zac"}): (2.5, "Elastic Slingshot knockup into Yasuo"),
    frozenset({"yasuo", "lee sin"}): (2.3, "Dragon's Rage knockup into Yasuo ult"),
    frozenset({"renekton", "elise"}): (2.7, "Point-click stun into guaranteed tower dive"),
    frozenset({"renekton", "nidalee"}): (2.6, "Point-click stun into max-range spear burst"),
    frozenset({"renekton", "taliyah"}): (2.3, "Ruthless Predator stun into Seismic Shove"),
    frozenset({"ahri", "vi"}): (2.5, "Point-click lockdown into guaranteed Charm pick"),
    frozenset({"galio", "jarvan iv"}): (2.6, "Cataclysm arena into Hero's Entrance wombo"),
    frozenset({"galio", "vi"}): (2.5, "Vi dive engage into Hero's Entrance"),
    frozenset({"galio", "nocturne"}): (2.5, "Paranoia collapse into Hero's Entrance"),
    frozenset({"galio", "camille"}): (2.5, "Hextech Ultimatum into Hero's Entrance"),
    frozenset({"twisted fate", "nocturne"}): (2.4, "Global Destiny + Paranoia sidelane collapse"),
    frozenset({"yone", "diana"}): (2.4, "Double-dive AoE teamfight wombo"),
    frozenset({"yone", "sejuani"}): (2.4, "Melee skirmish stacks Sejuani Permafrost"),
    frozenset({"pantheon", "taliyah"}): (2.4, "Point-click W stun into Taliyah W+E burst"),
    frozenset({"katarina", "amumu"}): (2.4, "AoE Mummy stun into Death Lotus reset"),
}
_ORIANNA_BALL_DELIVERY: set[str] = {
    "malphite", "jarvan iv", "zac", "wukong", "nocturne", "vi", "diana",
    "hecarim", "camille", "amumu", "kled", "maokai", "lee sin", "xin zhao", "rengar", "akali",
}
_SEJUANI_MELEE_PARTNERS: set[str] = {
    "yasuo", "yone", "jax", "irelia", "camille", "fiora", "riven", "renekton",
    "darius", "aatrox", "sett", "garen", "sylas", "katarina", "akali", "zed",
    "talon", "kassadin", "qiyana", "trundle", "ambessa", "ksante", "k'sante", "galio",
}
_SYLAS_PRIME_ULTS: set[str] = {
    "malphite", "alistar", "amumu", "gnar", "neeko", "swain", "ashe", "sejuani",
    "hecarim", "kennen", "leona", "renata glasc", "fiddlesticks", "diana", "yone",
    "mordekaiser", "cho'gath", "nautilus", "maokai", "ornn",
}
_ANTI_HEAL_DPS_CHAMPS: set[str] = {
    "varus", "katarina", "kled", "tristana", "brand", "zyra", "singed", "anivia",
    "miss fortune", "twitch", "lillia", "cassiopeia", "malzahar", "corki", "hwei", "morgana", "mel",
}
_ANTI_AA_CHAMPS: set[str] = {
    "jax", "shen", "teemo", "rammus", "malphite", "nilah", "poppy",
    "amumu", "leona", "nasus", "taric", "braum", "gragas",
}
_CHANNEL_RESET_THREATS: set[str] = {
    "katarina", "samira", "master yi", "bel'veth", "miss fortune", "vel'koz",
    "jhin", "malzahar", "fiddlesticks", "karthus", "nunu & willump",
    "warwick", "xerath", "lucian", "viego",
}
_INSTANT_INTERRUPT_COUNTERS: set[str] = {
    "alistar", "blitzcrank", "leona", "nautilus", "thresh", "vi", "maokai",
    "pantheon", "galio", "annie", "lissandra", "malzahar", "poppy", "janna",
    "lulu", "soraka", "syndra", "viktor", "kassadin", "cho'gath",
    "fiddlesticks", "elise", "skarner", "rek'sai",
}
_HIGH_MOBILITY_DASH_THREATS: set[str] = {
    "akali", "ambessa", "bel'veth", "camille", "ekko", "fizz", "gwen",
    "irelia", "kalista", "katarina", "kayn", "kha'zix", "kindred", "leblanc",
    "lee sin", "lucian", "naafiri", "nidalee", "qiyana", "rengar", "riven",
    "samira", "talon", "tristana", "viego", "yasuo", "yone", "zeri", "zed",
}
_ANTI_DASH_LOCKDOWN_CHAMPS: set[str] = {
    "poppy", "vex", "taliyah", "cassiopeia", "singed", "maokai", "lissandra",
    "malzahar", "vi", "nautilus", "alistar", "lulu", "galio", "milio",
    "rammus", "annie", "pantheon", "thresh", "leona",
}
_KEY_PROJECTILE_THREATS: set[str] = {
    "miss fortune", "ezreal", "caitlyn", "jhin", "jinx", "lucian", "nami",
    "ornn", "seraphine", "lux", "syndra", "ahri", "varus", "ashe", "sivir",
    "aphelios", "twisted fate", "draven", "kog'maw", "vel'koz", "smolder",
    "ziggs", "mel",
}
_PROJECTILE_DENIAL_CHAMPS: set[str] = {
    "yasuo", "braum", "samira", "mel", "sivir", "morgana", "fiora",
}
_ANTI_MELEE_PUNISHERS: set[str] = {
    "illaoi", "darius", "braum", "taric", "zyra", "brand", "swain",
    "fiddlesticks", "lillia", "anivia", "hecarim", "lissandra", "renata glasc",
    "sett", "rumble", "kennen", "udyr", "mordekaiser", "cassiopeia", "morgana",
}
_STEALTH_AMBUSH_THREATS: set[str] = {
    "akali", "evelynn", "kai'sa", "kha'zix", "leblanc", "neeko", "qiyana",
    "rengar", "shaco", "talon", "teemo", "twitch", "vayne", "wukong",
}
_ANTI_STEALTH_PEEL_CHAMPS: set[str] = {
    "lee sin", "twisted fate", "rengar", "lulu", "thresh", "leona",
    "morgana", "karma", "caitlyn", "janna", "alistar", "nautilus", "poppy",
}
_SIDELANE_SPLIT_MATCHERS: set[str] = {
    "jax", "fiora", "camille", "trundle", "tryndamere", "yorick", "gwen",
    "nasus", "sett", "darius", "ambessa", "shen", "mordekaiser", "riven",
    "illaoi",
}
_DISENGAGE_TEAMFIGHT_COUNTERS: set[str] = {
    "janna", "milio", "gragas", "poppy", "braum", "renata glasc", "alistar",
    "anivia", "taliyah", "ziggs", "trundle", "yorick", "fiora", "jax",
}
_HIGH_PRESSURE_GANK_JUNGLERS: set[str] = {
    "elise", "lee sin", "jarvan iv", "vi", "nocturne", "zac", "rek'sai",
    "xin zhao", "nunu & willump", "hecarim", "shaco", "evelynn", "maokai",
    "sejuani", "rammus", "nidalee", "briar", "ambessa",
}
_GANK_SETUP_LANERS: set[str] = {
    "renekton", "twisted fate", "lissandra", "annie", "pantheon", "galio",
    "ahri", "syndra", "leona", "nautilus", "thresh", "blitzcrank", "maokai",
    "camille", "malzahar", "lux", "morgana", "ryze",
}


_RED_FLAG_TAG_PRIORITY: dict[str, int] = {
    "WARN_4AP": 0,
    "WARN_4AD": 1,
    "NO_PEEL_DIVE": 2,
    "BLIND_RISK": 3,
    "WEAK_DUO": 4,
    "COLD_FORM": 5,
    "FIX_AD": 10,
    "FIX_AP": 10,
    "COUNTER_PICK": 12,
    "STYLE_FIT": 102,
    "STYLE_SHIELD": 102,
}


def prioritize_fit_tags(tags: list[str]) -> list[str]:
    """Keep critical red-flag warning tags first so downstream slicing never drops them."""
    seen: set[str] = set()
    unique: list[str] = []
    for t in tags:
        if t and t not in seen:
            seen.add(t)
            unique.append(t)
    unique.sort(key=lambda t: _RED_FLAG_TAG_PRIORITY.get(t, 100))
    return unique


class StatisticalFallbackProvider(LLMProvider):
    provider_id = "statistical_fallback"
    display_name = "Statistical Draft Engine (Zero-Token Fallback)"
    quota_note = (
        "Always available locally with 0 AI tokens — ranks all candidates by holistic 5-pillar scoring: "
        "team comp & AD/AP damage balance, direct/2v2/team counters, Bot/Sup duo synergy, OP.GG win rate, and comfort."
    )

    @staticmethod
    def _calibrate_confidence(
        score: float,
        *,
        mode: str = "pick",
        rank: int = 1,
        top_score: float | None = None,
    ) -> int:
        """Map raw composite score onto a smooth, differentiated [58, 96] confidence curve."""
        s = StatisticalFallbackProvider._finite_float(score, 50.0)
        if mode == "ban":
            center, scale = 65.0, 22.0
        else:
            center, scale = 90.0, 26.0

        def _sigmoid(val: float) -> float:
            z = max(-60.0, min(60.0, -(val - center) / scale))
            return 56.0 + 40.0 / (1.0 + math.exp(z))

        raw_conf = _sigmoid(s)
        if top_score is not None:
            top_s = StatisticalFallbackProvider._finite_float(top_score, s)
            gap = max(0.0, top_s - s)
            raw_conf -= min(10.0, gap * 0.25)
            if rank > 1 and gap >= 0.5:
                top_conf = int(max(58, min(96, round(_sigmoid(top_s)))))
                cap = max(58, top_conf - min(4, rank - 1))
                raw_conf = min(raw_conf, float(cap))
        return int(max(58, min(96, round(raw_conf))))

    async def check_availability(self) -> tuple[bool, str]:
        return (True, "Always ready (0 tokens, holistic multi-factor full-draft & ARAM/Mayhem scoring).")

    async def generate_recommendations(
        self,
        system_instruction: str,
        user_prompt: str,
        context: dict[str, Any],
        precomputed_scored: list[dict[str, Any]] | None = None,
    ) -> LLMCallResult:
        game_mode = context.get("game_mode", "draft")
        turn_type = context.get("turn_type", "pick")
        if game_mode in {"aram", "aram_mayhem"}:
            payload = self._recommend_aram_picks(context)
        elif turn_type == "ban":
            payload = self._recommend_bans(context, precomputed_scored=precomputed_scored)
        else:
            payload = self._recommend_picks(context, precomputed_scored=precomputed_scored)
        return LLMCallResult(
            payload=payload,
            provider_id=self.provider_id,
            model_used="draftsage-heuristic-v4",
            usage=TokenUsage(),
        )

    @classmethod
    def score_ban_candidates(cls, context: dict[str, Any]) -> list[dict[str, Any]]:
        """Score ban candidates using presence-weighted EV, self/ally hover protection,
        enemy combo denial, and proactive comp-punisher ban intelligence."""
        role = str(context.get("role", "MIDDLE") or "MIDDLE").upper()
        meta_stats: list[dict[str, Any]] = context.get("lane_meta", [])
        all_roles_meta: dict[str, list[dict[str, Any]]] = context.get("all_roles_meta", {})
        unavailable: set[str] = {c.lower() for c in context.get("unavailable_champions", [])}
        comfort_pool: list[str] = context.get("comfort_pool", [])
        ally_all: list[str] = context.get("ally_champions", [])
        ally_lower: set[str] = {c.lower() for c in ally_all}
        self_intent = str(context.get("self_intent_champion", "") or "")
        self_intent_low = self_intent.lower()
        never_ban_lower = unavailable | ally_lower | ({self_intent_low} if self_intent_low else set())
        self_intent_weaknesses: list[dict[str, Any]] = list(context.get("self_intent_weaknesses", []) or [])
        enemy_champs: list[str] = context.get("enemy_champions", [])
        enemy_champs_low: frozenset[str] = frozenset(str(e).lower() for e in enemy_champs)
        comp_needs: dict[str, Any] = context.get("team_comp_needs", {})
        champ_traits: dict[str, dict[str, Any]] = context.get("champion_traits", {})
        ranking_priority: str = context.get("opgg_ranking_priority", "win_rate")
        raw_mpr = context.get("opgg_min_pick_rate")
        min_pick_rate: float = 1.0 if raw_mpr is None else float(raw_mpr)

        threat_scores: dict[str, dict[str, Any]] = {}
        meta_by_low: dict[str, dict[str, Any]] = {}
        lane_meta_low: set[str] = set()
        for st in meta_stats:
            cname = str(st.get("champion_name", "")).lower()
            if cname:
                lane_meta_low.add(cname)
                if cname not in meta_by_low:
                    meta_by_low[cname] = st
        for r_stats in all_roles_meta.values():
            for st in r_stats:
                cname = str(st.get("champion_name", "")).lower()
                if cname and cname not in meta_by_low:
                    meta_by_low[cname] = st
        ally_roles_map: dict[str, str] = {
            str(v).lower(): str(k).upper()
            for k, v in (context.get("ally_roles") or {}).items()
            if v
        }

        from draftsage.services.ddragon import _CORE_CHAMPIONS

        canonical_name_by_low = {name.lower(): name for _, _, name, _, _, _ in _CORE_CHAMPIONS}

        def _add_tag(entry: dict[str, Any], tag_name: str) -> None:
            if tag_name not in entry["fit_tags"]:
                entry["fit_tags"].append(tag_name)

        def _find_meta_stat(
            cname_low: str,
            fallback_wr: float = 51.0,
            display_name: str = "",
        ) -> dict[str, Any]:
            found = meta_by_low.get(cname_low)
            if found is not None:
                return found
            canon = canonical_name_by_low.get(cname_low) or display_name or cname_low.title()
            return {
                "champion_name": canon,
                "win_rate": round(fallback_wr, 1),
                "win_rate_rank": 0,
                "tier": 2,
                "ban_rate": 1.5,
                "pick_rate": 1.5,
            }

        def _ensure_entry(stat: dict[str, Any], same_role: bool) -> dict[str, Any]:
            raw_name = str(stat.get("champion_name", "") or "")
            name_low = raw_name.lower()
            canon = (
                meta_by_low.get(name_low, {}).get("champion_name")
                or canonical_name_by_low.get(name_low)
                or raw_name
            )
            entry = threat_scores.get(name_low)
            if entry is None:
                wr = float(stat.get("win_rate", 50.0))
                br = float(stat.get("ban_rate", 5.0))
                pr = float(stat.get("pick_rate", 5.0))
                tier = int(stat.get("tier", 3))
                eff_wr = wr
                sample_pen = 0.0
                if pr < min_pick_rate:
                    shrink = max(0.0, min(1.0, pr / max(min_pick_rate, 0.1)))
                    eff_wr = 50.0 + (wr - 50.0) * shrink * 0.5
                    sample_pen = -14.0
                elif pr < 1.5 and br < 3.0:
                    sample_pen = -6.0
                # Presence-weighted EV rewards high-WR threats that also appear frequently
                presence = pr + br
                ev_lift = max(0.0, eff_wr - 50.0) * min(1.6, (pr + 3.0) / 8.5) * 1.15
                wr_weight = 10.5 if ranking_priority == "win_rate" else 5.0
                tier_weight = 0.25 if ranking_priority == "win_rate" else 3.2
                base = (
                    (eff_wr - 48.0) * wr_weight
                    + br * 1.1
                    + pr * 0.55
                    + (4 - tier) * tier_weight
                    + ev_lift
                    + sample_pen
                )
                raw_base = base
                if not same_role:
                    base = base * 0.72 if base > 0 else base - 4.0
                fit_tags: list[str] = []
                if wr >= 52.3 and pr >= min_pick_rate:
                    fit_tags.append("TOP_WR_BAN")
                if presence >= 22.0 and pr >= min_pick_rate:
                    fit_tags.append("HIGH_PRESENCE")
                stat_copy = {**stat, "champion_name": canon} if canon and raw_name != canon else stat
                entry = {
                    "stat": stat_copy,
                    "score": base,
                    "base_score": base,
                    "raw_base_score": raw_base,
                    "ally_threats": [],
                    "counters_hover": [],
                    "counters_pool": [],
                    "synergy_denial": [],
                    "comp_denial": [],
                    "style_shield": [],
                    "style_ban_bonus": 0.0,
                    "short_reason": "",
                    "partner_softened": False,
                    "fit_tags": fit_tags,
                    "pool_bonus": 0.0,
                    "pool_shield_seen": set(),
                    "pool_targets_hit": [],
                    "hover_bonus": 0.0,
                    "ally_shield_bonus": 0.0,
                    "ally_shield_seen": set(),
                    "synergy_denial_bonus": 0.0,
                    "synergy_denial_seen": set(),
                    "counters_hover_seen": False,
                    "delta": 0.0,
                    "presence": round(presence, 1),
                    "same_role": same_role,
                }
                threat_scores[name_low] = entry
            elif canon and entry["stat"].get("champion_name") != canon:
                entry["stat"] = {**entry["stat"], "champion_name": canon}
            return entry

        for stat in meta_stats:
            low = stat["champion_name"].lower()
            if low in never_ban_lower:
                continue
            _ensure_entry(stat, same_role=True)

        # Protect the player's own hovered champion (self_intent) from hard lane counters!
        if self_intent_low:
            seen_hover_ctrs: set[str] = set()
            for w in self_intent_weaknesses:
                opp = str(w.get("opponent", "") or "")
                opp_low = opp.lower()
                if not opp or opp_low in never_ban_lower or opp_low in seen_hover_ctrs:
                    continue
                seen_hover_ctrs.add(opp_low)
                raw_d = float(w.get("delta", -2.5))
                my_wr = float(w.get("win_rate", 46.5))
                delta = abs(raw_d) if raw_d != 0.0 else max(1.0, 50.0 - my_wr)
                opp_stat = _find_meta_stat(opp_low, 100.0 - my_wr, display_name=opp)
                entry = _ensure_entry(opp_stat, same_role=(opp_low in lane_meta_low))
                add_pts = min(28.0 - entry["hover_bonus"], delta * 5.8)
                if add_pts > 0:
                    entry["score"] += add_pts
                    entry["hover_bonus"] += add_pts
                entry["counters_hover"].append(
                    f"Hard-counters your hovered {self_intent} ({100.0 - my_wr:.1f}% WR vs {self_intent})"
                )
                entry["counters_hover_seen"] = True
                entry["delta"] = max(entry["delta"], delta)
                _add_tag(entry, "HOVER_CTR")

        # Prioritize high-WR threats across ALL roles that counter allies/hover or complete enemy combos
        for r_name, r_stats in all_roles_meta.items():
            same_role = r_name == role
            for stat in r_stats:
                low = stat["champion_name"].lower()
                if low in never_ban_lower:
                    continue
                for edge in stat.get("strong_against", []):
                    opp = edge["opponent"]
                    opp_low = opp.lower()
                    if self_intent_low and opp_low == self_intent_low:
                        entry = _ensure_entry(stat, same_role=same_role)
                        if not entry["counters_hover_seen"]:
                            entry["counters_hover_seen"] = True
                            delta = abs(float(edge.get("delta", 2.0)))
                            add_pts = min(28.0 - entry["hover_bonus"], delta * 5.8)
                            if add_pts > 0:
                                entry["score"] += add_pts
                                entry["hover_bonus"] += add_pts
                            enemy_wr = float(edge.get("win_rate", 52.5))
                            entry["counters_hover"].append(
                                f"Hard-counters your hovered {self_intent} ({enemy_wr:.1f}% WR vs {self_intent})"
                            )
                            entry["delta"] = max(entry["delta"], delta)
                            _add_tag(entry, "HOVER_CTR")
                    elif opp_low in ally_lower:
                        entry = _ensure_entry(stat, same_role=same_role)
                        if opp_low not in entry["ally_shield_seen"]:
                            entry["ally_shield_seen"].add(opp_low)
                            delta = abs(float(edge.get("delta", 2.0)))
                            add_pts = min(28.0 - entry["ally_shield_bonus"], delta * 5.2)
                            if add_pts > 0:
                                entry["score"] += add_pts
                                entry["ally_shield_bonus"] += add_pts
                            enemy_wr = float(edge.get("win_rate", 52.0))
                            entry["ally_threats"].append(
                                f"Counters ally {opp} ({enemy_wr:.1f}% WR vs {opp})"
                            )
                            entry["delta"] = max(entry["delta"], delta)
                            _add_tag(entry, "ALLY_SHIELD")
                if enemy_champs_low:
                    for syn in stat.get("synergies", []):
                        syn_ally = str(syn.get("ally", "") or "")
                        syn_ally_low = syn_ally.lower()
                        if syn_ally_low in enemy_champs_low:
                            raw_sd = syn.get("synergy_delta")
                            if raw_sd is not None:
                                s_delta = cls._finite_float(raw_sd, 0.0)
                            else:
                                syn_wr = cls._finite_float(syn.get("win_rate"), 50.0)
                                s_delta = syn_wr - 50.0
                            if s_delta <= 0.0:
                                continue
                            entry = _ensure_entry(stat, same_role=same_role)
                            if syn_ally_low in entry["synergy_denial_seen"]:
                                continue
                            entry["synergy_denial_seen"].add(syn_ally_low)
                            add_pts = min(18.0 - entry["synergy_denial_bonus"], s_delta * 4.8)
                            if add_pts > 0:
                                entry["score"] += add_pts
                                entry["synergy_denial_bonus"] += add_pts
                            syn_wr_disp = cls._finite_float(syn.get("win_rate"), 50.0 + s_delta)
                            entry["synergy_denial"].append(
                                f"Denies {syn_ally}+{stat['champion_name']} combo ({syn_wr_disp}% WR)"
                            )
                            _add_tag(entry, "COMBO_DENY")

        # Protect hovered/picked teammates via live OP.GG weakness edges (deduped per (ban_target, ally))
        ally_hover_weaknesses: dict[str, list[dict[str, Any]]] = context.get("ally_hover_weaknesses") or {}
        for ally_name, w_list in ally_hover_weaknesses.items():
            ally_n_low = str(ally_name or "").lower()
            if not ally_n_low or ally_n_low == self_intent_low:
                continue
            ally_role = ally_roles_map.get(ally_n_low, "")
            for w in w_list or []:
                opp = str(w.get("opponent", "") or "")
                opp_low = opp.lower()
                if not opp or opp_low in never_ban_lower:
                    continue
                raw_d = float(w.get("delta", -2.5))
                ally_wr = float(w.get("win_rate", 46.5))
                delta = abs(raw_d) if raw_d != 0.0 else max(1.0, 50.0 - ally_wr)
                opp_stat = _find_meta_stat(opp_low, 100.0 - ally_wr, display_name=opp)
                opp_role = str(opp_stat.get("role") or "").upper()
                if ally_role:
                    is_same_role = ally_role == role
                elif opp_role:
                    is_same_role = opp_role == role
                else:
                    is_same_role = opp_low in lane_meta_low
                entry = _ensure_entry(opp_stat, same_role=is_same_role)
                if ally_n_low in entry["ally_shield_seen"]:
                    continue
                entry["ally_shield_seen"].add(ally_n_low)
                add_pts = min(28.0 - entry["ally_shield_bonus"], delta * 5.2)
                if add_pts > 0:
                    entry["score"] += add_pts
                    entry["ally_shield_bonus"] += add_pts
                entry["ally_threats"].append(
                    f"Counters ally {ally_name} ({100.0 - ally_wr:.1f}% WR vs {ally_name})"
                )
                entry["delta"] = max(entry["delta"], delta)
                _add_tag(entry, "ALLY_SHIELD")

        # Proactive Solo Queue Comp-Punisher Bans: eliminate champions that exploit your hovered squad's profile
        pure_ad_c = int(comp_needs.get("pure_ad_count", comp_needs.get("ad_count", 0)) or 0)
        pure_ap_c = int(comp_needs.get("pure_ap_count", comp_needs.get("ap_count", 0)) or 0)
        ad_c = int(comp_needs.get("ad_count", 0) or 0)
        ap_c = int(comp_needs.get("ap_count", 0) or 0)
        if self_intent_low and self_intent_low not in ally_lower:
            s_dmg = champ_traits.get(self_intent_low, {}).get("damage_type", "")
            if s_dmg == "AD":
                pure_ad_c += 1
                ad_c += 1
            elif s_dmg == "AP":
                pure_ap_c += 1
                ap_c += 1
        all_hovered_low = ally_lower | ({self_intent_low} if self_intent_low else set())
        has_immobile_ally_carry = bool(all_hovered_low.intersection(_IMMOBILE_HYPERCARRY_ADCS))
        ally_has_peel = int(comp_needs.get("peel_count", 0) or 0) >= 1

        ban_anti_ad = pure_ad_c >= 3 or (ad_c >= 2 and ap_c == 0)
        ban_anti_ap = pure_ap_c >= 3 or (ap_c >= 2 and ad_c == 0)
        min_comp_ban_pr = max(min_pick_rate, 2.0)
        if ban_anti_ad or ban_anti_ap or (has_immobile_ally_carry and not ally_has_peel):
            for entry in threat_scores.values():
                cname_low = entry["stat"]["champion_name"].lower()
                c_traits = set(champ_traits.get(cname_low, {}).get("traits", []))
                raw_pr = entry["stat"].get("pick_rate")
                pr = 5.0 if raw_pr is None else float(raw_pr)
                if ban_anti_ad and "anti_ad" in c_traits and pr >= min_comp_ban_pr:
                    entry["score"] += 11.5
                    entry["comp_denial"].append("Hard-punishes your AD-heavy draft with armor stacking")
                    _add_tag(entry, "COMP_PUNISHER")
                elif ban_anti_ap and "anti_ap" in c_traits and pr >= min_comp_ban_pr:
                    entry["score"] += 10.5
                    entry["comp_denial"].append("Hard-punishes your AP-heavy draft with MR scaling")
                    _add_tag(entry, "COMP_PUNISHER")
                if (
                    has_immobile_ally_carry
                    and not ally_has_peel
                    and pr >= 3.5
                    and c_traits.intersection({"assassin", "diver"})
                ):
                    entry["score"] += 6.0
                    entry["comp_denial"].append("Exploits immobile hovered carry without allied peel")
                    _add_tag(entry, "COMP_PUNISHER")

        # Red-side B1 First-Pick Power Denial & Multi-Role Blind Flex Threat Bans
        pick_side = str(context.get("my_side") or context.get("pick_side") or "").lower()
        check_first_pick_deny = pick_side == "red" and len(enemy_champs) == 0
        check_flex_ban = len(enemy_champs) <= 2
        if check_first_pick_deny or check_flex_ban:
            for entry in threat_scores.values():
                st = entry["stat"]
                cname_low = st["champion_name"].lower()
                pr = float(st.get("pick_rate", 5.0))
                wr = float(st.get("win_rate", 50.0))
                br = float(st.get("ban_rate", 5.0))
                tier = int(st.get("tier", 3) or 3)
                if check_first_pick_deny and pr >= min_pick_rate and (tier == 1 or wr >= 52.5 or br >= 18.0):
                    entry["score"] += 5.5
                    entry["comp_denial"].append("Denies Blue-side B1 OP first-pick blind priority")
                    _add_tag(entry, "FIRST_PICK_DENY")
                roles_list = champ_traits.get(cname_low, {}).get("roles", [])
                if check_flex_ban and len(roles_list) >= 2 and pr >= min_pick_rate and wr >= 50.5:
                    entry["score"] += 3.5
                    roles_lbl = "/".join(str(r).upper() for r in roles_list[:3])
                    entry["comp_denial"].append(f"High-priority multi-role flex threat ({roles_lbl})")
                    _add_tag(entry, "FLEX_THREAT")

        # Recency-weighted personal pool protection (live OP.GG recent_pool_weaknesses first, comfort_pool fallback)
        pool_cap = 18.0 if not self_intent_low else 10.0
        pool_mult = 3.8 if not self_intent_low else 2.6
        combined_personal_cap = 22.0 if not self_intent_low else 15.0
        covered_pool_lows: set[str] = set()

        recent_pool_targets: list[dict[str, Any]] = list(context.get("recent_pool_targets") or [])
        recent_pool_weaknesses: dict[str, list[dict[str, Any]]] = context.get("recent_pool_weaknesses") or {}
        for rt in recent_pool_targets:
            target_name = str(rt.get("champion") or "").strip()
            target_low = target_name.lower()
            if not target_name or target_low == self_intent_low:
                continue
            covered_pool_lows.add(target_low)
            weight = max(0.3, min(1.0, float(rt.get("weight", 0.8) or 0.8)))
            w_edges = recent_pool_weaknesses.get(target_name) or recent_pool_weaknesses.get(target_low) or []
            for weak in w_edges:
                opp = str(weak.get("opponent", "") or "").strip()
                opp_low = opp.lower()
                if not opp or opp_low in never_ban_lower:
                    continue
                my_wr = float(weak.get("win_rate", 50.0))
                raw_d = float(weak.get("delta", 0.0) or 0.0)
                if my_wr >= 50.0 or raw_d >= 0.0:
                    continue
                delta = abs(raw_d) if raw_d != 0.0 else max(0.5, 50.0 - my_wr)
                opp_stat = _find_meta_stat(opp_low, 100.0 - my_wr, display_name=opp)
                entry = _ensure_entry(opp_stat, same_role=(opp_low in lane_meta_low))
                dedup_key = (opp_low, target_low)
                if dedup_key in entry["pool_shield_seen"]:
                    continue
                entry["pool_shield_seen"].add(dedup_key)
                if target_name not in entry["pool_targets_hit"]:
                    entry["pool_targets_hit"].append(target_name)
                add_pts = min(pool_cap - entry["pool_bonus"], delta * pool_mult * weight)
                if add_pts > 0.0:
                    entry["score"] += add_pts
                    entry["pool_bonus"] += add_pts
                if len(entry["pool_targets_hit"]) == 2:
                    multi_bonus = min(pool_cap - entry["pool_bonus"], 2.5)
                    if multi_bonus > 0.0:
                        entry["score"] += multi_bonus
                        entry["pool_bonus"] += multi_bonus
                enemy_wr = 100.0 - my_wr
                entry["counters_pool"].append(
                    f"Hard-counters your recent {target_name} ({enemy_wr:.1f}% WR vs {target_name})"
                )
                entry["delta"] = max(entry["delta"], delta)
                _add_tag(entry, "POOL_PROTECT")

        comfort_lower = {c.lower() for c in comfort_pool} - covered_pool_lows - ({self_intent_low} if self_intent_low else set())
        for stat in meta_stats:
            st_name = str(stat.get("champion_name") or "").strip()
            st_low = st_name.lower()
            if st_low not in comfort_lower:
                continue
            for weak in stat.get("weak_against", []):
                opp = str(weak.get("opponent", "") or "").strip()
                opp_low = opp.lower()
                if not opp or opp_low in never_ban_lower:
                    continue
                my_wr = float(weak.get("win_rate", 50.0))
                raw_d = float(weak.get("delta", 0.0) or 0.0)
                if my_wr >= 50.0 or raw_d >= 0.0:
                    continue
                delta = abs(raw_d) if raw_d != 0.0 else max(0.5, 50.0 - my_wr)
                opp_stat = _find_meta_stat(opp_low, 100.0 - my_wr, display_name=opp)
                entry = _ensure_entry(opp_stat, same_role=True)
                dedup_key = (opp_low, st_low)
                if dedup_key in entry["pool_shield_seen"]:
                    continue
                entry["pool_shield_seen"].add(dedup_key)
                if st_name not in entry["pool_targets_hit"]:
                    entry["pool_targets_hit"].append(st_name)
                add_pts = min(pool_cap - entry["pool_bonus"], delta * pool_mult * 0.50)
                if add_pts > 0.0:
                    entry["score"] += add_pts
                    entry["pool_bonus"] += add_pts
                enemy_wr = 100.0 - my_wr
                entry["counters_pool"].append(
                    f"Counters your {st_name} ({enemy_wr:.1f}% WR vs {st_name})"
                )
                entry["delta"] = max(entry["delta"], delta)
                _add_tag(entry, "POOL_PROTECT")

        # Playstyle-Shield Bans: protect the player's longitudinal vulnerabilities (capped pool+style <= combined_personal_cap)
        player_playstyle = context.get("player_playstyle")
        if player_playstyle:
            from draftsage.services.playstyle import (
                resolve_role_playstyle_axes,
                score_ban_playstyle_shield,
            )

            _, ps_conf = resolve_role_playstyle_axes(player_playstyle, role)
            if ps_conf >= 0.35:
                # Ensure relevant cross-role threats (BOT<->UTILITY partner, early gank junglers, divers) enter threat_scores
                for r_name, r_stats in all_roles_meta.items():
                    r_up = str(r_name or "").upper()
                    same_r = r_up == role
                    for stat in r_stats:
                        cname = str(stat.get("champion_name", "") or "")
                        low = cname.lower()
                        if not cname or low in never_ban_lower or low in threat_scores:
                            continue
                        raw_pr = stat.get("pick_rate")
                        pr = 5.0 if raw_pr is None else float(raw_pr)
                        wr = float(stat.get("win_rate", 50.0))
                        br = float(stat.get("ban_rate", 5.0))
                        shield = score_ban_playstyle_shield(
                            cname,
                            r_up,
                            role,
                            player_playstyle,
                            has_self_hover=bool(self_intent_low),
                            ally_has_peel=ally_has_peel,
                            pick_rate=pr,
                            min_pick_rate=min_pick_rate,
                            eff_wr=wr,
                            ban_rate=br,
                        )
                        if shield["is_style_shield"]:
                            _ensure_entry(stat, same_role=same_r)

                for entry in threat_scores.values():
                    st = entry["stat"]
                    cname = str(st.get("champion_name", "") or "")
                    c_role = str(st.get("role") or (role if entry["same_role"] else "")).upper()
                    raw_pr = st.get("pick_rate")
                    pr = 5.0 if raw_pr is None else float(raw_pr)
                    wr = float(st.get("win_rate", 50.0))
                    br = float(st.get("ban_rate", 5.0))
                    shield = score_ban_playstyle_shield(
                        cname,
                        c_role,
                        role,
                        player_playstyle,
                        has_self_hover=bool(self_intent_low),
                        ally_has_peel=ally_has_peel,
                        pick_rate=pr,
                        min_pick_rate=min_pick_rate,
                        eff_wr=wr,
                        ban_rate=br,
                    )
                    if not shield["is_style_shield"]:
                        continue
                    headroom = max(0.0, combined_personal_cap - float(entry["pool_bonus"]))
                    applied_bonus = min(headroom, float(shield["ban_bonus"]))
                    if applied_bonus <= 0.0:
                        continue
                    entry["score"] += applied_bonus
                    entry["style_ban_bonus"] = round(applied_bonus, 2)
                    entry["short_reason"] = str(shield["short_reason"] or "")[:22]
                    if shield["reason"]:
                        entry["style_shield"].append(str(shield["reason"]))
                    # Soften 0.72 off-role discount to 0.88 ONLY for BOTTOM <-> UTILITY partner threats
                    if (
                        not entry["same_role"]
                        and not entry["partner_softened"]
                        and shield["is_bot_partner_threat"]
                        and float(entry["raw_base_score"]) > 0.0
                    ):
                        entry["score"] += float(entry["raw_base_score"]) * (0.88 - 0.72)
                        entry["partner_softened"] = True
                    _add_tag(entry, "STYLE_SHIELD")

        ranked = sorted(threat_scores.values(), key=lambda x: x["score"], reverse=True)
        return ranked

    def _recommend_bans(
        self,
        context: dict[str, Any],
        precomputed_scored: list[dict[str, Any]] | None = None,
    ) -> DraftRecommendationPayload:
        role = str(context.get("role", "MIDDLE") or "MIDDLE").upper()
        comfort_pool: list[str] = context.get("comfort_pool", [])
        ally_all: list[str] = context.get("ally_champions", [])
        self_intent = str(context.get("self_intent_champion", "") or "")
        ranked = precomputed_scored if precomputed_scored is not None else self.score_ban_candidates(context)

        top_score = float(ranked[0]["score"]) if ranked else None
        recs: list[ChampionRecommendation] = []
        for idx, item in enumerate(ranked[:4], start=1):
            stat = item["stat"]
            name = stat["champion_name"]
            wr = float(stat.get("win_rate", 51.0))
            wr_rank = int(stat.get("win_rate_rank", 0) or 0)
            tier = int(stat.get("tier", 2) or 2)
            hover_threats = list(dict.fromkeys(item["counters_hover"]))
            ally_threats = list(dict.fromkeys(item["ally_threats"]))
            pool_threats = list(dict.fromkeys(item["counters_pool"]))
            pool_targets = list(dict.fromkeys(item.get("pool_targets_hit") or []))
            comp_denials = list(dict.fromkeys(item["comp_denial"]))
            synergy_denials = list(dict.fromkeys(item["synergy_denial"]))
            style_shields = list(dict.fromkeys(item.get("style_shield") or []))
            all_threats = [*hover_threats, *ally_threats, *comp_denials, *style_shields, *pool_threats]

            def _pool_rationale() -> str:
                wr_match_p = re.search(r"\((\d+(?:\.\d+)?)%\s*WR\b", pool_threats[0]) if pool_threats else None
                wr_txt = f" ({wr_match_p.group(1)}% WR)" if wr_match_p else ""
                if len(pool_targets) >= 2:
                    return f"Hard-counters your recent {pool_targets[0]} & {pool_targets[1]}{wr_txt}."
                if pool_threats and pool_threats[0].startswith("Hard-counters your recent "):
                    p_name = pool_threats[0].split("(")[0].removeprefix("Hard-counters your recent ").strip()
                    return f"Hard-counters your recent {p_name}{wr_txt}."
                p_name = pool_threats[0].split("(")[0].removeprefix("Counters your ").strip() if pool_threats else "main"
                return f"Checks your {p_name} comfort pick{wr_txt}."

            stat_role = str(stat.get("role") or role).upper()
            wr_label = f"{wr:.1f}% OP.GG WR" + (f" (#{wr_rank} in {stat_role})" if wr_rank else "")
            if hover_threats:
                tag = "Hover Counter Ban"
                wr_match = re.search(r"\((\d+(?:\.\d+)?)%\s*WR\b", hover_threats[0])
                planned = self_intent or "pick"
                rationale = (
                    f"Hard-counters your planned {planned} ({wr_match.group(1)}% WR)."
                    if wr_match
                    else f"Shuts down your planned {planned} in lane."
                )
            elif ally_threats:
                tag = "Team Counter Ban"
                first_ally = ally_threats[0].split("(")[0].removeprefix("Counters ally ").strip()
                wr_match = re.search(r"\((\d+(?:\.\d+)?)%\s*WR\b", ally_threats[0])
                if len(ally_threats) >= 2:
                    second_ally = ally_threats[1].split("(")[0].removeprefix("Counters ally ").strip()
                    rationale = f"Punishes both {first_ally} and {second_ally} in draft."
                elif wr_match:
                    rationale = f"Counters allied {first_ally} ({wr_match.group(1)}% WR)."
                else:
                    rationale = f"Strong counter into allied {first_ally}."
            elif synergy_denials:
                tag = "Combo Denial Ban"
                combo_raw = synergy_denials[0].split("(")[0].removeprefix("Denies ").removesuffix(" combo").strip()
                wr_match = re.search(r"\((\d+(?:\.\d+)?)%\s*WR\b", synergy_denials[0])
                rationale = (
                    f"Breaks up the {combo_raw} duo ({wr_match.group(1)}% WR)."
                    if wr_match
                    else f"Denies the dangerous {combo_raw} synergy."
                )
            elif "COMP_PUNISHER" in item["fit_tags"]:
                tag = "Comp Shield Ban"
                c0 = comp_denials[0] if comp_denials else ""
                if "AD-heavy" in c0:
                    rationale = "Stacks armor and punishes your AD-heavy comp."
                elif "AP-heavy" in c0:
                    rationale = "Stacks MR and shuts down your AP-heavy draft."
                elif "immobile" in c0:
                    rationale = "Easily dives your immobile carry without peel."
                else:
                    rationale = f"{c0.rstrip('.')}." if c0 else "Punishes a major weakness in your hovered comp."
            elif "FIRST_PICK_DENY" in item["fit_tags"]:
                tag = "First-Pick Power Ban"
                rationale = "Denies Blue-side B1 priority on a strong blind pick."
            elif (
                not self_intent
                and pool_threats
                and (float(item.get("pool_bonus", 0.0) or 0.0) >= 8.0 or len(pool_threats) >= 2)
            ):
                tag = "Pool Protector Ban"
                rationale = _pool_rationale()
            elif wr >= 52.3:
                tag = "Top Win-Rate Ban"
                rationale = (
                    f"High-priority {stat_role} threat with {float(stat.get('ban_rate', 8.0)):.1f}% ban presence."
                )
            elif "FLEX_THREAT" in item["fit_tags"]:
                tag = "Flex Threat Ban"
                c0 = comp_denials[0] if comp_denials else ""
                roles_match = re.search(r"\(([A-Z/]+)\)", c0)
                rationale = (
                    f"Removes a high-priority {roles_match.group(1)} flex threat."
                    if roles_match
                    else "Removes a high-priority multi-role flex threat."
                )
            elif comp_denials:
                tag = "Comp Shield Ban"
                rationale = f"{comp_denials[0].rstrip('.')}."
            elif style_shields:
                tag = "Playstyle Shield Ban"
                rationale = f"{style_shields[0].rstrip('.')}."
            elif pool_threats:
                tag = "Pool Protector Ban"
                rationale = _pool_rationale()
            else:
                tag = "High-Threat Ban"
                rationale = (
                    f"Consistent {stat_role} threat at {float(stat.get('pick_rate', 8.0)):.1f}% pick "
                    f"and {float(stat.get('ban_rate', 10.0)):.1f}% ban rate."
                )

            conf = self._calibrate_confidence(item["score"], mode="ban", rank=idx, top_score=top_score)
            protected_names = list(
                dict.fromkeys(([self_intent] if self_intent else []) + ally_all + comfort_pool)
            )[:3]
            recs.append(
                ChampionRecommendation(
                    rank=idx,
                    champion_name=name,
                    tag=tag,
                    confidence_score=conf,
                    meta_win_rate=wr,
                    win_rate_rank=wr_rank,
                    opgg_tier=tier,
                    matchup_delta=round(float(item["delta"]), 1),
                    rationale=rationale,
                    counter_notes=all_threats[:3]
                    or [f"{wr_label} · {stat.get('pick_rate', 7.0)}% PR"],
                    synergy_notes=synergy_denials[:2]
                    or [f"Protects {', '.join(protected_names) or 'your squad'}"],
                    tradeoff="Leaves alternative high-WR lane threats open; ban whichever disrupts your planned pick most.",
                )
            )

        recs = self._pad_recommendations_to_min(
            recs,
            context=context,
            turn_type="ban",
            game_mode="draft",
        )
        protected_count = len(ally_all) + (1 if self_intent and self_intent.lower() not in {a.lower() for a in ally_all} else 0)
        return DraftRecommendationPayload(
            turn_type="ban",
            strategic_summary=(
                f"Win-rate-first ban analysis for {role} across {len(ranked)} candidates, "
                f"protecting {protected_count} planned/allied picks."
            ),
            team_comp_gap=context.get(
                "team_comp_gap", "Early ban phase — eliminate highest win-rate counters to your team."
            ),
            recommendations=recs,
        )

    @classmethod
    def score_pick_candidates(cls, context: dict[str, Any]) -> list[dict[str, Any]]:
        """Score every available pick candidate across all 5 holistic draft pillars.

        Shared single source of truth for Stage 1 (instant non-LLM engine) and Stage 2
        (LLM candidate shortlisting + per-candidate signal synthesis):
          1. 5v5 Team Comp & AD/AP Damage Balance (never stack 4+ AP / 4+ AD; frontline/engage/anti-tank/anti-dive)
          2. Direct Lane + 2v2 Bot-Lane + Full Enemy Team + Predicted Lane Counters (with cheese PR shrinkage)
          3. Bidirectional Bot/Support Duo & Team Synergy (separating positive duos vs negative anti-synergies!)
          4. OP.GG Win Rate (WR > Tier)
          5. Personal Riot Mastery & Recent Form (strictly bounded secondary tie-breaker)
        """
        role = str(context.get("role", "MIDDLE") or "MIDDLE").upper()
        meta_stats: list[dict[str, Any]] = context.get("lane_meta", [])
        unavailable: set[str] = {c.lower() for c in context.get("unavailable_champions", [])}
        enemy_champs: list[str] = context.get("enemy_champions", [])
        ally_champs: list[str] = context.get("ally_champions", [])
        recent_map: dict[str, dict[str, Any]] = {
            c["champion_name"].lower(): c for c in context.get("recent_champions", [])
        }
        mastery_map: dict[str, dict[str, Any]] = {
            c["champion_name"].lower(): c for c in context.get("masteries", [])
        }
        comp_needs: dict[str, Any] = context.get("team_comp_needs", {})
        enemy_comp: dict[str, Any] = context.get("enemy_comp_threats", {})
        enemy_threats: set[str] = set(enemy_comp.get("threat_tags", []))
        enemy_weaknesses: dict[str, list[dict[str, Any]]] = context.get("enemy_board_weaknesses", {})
        enemy_strengths: dict[str, list[dict[str, Any]]] = context.get("enemy_board_strengths", {})
        predicted_weaknesses: dict[str, list[dict[str, Any]]] = context.get("predicted_enemy_weaknesses", {})
        predicted_strengths: dict[str, list[dict[str, Any]]] = context.get("predicted_enemy_strengths", {})
        ally_synergies_board: dict[str, list[dict[str, Any]]] = context.get("ally_board_synergies", {})
        lane_read: dict[str, Any] = context.get("lane_matchup_read", {})
        direct_enemy_opp = str(lane_read.get("enemy_lane_opponent", "") or "")
        direct_enemy_status = str(lane_read.get("enemy_lane_status", "") or "")
        enemy_lane_partner = str(lane_read.get("enemy_lane_partner", "") or "")
        ally_lane_partner = str(lane_read.get("ally_lane_partner", "") or "")
        is_bot_duo = bool(lane_read.get("is_bot_duo", role in {"BOTTOM", "UTILITY"}))
        predicted_opps: list[dict[str, Any]] = list(lane_read.get("predicted_lane_opponents") or [])

        direct_enemy_low = (
            direct_enemy_opp.lower()
            if direct_enemy_status in {"revealed_assigned", "revealed_inferred"} and direct_enemy_opp
            else ""
        )
        enemy_partner_low = enemy_lane_partner.lower() if (is_bot_duo and enemy_lane_partner) else ""
        ally_partner_low = ally_lane_partner.lower() if (is_bot_duo and ally_lane_partner) else ""
        pick_pos_mode = str(lane_read.get("pick_position_mode") or context.get("pick_position_mode") or "").lower()
        enemies_remaining = int(context.get("enemies_remaining_to_pick", 0) or 0)
        if not pick_pos_mode:
            if direct_enemy_low:
                pick_pos_mode = "counter_pick"
            elif enemies_remaining >= 3 or (len(enemy_champs) <= 1 and not direct_enemy_low):
                pick_pos_mode = "blind_pick"
        is_blind_pick = bool(not direct_enemy_low and pick_pos_mode == "blind_pick")
        is_counter_pick = bool(direct_enemy_low and pick_pos_mode in {"counter_pick", "last_pick"})

        predicted_weights: dict[str, float] = {}
        for idx_p, pred in enumerate(predicted_opps[:3]):
            pname = str(pred.get("champion", "") or "").lower()
            if pname:
                predicted_weights[pname] = 0.8 if idx_p == 0 else (0.5 if idx_p == 1 else 0.35)

        needed_dmg = comp_needs.get("needed_damage_type", "")
        skew_severity = str(comp_needs.get("damage_skew_severity", "") or "")
        needs_engage = bool(comp_needs.get("needs_engage", False))
        allies_picked = int(comp_needs.get("picked_count", len(ally_champs)))
        allies_ad = int(comp_needs.get("ad_count", 0))
        allies_pure_ad = int(comp_needs.get("pure_ad_count", allies_ad))
        allies_ap = int(comp_needs.get("ap_count", 0))
        allies_pure_ap = int(comp_needs.get("pure_ap_count", allies_ap))
        ap_carry_w = float(comp_needs.get("ap_carry_weight", allies_pure_ap))
        ad_carry_w = float(comp_needs.get("ad_carry_weight", allies_pure_ad))
        has_explicit_skew = "damage_skew_severity" in comp_needs
        allies_tanks = int(comp_needs.get("tank_count", 0))
        allies_peel = int(comp_needs.get("peel_count", 0))
        allies_waveclear = int(comp_needs.get("waveclear_count", 0))
        allies_enchanters = int(comp_needs.get("enchanter_count", 0))
        allies_hypercarries = int(comp_needs.get("hypercarry_count", 0))
        needs_cc = (
            bool(comp_needs["needs_cc"])
            if "needs_cc" in comp_needs
            else (allies_picked >= 2 and int(comp_needs.get("hard_cc_count", 1)) == 0)
        )
        early_c = int(comp_needs.get("early_count", 0) or 0)
        scaling_c = int(comp_needs.get("scaling_count", 0) or 0)

        # Infer critical/moderate damage skew ONLY when caller passed a partial comp_needs dict
        if not needed_dmg and not has_explicit_skew:
            if ap_carry_w >= 2.5 or (allies_pure_ap >= 2 and allies_ad == 0):
                needed_dmg = "AD"
            elif ad_carry_w >= 2.5 or (allies_ad >= 2 and allies_pure_ap == 0):
                needed_dmg = "AP"
        if not skew_severity and needed_dmg:
            if (
                needed_dmg == "AD"
                and (ap_carry_w >= 2.5 or (allies_pure_ap >= 2 and allies_picked >= 3 and allies_ad == 0))
            ) or (
                needed_dmg == "AP"
                and (ad_carry_w >= 2.5 or (allies_ad >= 2 and allies_picked >= 3 and allies_pure_ap == 0))
            ):
                skew_severity = "critical"
            else:
                skew_severity = "moderate"

        enemy_champs_low: frozenset[str] = frozenset(str(e).lower() for e in enemy_champs)
        ally_by_low: dict[str, str] = {str(a).lower(): str(a) for a in ally_champs}
        needs_frontline = allies_picked >= 2 and allies_tanks == 0
        needs_waveclear = allies_picked >= 3 and allies_waveclear == 0
        ally_names_low = set(ally_by_low.keys())
        has_ally_yasuo = "yasuo" in ally_names_low
        has_ally_orianna = "orianna" in ally_names_low
        has_ally_sejuani = "sejuani" in ally_names_low
        has_enemy_sylas = "sylas" in enemy_champs_low
        has_dive_or_assassin = bool(
            enemy_threats.intersection({"Heavy Dive/Mobility", "Assassin Threat", "Double Assassin"})
        )
        enemy_tanks = int(enemy_comp.get("tank_count", 0))
        has_multi_tank = "Multi-Tank" in enemy_threats or enemy_tanks >= 2

        champ_traits: dict[str, dict[str, Any]] = context.get("champion_traits", {})
        traits_by_low: dict[str, frozenset[str]] = {
            k: frozenset(v.get("traits", ())) for k, v in champ_traits.items()
        }
        dmg_by_low: dict[str, str] = {
            k: str(v.get("damage_type", "") or "") for k, v in champ_traits.items()
        }
        roles_len_by_low: dict[str, int] = {
            k: len(v.get("roles", ())) for k, v in champ_traits.items()
        }
        ally_roles = {str(k).upper(): str(v) for k, v in (context.get("ally_roles") or {}).items() if v}
        ally_jgl_name = ally_roles.get("JUNGLE", "")
        ally_jgl_low = ally_jgl_name.lower()
        ally_mid_name = ally_roles.get("MIDDLE", "")
        ally_mid_low = ally_mid_name.lower()
        ally_top_low = ally_roles.get("TOP", "").lower()
        ally_top_dmg = dmg_by_low.get(ally_top_low, "") if ally_top_low else ""
        has_real_riot_profile = bool(context.get("has_real_riot_profile", False))
        has_real_masteries: bool | None = (
            bool(context["has_real_masteries"])
            if "has_real_masteries" in context and context["has_real_masteries"] is not None
            else None
        )

        raw_allies_rem = context.get("allies_remaining_to_pick")
        allies_remaining = -1 if raw_allies_rem is None else int(raw_allies_rem)
        last_pick_mult = 1.28 if allies_remaining == 0 else 1.0
        ally_arch = str(context.get("ally_comp_archetype") or comp_needs.get("comp_archetype") or "")
        enemy_arch = str(context.get("enemy_comp_archetype") or enemy_comp.get("comp_archetype") or "")
        enemy_melee = int(enemy_comp.get("melee_count", 0) or 0)
        enemy_ranged = int(enemy_comp.get("range_count", 0) or 0)
        channel_threat_names = [str(e) for e in enemy_champs if e.lower() in _CHANNEL_RESET_THREATS]
        channel_reset_cnt = len(channel_threat_names)
        high_dash_cnt = sum(1 for e in enemy_champs_low if e in _HIGH_MOBILITY_DASH_THREATS)
        projectile_cnt = sum(1 for e in enemy_champs_low if e in _KEY_PROJECTILE_THREATS)
        stealth_cnt = sum(1 for e in enemy_champs_low if e in _STEALTH_AMBUSH_THREATS)
        enemy_gankers = [str(e) for e in enemy_champs if e.lower() in _HIGH_PRESSURE_GANK_JUNGLERS]
        ally_gank_setup_cnt = sum(
            1
            for a_low in ally_names_low
            if a_low in _GANK_SETUP_LANERS or "hard_cc" in traits_by_low.get(a_low, ())
        )
        has_enemy_splitpusher = any(
            "splitpush" in traits_by_low.get(e_low, ()) or e_low in _SIDELANE_SPLIT_MATCHERS
            for e_low in enemy_champs_low
        )

        has_enemy_anti_ad = any("anti_ad" in traits_by_low.get(e_low, ()) for e_low in enemy_champs_low)
        ally_partner_traits = traits_by_low.get(ally_partner_low, frozenset()) if ally_partner_low else frozenset()
        ranking_priority: str = context.get("opgg_ranking_priority", "win_rate")
        raw_mpr = context.get("opgg_min_pick_rate")
        min_pick_rate: float = 1.0 if raw_mpr is None else float(raw_mpr)

        def _enemy_weight(enemy_low: str) -> tuple[float, str, int]:
            if direct_enemy_low and enemy_low == direct_enemy_low:
                return (1.55, f"lane {role}", 3)
            if enemy_partner_low and enemy_low == enemy_partner_low:
                return (1.25, "enemy bot-lane", 2)
            return (1.0, "", 1)

        # Pre-index board matchup & synergy tables by candidate lowercase name (preserving first-match semantics)
        enemy_weak_by_cand: dict[str, list[tuple[str, str, dict[str, Any]]]] = {}
        for enemy_name, weaknesses in enemy_weaknesses.items():
            e_low = enemy_name.lower()
            seen_cands: set[str] = set()
            for w in weaknesses:
                opp_low = str(w.get("opponent", "")).lower()
                if opp_low and opp_low not in seen_cands:
                    seen_cands.add(opp_low)
                    enemy_weak_by_cand.setdefault(opp_low, []).append((enemy_name, e_low, w))

        enemy_strong_by_cand: dict[str, list[tuple[str, str, dict[str, Any]]]] = {}
        for enemy_name, strengths in enemy_strengths.items():
            e_low = enemy_name.lower()
            seen_cands = set()
            for s_edge in strengths:
                opp_low = str(s_edge.get("opponent", "")).lower()
                if opp_low and opp_low not in seen_cands:
                    seen_cands.add(opp_low)
                    enemy_strong_by_cand.setdefault(opp_low, []).append((enemy_name, e_low, s_edge))

        pred_weak_by_cand: dict[str, list[tuple[str, str, dict[str, Any]]]] = {}
        pred_strong_by_cand: dict[str, list[tuple[str, str, dict[str, Any]]]] = {}
        if not direct_enemy_low and predicted_weights:
            for pname, weaknesses in predicted_weaknesses.items():
                p_low = pname.lower()
                if p_low not in predicted_weights:
                    continue
                seen_cands = set()
                for w in weaknesses:
                    opp_low = str(w.get("opponent", "")).lower()
                    if opp_low and opp_low not in seen_cands:
                        seen_cands.add(opp_low)
                        pred_weak_by_cand.setdefault(opp_low, []).append((pname, p_low, w))
            for pname, strengths in predicted_strengths.items():
                p_low = pname.lower()
                if p_low not in predicted_weights:
                    continue
                seen_cands = set()
                for s_edge in strengths:
                    opp_low = str(s_edge.get("opponent", "")).lower()
                    if opp_low and opp_low not in seen_cands:
                        seen_cands.add(opp_low)
                        pred_strong_by_cand.setdefault(opp_low, []).append((pname, p_low, s_edge))

        ally_syn_by_cand: dict[str, list[tuple[str, str, dict[str, Any]]]] = {}
        for ally_name, ally_syns in ally_synergies_board.items():
            a_low = ally_name.lower()
            seen_cands = set()
            for s in ally_syns:
                cand_low = str(s.get("ally", "")).lower()
                if cand_low and cand_low not in seen_cands:
                    seen_cands.add(cand_low)
                    ally_syn_by_cand.setdefault(cand_low, []).append((ally_name, a_low, s))

        now_ms = int(time.time() * 1000)
        player_playstyle = context.get("player_playstyle")
        style_fit_fn = None
        if player_playstyle:
            from draftsage.services.playstyle import (
                resolve_role_playstyle_axes,
                score_champion_playstyle_fit,
            )

            _, ps_conf = resolve_role_playstyle_axes(player_playstyle, role)
            if ps_conf >= 0.35:
                style_fit_fn = score_champion_playstyle_fit
        scored: list[dict[str, Any]] = []
        for stat in meta_stats:
            name = stat["champion_name"]
            low = name.lower()
            if low in unavailable:
                continue

            meta_wr = float(stat.get("win_rate", 50.0))
            meta_pr = float(stat.get("pick_rate", 5.0))
            wr_rank = int(stat.get("win_rate_rank", 0) or 0)
            raw_tier = stat.get("tier")
            tier = 3 if raw_tier is None else int(raw_tier)
            rec = recent_map.get(low)
            mast = mastery_map.get(low)

            personal_wr = float(rec["win_rate"]) if rec else None
            personal_games = int(rec["games"]) if rec else 0
            personal_kda = float(rec.get("kda", 0.0) or 0.0) if rec else 0.0
            personal_role = str(rec.get("primary_role", "") or "").upper() if rec else ""
            recent_streak = str(rec.get("recent_streak", "") or "") if rec else ""
            trend_delta = float(rec.get("trend_delta", 0.0) or 0.0) if rec else 0.0
            recent_games_cnt = int(rec.get("recent_games", 0) or 0) if rec else 0
            mastery_pts = int(mast["mastery_points"]) if mast else 0
            mastery_level = int(mast.get("mastery_level", 0) or 0) if mast else 0
            last_play_time = int(mast.get("last_play_time", 0) or 0) if mast else 0

            has_proven_recent = (
                personal_games >= 3
                and personal_wr is not None
                and personal_wr >= 48.0
                and (not personal_role or personal_role == role)
            )
            days_since_mast = (
                max(0.0, (now_ms - last_play_time) / 86_400_000.0)
                if last_play_time > 0
                else None
            )
            is_active_high_mastery = (
                mastery_pts >= 60_000
                and (personal_games >= 1 or days_since_mast is None or days_since_mast <= 180.0)
                and (personal_wr is None or personal_wr >= 48.0)
            )
            is_low_sample = meta_pr < min_pick_rate and not has_proven_recent
            counter_conf_mult = 0.45 if is_low_sample else 1.0

            # 1. Counter score against ALL revealed & predicted enemies
            # Evaluate LIVE enemy OP.GG matchup tables FIRST so fresh 35-60+ matchup data beats stale snapshots!
            counter_delta = 0.0
            weighted_counter_pts = 0.0
            matched_enemy_weight = 0.0
            counter_notes: list[str] = []
            vs_pos_entries: list[tuple[int, float, str]] = []
            vs_neg_entries: list[tuple[int, float, str]] = []
            seen_enemy_edges: set[str] = set()
            seen_pred_edges: set[str] = set()

            for enemy_name, e_low, w in enemy_weak_by_cand.get(low, ()):
                if e_low in seen_enemy_edges:
                    continue
                raw_d = float(w.get("delta", -2.2))
                enemy_wr = float(w.get("win_rate", 47.5))
                cand_wr = round(100.0 - enemy_wr, 1)
                if cand_wr <= 50.0 or raw_d >= 0.0:
                    continue
                d = abs(raw_d) if raw_d != 0.0 else max(0.5, cand_wr - 50.0)
                w_mult, w_label, prio = _enemy_weight(e_low)
                counter_delta += d
                weighted_counter_pts += d * w_mult
                matched_enemy_weight += 1.0
                seen_enemy_edges.add(e_low)
                lbl = f" ({w_label})" if w_label else ""
                counter_notes.append(
                    f"Counters enemy {enemy_name}{lbl} ({cand_wr:.1f}% WR, +{d:.1f}%)"
                )
                vs_pos_entries.append((prio, d, f"{enemy_name}({cand_wr:.0f}%)"))

            for enemy_name, e_low, s_edge in enemy_strong_by_cand.get(low, ()):
                if e_low in seen_enemy_edges:
                    continue
                raw_d = float(s_edge.get("delta", 2.0))
                enemy_wr = float(s_edge.get("win_rate", 52.0))
                cand_wr = round(100.0 - enemy_wr, 1)
                if cand_wr >= 50.0 or raw_d <= 0.0:
                    continue
                d = -(abs(raw_d) if raw_d != 0.0 else max(0.5, 50.0 - cand_wr))
                w_mult, w_label, prio = _enemy_weight(e_low)
                counter_delta += d
                weighted_counter_pts += d * w_mult
                matched_enemy_weight += 1.0
                seen_enemy_edges.add(e_low)
                lbl = f" ({w_label})" if w_label else ""
                counter_notes.append(
                    f"Countered by {enemy_name}{lbl} ({cand_wr:.1f}% WR, {d:.1f}%)"
                )
                vs_neg_entries.append((prio, abs(d), f"{enemy_name}({cand_wr:.0f}%)"))

            # Fallback to candidate's own strong_against / weak_against snapshot edges for uncovered enemies
            if enemy_champs_low:
                for edge in stat.get("strong_against", ()):
                    opp_low = str(edge.get("opponent", "")).lower()
                    if opp_low in seen_enemy_edges or opp_low not in enemy_champs_low:
                        continue
                    seen_enemy_edges.add(opp_low)
                    cand_wr = float(edge.get("win_rate", 52.0))
                    raw_d = float(edge.get("delta", 0.0))
                    d = abs(raw_d) if raw_d != 0.0 else max(0.5, cand_wr - 50.0)
                    w_mult, w_label, prio = _enemy_weight(opp_low)
                    counter_delta += d
                    weighted_counter_pts += d * w_mult
                    matched_enemy_weight += 1.0
                    lbl = f" ({w_label})" if w_label else ""
                    counter_notes.append(
                        f"Counters {edge['opponent']}{lbl} ({cand_wr:.1f}% WR, +{d:.1f}%)"
                    )
                    vs_pos_entries.append((prio, d, f"{edge['opponent']}({cand_wr:.0f}%)"))

                for edge in stat.get("weak_against", ()):
                    opp_low = str(edge.get("opponent", "")).lower()
                    if opp_low in seen_enemy_edges or opp_low not in enemy_champs_low:
                        continue
                    seen_enemy_edges.add(opp_low)
                    cand_wr = float(edge.get("win_rate", 47.5))
                    raw_d = float(edge.get("delta", 0.0))
                    d = -(abs(raw_d) if raw_d != 0.0 else max(0.5, 50.0 - cand_wr))
                    w_mult, w_label, prio = _enemy_weight(opp_low)
                    counter_delta += d
                    weighted_counter_pts += d * w_mult
                    matched_enemy_weight += 1.0
                    lbl = f" ({w_label})" if w_label else ""
                    counter_notes.append(
                        f"Caution vs {edge['opponent']}{lbl} ({cand_wr:.1f}% WR, {d:.1f}%)"
                    )
                    vs_neg_entries.append((prio, abs(d), f"{edge['opponent']}({cand_wr:.0f}%)"))

            # 1B. Counter evaluation vs PREDICTED (guessed) enemy lane opponent when unrevealed
            if not direct_enemy_low and predicted_weights:
                for pname, p_low, w in pred_weak_by_cand.get(low, ()):
                    if p_low in seen_pred_edges or p_low in seen_enemy_edges:
                        continue
                    raw_d = float(w.get("delta", -2.0))
                    enemy_wr = float(w.get("win_rate", 47.5))
                    cand_wr = round(100.0 - enemy_wr, 1)
                    if cand_wr <= 50.0 or raw_d >= 0.0:
                        continue
                    pw = predicted_weights[p_low]
                    d = abs(raw_d) if raw_d != 0.0 else max(0.5, cand_wr - 50.0)
                    counter_delta += round(d * pw, 2)
                    weighted_counter_pts += d * pw
                    matched_enemy_weight += pw
                    seen_pred_edges.add(p_low)
                    counter_notes.append(
                        f"Counters guessed enemy {role} {pname} ({cand_wr:.1f}% WR, +{d:.1f}%)"
                    )
                    vs_pos_entries.append((2, d * pw, f"~{pname}({cand_wr:.0f}%)"))

                for pname, p_low, s_edge in pred_strong_by_cand.get(low, ()):
                    if p_low in seen_pred_edges or p_low in seen_enemy_edges:
                        continue
                    raw_d = float(s_edge.get("delta", 2.0))
                    enemy_wr = float(s_edge.get("win_rate", 52.0))
                    cand_wr = round(100.0 - enemy_wr, 1)
                    if cand_wr >= 50.0 or raw_d <= 0.0:
                        continue
                    pw = predicted_weights[p_low]
                    d = -(abs(raw_d) if raw_d != 0.0 else max(0.5, 50.0 - cand_wr))
                    counter_delta += round(d * pw, 2)
                    weighted_counter_pts += d * pw
                    matched_enemy_weight += pw
                    seen_pred_edges.add(p_low)
                    counter_notes.append(
                        f"Risk vs guessed enemy {role} {pname} ({cand_wr:.1f}% WR, {d:.1f}%)"
                    )
                    vs_neg_entries.append((2, abs(d * pw), f"~{pname}({cand_wr:.0f}%)"))

                for edge in stat.get("strong_against", ()):
                    opp_low = str(edge.get("opponent", "")).lower()
                    if opp_low in predicted_weights and opp_low not in seen_pred_edges and opp_low not in seen_enemy_edges:
                        seen_pred_edges.add(opp_low)
                        pw = predicted_weights[opp_low]
                        cand_wr = float(edge.get("win_rate", 52.0))
                        raw_d = float(edge.get("delta", 0.0))
                        d = abs(raw_d) if raw_d != 0.0 else max(0.5, cand_wr - 50.0)
                        counter_delta += round(d * pw, 2)
                        weighted_counter_pts += d * pw
                        matched_enemy_weight += pw
                        counter_notes.append(
                            f"Counters guessed enemy {role} {edge['opponent']} ({cand_wr:.1f}% WR, +{d:.1f}%)"
                        )
                        vs_pos_entries.append((2, d * pw, f"~{edge['opponent']}({cand_wr:.0f}%)"))

                for edge in stat.get("weak_against", ()):
                    opp_low = str(edge.get("opponent", "")).lower()
                    if opp_low in predicted_weights and opp_low not in seen_pred_edges and opp_low not in seen_enemy_edges:
                        seen_pred_edges.add(opp_low)
                        pw = predicted_weights[opp_low]
                        cand_wr = float(edge.get("win_rate", 47.5))
                        raw_d = float(edge.get("delta", 0.0))
                        d = -(abs(raw_d) if raw_d != 0.0 else max(0.5, 50.0 - cand_wr))
                        counter_delta += round(d * pw, 2)
                        weighted_counter_pts += d * pw
                        matched_enemy_weight += pw
                        counter_notes.append(
                            f"Risk vs guessed enemy {role} {edge['opponent']} ({cand_wr:.1f}% WR, {d:.1f}%)"
                        )
                        vs_neg_entries.append((2, abs(d * pw), f"~{edge['opponent']}({cand_wr:.0f}%)"))

            matchup_delta_mean = (
                round(counter_delta / matched_enemy_weight, 1)
                if matched_enemy_weight > 0.0
                else 0.0
            )
            matched_enemy_count = len(seen_enemy_edges) + len(seen_pred_edges)
            # Shrink tiny-pickrate off-meta cheese counters (e.g., 0.2% PR Vel'Koz Bot)
            weighted_counter_pts *= counter_conf_mult

            # 2. Bidirectional Synergy & Anti-Synergy with ALL Allies (Bot <-> Support Duo heavily weighted!)
            synergy_delta = 0.0
            weighted_synergy_pts = 0.0
            synergy_notes: list[str] = []
            syn_pos_entries: list[tuple[int, float, str]] = []
            syn_neg_entries: list[tuple[int, float, str]] = []
            seen_ally_edges: set[str] = set()
            duo_live_sd: float | None = None
            fit_tags: list[str] = []

            def _add_fit_tag(tag_name: str) -> None:
                if tag_name not in fit_tags:
                    fit_tags.append(tag_name)

            def _record_ally_syn(ally_display: str, a_low: str, sd: float, duo_wr: float) -> None:
                nonlocal synergy_delta, weighted_synergy_pts, duo_live_sd
                is_duo = bool(ally_partner_low and a_low == ally_partner_low)
                if is_duo:
                    duo_live_sd = sd
                s_mult = 1.8 if is_duo else (1.15 if role in {"MIDDLE", "TOP", "JUNGLE"} else 1.0)
                prio = 3 if is_duo else 1
                synergy_delta += sd
                weighted_synergy_pts += sd * s_mult
                if sd >= 0.3:
                    prefix = "Bot+Sup Duo" if is_duo else "Synergizes with"
                    note = f"{prefix} {ally_display} ({duo_wr:.1f}% duo WR, +{sd:.1f}%)"
                    if is_duo:
                        synergy_notes.insert(0, note)
                    else:
                        synergy_notes.append(note)
                    syn_pos_entries.append((prio, sd, f"{ally_display}({duo_wr:.0f}%)"))
                    if is_duo and sd >= 1.0:
                        _add_fit_tag("BOT_DUO")
                elif sd <= -1.2:
                    # Negative duo pairing (e.g., Lulu+Ezreal 46.2%) -> warn in counter_notes, NEVER praise!
                    prefix = "Weak Bot+Sup duo" if is_duo else "Anti-synergy"
                    counter_notes.append(f"{prefix} with {ally_display} ({duo_wr:.1f}% duo WR, {sd:.1f}%)")
                    syn_neg_entries.append((prio, abs(sd), f"{ally_display}({duo_wr:.0f}%)"))
                    if is_duo:
                        _add_fit_tag("WEAK_DUO")

            # Check LIVE ally_board_synergies FIRST so fresh OP.GG Bot+Sup duo stats win over stale snapshots!
            for ally_name, a_low, s in ally_syn_by_cand.get(low, ()):
                if a_low in seen_ally_edges:
                    continue
                duo_wr = float(s.get("win_rate", 50.0))
                raw_sd = s.get("synergy_delta")
                sd = float(raw_sd) if raw_sd is not None and float(raw_sd) != 0.0 else round(duo_wr - 50.0, 2)
                seen_ally_edges.add(a_low)
                _record_ally_syn(ally_name, a_low, sd, duo_wr)

            # Fallback to candidate's own snapshot synergies for allies not covered by live lookup
            if ally_by_low:
                for syn in stat.get("synergies", ()):
                    a_low = str(syn.get("ally", "")).lower()
                    if a_low in seen_ally_edges:
                        continue
                    matched_ally = ally_by_low.get(a_low, "")
                    if matched_ally:
                        duo_wr = float(syn.get("win_rate", 50.0))
                        raw_sd = syn.get("synergy_delta")
                        sd = float(raw_sd) if raw_sd is not None and float(raw_sd) != 0.0 else round(duo_wr - 50.0, 2)
                        seen_ally_edges.add(a_low)
                        _record_ally_syn(matched_ally, a_low, sd, duo_wr)

            # 2B. Curated Iconic Bot+Sup Duo & Bidirectional Archetype Synergy
            dmg = dmg_by_low.get(low, "")
            traits = traits_by_low.get(low, frozenset())

            if is_bot_duo and ally_partner_low and (duo_live_sd is None or duo_live_sd > -0.8):
                pair_key = frozenset({low, ally_partner_low})
                if pair_key in _ICONIC_BOT_DUOS:
                    iconic_delta, iconic_desc = _ICONIC_BOT_DUOS[pair_key]
                    if ally_partner_low not in seen_ally_edges:
                        synergy_delta += round(iconic_delta, 1)
                        weighted_synergy_pts += iconic_delta * 1.4
                        synergy_notes.insert(
                            0, f"Iconic Bot+Sup Duo with {ally_lane_partner} — {iconic_desc}"
                        )
                        syn_pos_entries.append((3, iconic_delta, f"{ally_lane_partner}(duo+)"))
                        _add_fit_tag("BOT_DUO")
                    elif duo_live_sd is not None and duo_live_sd >= 0.0:
                        weighted_synergy_pts += 0.7
                        _add_fit_tag("BOT_DUO")
                elif ally_partner_low not in seen_ally_edges:
                    if role == "BOTTOM":
                        if (ally_partner_low in _HOOK_ENGAGE_SUPPORTS or "engage" in ally_partner_traits) and "enchanter" not in ally_partner_traits:
                            if low in _ALLIN_BOT_ADCS or traits.intersection({"diver", "early", "lane_bully", "reset", "mobility"}):
                                synergy_delta += 1.2
                                weighted_synergy_pts += 1.8
                                synergy_notes.append(f"All-in follow-up synergy with {ally_lane_partner} engage")
                                syn_pos_entries.append((3, 1.4, f"{ally_lane_partner}(engage+)"))
                                _add_fit_tag("BOT_DUO")
                        elif ally_partner_low in _ENCHANTER_SUSTAIN_SUPPORTS or "enchanter" in ally_partner_traits:
                            if "hypercarry" in traits or low in {"jinx", "kog'maw", "vayne", "twitch", "zeri", "aphelios", "yunara", "varus", "sivir"}:
                                synergy_delta += 1.2
                                weighted_synergy_pts += 1.8
                                synergy_notes.append(f"Hypercarry amplification with {ally_lane_partner} peel/buffs")
                                syn_pos_entries.append((3, 1.4, f"{ally_lane_partner}(peel+)"))
                                _add_fit_tag("BOT_DUO")
                        elif ally_partner_low in _POKE_ARTILLERY_SUPPORTS or "poke" in ally_partner_traits:
                            if low in _SIEGE_POKE_ADCS:
                                synergy_delta += 1.1
                                weighted_synergy_pts += 1.6
                                synergy_notes.append(f"Double-range lane pressure with {ally_lane_partner} poke")
                                syn_pos_entries.append((3, 1.2, f"{ally_lane_partner}(poke+)"))
                                _add_fit_tag("BOT_DUO")
                    elif role == "UTILITY":
                        if ally_partner_low in _ALLIN_BOT_ADCS:
                            if low in _HOOK_ENGAGE_SUPPORTS or "engage" in traits:
                                synergy_delta += 1.5
                                weighted_synergy_pts += 2.2
                                synergy_notes.append(f"Primary engage enables {ally_lane_partner} all-in & resets")
                                syn_pos_entries.append((3, 1.6, f"{ally_lane_partner}(allin+)"))
                                _add_fit_tag("BOT_DUO")
                        elif "hypercarry" in ally_partner_traits or ally_partner_low in _IMMOBILE_HYPERCARRY_ADCS:
                            if low in _ENCHANTER_SUSTAIN_SUPPORTS or traits.intersection({"enchanter", "peel"}):
                                synergy_delta += 1.3
                                weighted_synergy_pts += 2.0
                                synergy_notes.append(f"Peels & empowers {ally_lane_partner} late-game carry")
                                syn_pos_entries.append((3, 1.5, f"{ally_lane_partner}(peel+)"))
                                _add_fit_tag("BOT_DUO")
                        elif ally_partner_low in _SIEGE_POKE_ADCS:
                            if low in _POKE_ARTILLERY_SUPPORTS or "poke" in traits:
                                synergy_delta += 1.1
                                weighted_synergy_pts += 1.6
                                synergy_notes.append(f"Strong siege/pick lane synergy with {ally_lane_partner}")
                                syn_pos_entries.append((3, 1.2, f"{ally_lane_partner}(poke+)"))
                                _add_fit_tag("BOT_DUO")

            # 3. Full 10-Champion Team Comp Intelligence & 2v2 Bot-Lane Tactical Counters
            comp_bonus = 0.0
            bot_2v2_bonus = 0.0
            comp_reasons: list[str] = []
            comp_penalty_warn = ""
            anti_dive_bucket = 0.0
            anti_ad_bucket = 0.0
            wombo_bucket = 0.0

            def _take_anti_ad(pts: float) -> float:
                nonlocal anti_ad_bucket
                delta = min(15.0 - anti_ad_bucket, pts)
                if delta > 0.0:
                    anti_ad_bucket += delta
                    return delta
                return 0.0

            def _take_anti_dive(pts: float) -> float:
                nonlocal anti_dive_bucket
                delta = min(12.0 - anti_dive_bucket, pts)
                if delta > 0.0:
                    anti_dive_bucket += delta
                    return delta
                return 0.0

            def _take_wombo(pts: float) -> float:
                nonlocal wombo_bucket
                delta = min(12.0 - wombo_bucket, pts)
                if delta > 0.0:
                    wombo_bucket += delta
                    return delta
                return 0.0

            # 3A. Damage Profile Balance (HARD draft lever — never stack 4+ AP or 4+ AD!)
            if needed_dmg == "AD":
                is_crit = skew_severity == "critical" or (not has_explicit_skew and allies_pure_ap >= 3)
                if role == "UTILITY":
                    # Supports are low-economy utility/peel/engage roles; apply a gentle damage nudge rather than a carry-sized swing
                    if dmg in {"AD", "MIXED"}:
                        comp_bonus += 8.0 if allies_ad == 0 else 4.0
                        _add_fit_tag("FIX_AD")
                    elif dmg == "AP" and is_crit and allies_ad == 0:
                        comp_bonus -= 8.0
                elif dmg == "AD":
                    pts = (28.0 if role == "BOTTOM" else 23.0) if is_crit else (18.0 if role == "BOTTOM" else 14.0)
                    comp_bonus += pts
                    _add_fit_tag("FIX_AD")
                    msg = (
                        f"Crucial AD DPS — prevents enemy MR stacking against {max(allies_pure_ap, 2)}+ AP allies"
                        if is_crit
                        else "Balances AP-heavy squad with essential AD physical damage"
                    )
                    synergy_notes.insert(0, msg)
                    comp_reasons.append(msg)
                elif dmg == "MIXED":
                    pts = (15.0 if role == "BOTTOM" else 12.0) if is_crit else 8.0
                    comp_bonus += pts
                    _add_fit_tag("FIX_AD")
                    msg = "Adds vital physical/mixed DPS alongside AP-heavy allies"
                    synergy_notes.insert(0, msg)
                    comp_reasons.append(msg)
                elif dmg == "AP":
                    if is_crit:
                        pen = -42.0 if role == "BOTTOM" else -34.0
                    elif role == "BOTTOM":
                        pen = -20.0
                    elif allies_remaining >= 2 and "BOTTOM" not in ally_roles:
                        pen = -9.0
                    else:
                        pen = -14.0
                    comp_bonus += pen
                    _add_fit_tag("WARN_4AP")
                    comp_penalty_warn = (
                        f"Stacks {allies_pure_ap + 1} AP — enemy Mercs/MR items heavily punish full-AP comps"
                    )
                    counter_notes.append(f"Comp risk: {comp_penalty_warn}")
            elif needed_dmg == "AP":
                is_crit = skew_severity == "critical" or (not has_explicit_skew and allies_pure_ad >= 3)
                if role == "UTILITY":
                    if dmg in {"AP", "MIXED"}:
                        pts = 8.0 if allies_pure_ap == 0 else 3.5
                        comp_bonus += pts
                        if allies_pure_ap == 0:
                            _add_fit_tag("FIX_AP")
                            synergy_notes.append("Adds helpful magic damage for an all-AD squad")
                    elif dmg == "AD" and is_crit and allies_pure_ap == 0:
                        comp_bonus -= 8.0
                elif dmg == "AP":
                    pts = 24.0 if is_crit else 14.0
                    comp_bonus += pts
                    _add_fit_tag("FIX_AP")
                    msg = (
                        f"Crucial AP magic damage — stops enemy armor stacking against {max(allies_pure_ad, 2)}+ AD allies"
                        if is_crit
                        else "Balances AD-heavy draft with essential AP magic damage"
                    )
                    synergy_notes.insert(0, msg)
                    comp_reasons.append(msg)
                elif dmg == "MIXED":
                    pts = (18.0 if role == "BOTTOM" else 13.0) if is_crit else 9.0
                    comp_bonus += pts
                    _add_fit_tag("FIX_AP")
                    msg = "Mixed magic/physical damage punishes enemy armor stackers"
                    synergy_notes.insert(0, msg)
                    comp_reasons.append(msg)
                elif dmg == "AD":
                    # True-damage anti-tank ADCs (e.g., Vayne) still pierce armor stackers in Bot lane
                    if role == "BOTTOM" and "anti_tank" in traits:
                        pen = -6.0 if is_crit else -2.0
                    else:
                        bot_crit_pen = -26.0 if (has_enemy_anti_ad or has_multi_tank) else -18.0
                        pen = (bot_crit_pen if role == "BOTTOM" else -34.0) if is_crit else (-6.0 if role == "BOTTOM" else -12.0)
                    comp_bonus += pen
                    if pen <= -12.0:
                        _add_fit_tag("WARN_4AD")
                    comp_penalty_warn = (
                        f"Stacks {allies_pure_ad + 1} AD — enemy armor items/tanks gain high value"
                    )
                    counter_notes.append(f"Comp risk: {comp_penalty_warn}")

            # 3B. Frontline & Engage Balance (Role-Aware, amplified on final R5/B5 pick)
            if needs_engage and "engage" in traits:
                eng_pts = (12.0 if allies_picked >= 3 else 9.0) * last_pick_mult
                comp_bonus += eng_pts
                _add_fit_tag("ENGAGE")
                msg = "Provides primary engage your comp lacks"
                synergy_notes.append(msg)
                comp_reasons.append(msg)
            elif (
                needs_engage
                and allies_remaining == 0
                and role in {"TOP", "JUNGLE", "UTILITY"}
                and "engage" not in traits
            ):
                comp_bonus -= 3.5
                counter_notes.append("Comp risk: final pick leaves team with 0 primary engage")
            if needs_frontline:
                if role in {"TOP", "JUNGLE", "UTILITY"}:
                    if traits.intersection({"tank", "frontline"}):
                        fl_pts = (15.0 if allies_picked >= 3 else 11.0) * last_pick_mult
                        comp_bonus += fl_pts
                        _add_fit_tag("FRONTLINE")
                        msg = "Anchors frontline for your squishy team"
                        synergy_notes.append(msg)
                        comp_reasons.append(msg)
                    elif "bruiser" in traits:
                        comp_bonus += 7.0 * last_pick_mult
                        _add_fit_tag("FRONTLINE")
                        synergy_notes.append("Adds durable bruiser frontline presence")
                    elif (
                        allies_picked >= 3
                        and role in {"TOP", "JUNGLE"}
                        and not traits.intersection({"tank", "frontline", "bruiser", "peel"})
                    ):
                        comp_bonus -= 9.5
                        counter_notes.append("Comp risk: leaves team with 0 frontline tanks/bruisers")
                elif traits.intersection({"tank", "frontline"}):
                    comp_bonus += 6.0 * last_pick_mult
                    _add_fit_tag("FRONTLINE")
                    synergy_notes.append("Adds much-needed frontline durability")

            # 3C. Enemy Comp Threat Counters (Full Enemy 5-Man Read)
            if "Heavy AD" in enemy_threats:
                if "anti_ad" in traits:
                    comp_bonus += _take_anti_ad(13.0)
                    _add_fit_tag("ANTI_AD")
                    counter_notes.append("Hard-counters enemy Heavy AD comp with armor scaling")
                    comp_reasons.append("hard-counters enemy Heavy AD")
                elif "tank" in traits and role in {"TOP", "JUNGLE", "UTILITY"}:
                    comp_bonus += _take_anti_ad(9.0)
                    _add_fit_tag("ANTI_AD")
                    counter_notes.append("Punishes enemy Heavy AD comp with armor itemization")
            if "Heavy AP" in enemy_threats and "anti_ap" in traits:
                comp_bonus += 13.0
                _add_fit_tag("ANTI_AP")
                counter_notes.append("Hard-neutralizes enemy Heavy AP magic damage")
                comp_reasons.append("neutralizes enemy Heavy AP")
            if has_multi_tank:
                if "anti_tank" in traits:
                    comp_bonus += 12.5
                    _add_fit_tag("ANTI_TANK")
                    counter_notes.append("Shreds enemy Multi-Tank frontline in teamfights")
                    comp_reasons.append("shreds enemy multi-tank frontline")
                elif (
                    traits.intersection({"hypercarry", "scaling"})
                    and dmg in {"AD", "MIXED"}
                    and not (dmg == "AD" and needed_dmg == "AP" and (skew_severity == "critical" or allies_pure_ad >= 3))
                ):
                    comp_bonus += 7.5
                    _add_fit_tag("ANTI_TANK")
                    counter_notes.append("Sustained scaling DPS melts enemy Multi-Tank comp")
                elif "assassin" in traits:
                    comp_bonus -= 11.0
                    counter_notes.append("Caution: flat burst assassin struggles into enemy Multi-Tank comp")
                elif low == "jhin":
                    comp_bonus -= 8.0
                    counter_notes.append("Caution: reload-gated DPS struggles to shred Multi-Tank frontline")
            if has_dive_or_assassin:
                if traits.intersection({"anti_dash", "anti_dive", "anti_assassin", "peel"}):
                    comp_bonus += _take_anti_dive(10.5)
                    _add_fit_tag("ANTI_DIVE")
                    counter_notes.append("Shuts down enemy dive/assassin threats across all lanes")
                    comp_reasons.append("shuts down enemy dive/assassins")
                if role == "BOTTOM":
                    if allies_peel == 0 and allies_tanks == 0:
                        if "immobile" in traits and not traits.intersection({"anti_dive", "mobility"}):
                            comp_bonus -= 13.0
                            _add_fit_tag("NO_PEEL_DIVE")
                            counter_notes.append(
                                "Comp risk: immobile carry with 0 allied peel/frontline into enemy dive"
                            )
                        elif traits.intersection({"anti_dive", "mobility"}):
                            comp_bonus += _take_anti_dive(9.0)
                            _add_fit_tag("ANTI_DIVE")
                            synergy_notes.append("Self-peel/mobility survives enemy dive without heavy peel")
                        elif "marksman" in traits:
                            comp_bonus -= 8.0
                            _add_fit_tag("NO_PEEL_DIVE")
                            counter_notes.append(
                                "Comp risk: low-escape marksman with 0 allied peel/frontline into enemy dive"
                            )
                    elif "immobile" in traits and allies_peel == 0:
                        comp_bonus -= 5.5
            if "Poke/Siege" in enemy_threats:
                if "engage" in traits:
                    comp_bonus += 8.0
                    _add_fit_tag("ENGAGE")
                    counter_notes.append("Punishes enemy Poke/Siege comp with hard engage")
                elif "sustain" in traits:
                    comp_bonus += 6.5
                    synergy_notes.append("Neutralizes enemy Poke/Siege chip damage with sustain")
            if "Heavy Sustain/Healing" in enemy_threats:
                if "anti_heal" in traits or low in _ANTI_HEAL_DPS_CHAMPS:
                    comp_bonus += 7.5
                    _add_fit_tag("ANTI_HEAL")
                    counter_notes.append("Counters enemy Heavy Sustain/Healing with Grievous Wounds/anti-heal pressure")
                    comp_reasons.append("checks enemy healing sustain")
            if "Heavy Shields" in enemy_threats:
                if "anti_shield" in traits or (dmg == "AD" and "assassin" in traits):
                    comp_bonus += 7.0
                    _add_fit_tag("ANTI_SHIELD")
                    counter_notes.append("Breaks/bypasses enemy Heavy Shields (anti-shield or Serpent's Fang)")
                    comp_reasons.append("breaks enemy shields")
            if "Heavy CC/Pick" in enemy_threats:
                if "anti_cc" in traits:
                    comp_bonus += 7.5
                    _add_fit_tag("ANTI_CC")
                    counter_notes.append("Spellshield/cleanse/unstoppable neutralizes enemy Heavy CC/Pick")
                    comp_reasons.append("neutralizes enemy heavy CC")
                elif role == "BOTTOM" and "immobile" in traits and not traits.intersection({"anti_cc", "mobility"}) and not ally_partner_traits.intersection({"anti_cc", "peel"}):
                    comp_bonus -= 3.5
            if "Heavy AA" in enemy_threats and (low in _ANTI_AA_CHAMPS or "anti_ad" in traits):
                comp_bonus += _take_anti_ad(6.5)
                _add_fit_tag("ANTI_AD")
                counter_notes.append("Disrupts enemy auto-attackers with attack-speed slow / dodge / armor")
            if has_enemy_sylas and low in _SYLAS_PRIME_ULTS:
                comp_bonus -= 4.5
                counter_notes.append("Caution: enemy Sylas gains major teamfight value stealing your ultimate")

            # 3D. 2v2 Bot-Lane Tactical Counter Read (Enemy Support <-> Bot interaction!)
            # Avoid double-counting when live/snapshot edges already quantified that exact enemy partner.
            if role == "BOTTOM" and enemy_partner_low:
                partner_already_edged = enemy_partner_low in seen_enemy_edges
                if enemy_partner_low in _HOOK_ENGAGE_SUPPORTS:
                    if low in _ANTI_HOOK_ADCS:
                        bot_2v2_bonus += 2.0 if partner_already_edged else 5.5
                        _add_fit_tag("BOT_2V2_CTR")
                        counter_notes.append(f"Outplays enemy {enemy_lane_partner} hook/engage in 2v2 lane")
                    elif "immobile" in traits and not ally_partner_traits.intersection({"peel", "enchanter", "anti_dive"}):
                        bot_2v2_bonus -= 2.0 if partner_already_edged else 4.5
                        counter_notes.append(f"Caution: immobile carry vulnerable to enemy {enemy_lane_partner} hooks")
                elif enemy_partner_low in _POKE_ARTILLERY_SUPPORTS:
                    if low in _ANTI_POKE_ADCS:
                        bot_2v2_bonus += 2.0 if partner_already_edged else 4.5
                        _add_fit_tag("BOT_2V2_CTR")
                        counter_notes.append(f"Handles enemy {enemy_lane_partner} poke with waveclear/reach/all-in")
            elif role == "UTILITY":
                direct_edged = direct_enemy_low in seen_enemy_edges if direct_enemy_low else False
                partner_edged = enemy_partner_low in seen_enemy_edges if enemy_partner_low else False
                if direct_enemy_low in _HOOK_ENGAGE_SUPPORTS and low in _DISENGAGE_WARDEN_SUPPORTS:
                    bot_2v2_bonus += 2.5 if direct_edged else 6.0
                    _add_fit_tag("BOT_2V2_CTR")
                    counter_notes.append(f"Hard-disengages enemy {direct_enemy_opp} engage in 2v2")
                if enemy_partner_low in _IMMOBILE_HYPERCARRY_ADCS and low in _HOOK_ENGAGE_SUPPORTS:
                    bot_2v2_bonus += 2.0 if partner_edged else 5.0
                    _add_fit_tag("BOT_2V2_CTR")
                    counter_notes.append(f"Punishes immobile enemy {enemy_lane_partner} with pick/engage")
                if enemy_partner_low in _ALLIN_SHORT_RANGE_ADCS and low in _DISENGAGE_WARDEN_SUPPORTS:
                    bot_2v2_bonus += 2.0 if partner_edged else 5.5
                    _add_fit_tag("BOT_2V2_CTR")
                    counter_notes.append(f"Shuts down enemy {enemy_lane_partner} short-range all-in")
                if direct_enemy_low in _POKE_ARTILLERY_SUPPORTS and ("engage" in traits or "sustain" in traits):
                    bot_2v2_bonus += 1.5 if direct_edged else 4.0
                    _add_fit_tag("BOT_2V2_CTR")
                    counter_notes.append(f"Punishes/sustains through enemy {direct_enemy_opp} poke")
            comp_bonus += bot_2v2_bonus

            # 3E. Allied Team Archetype, Solo-Lane/Jungle Synergies, CC, Tempo & Pick-Order Context
            if allies_enchanters >= 1 and "hypercarry" in traits:
                comp_bonus += 8.0
                synergy_notes.append("Hypercarry scales massively with allied enchanter peel/buffs")
            if allies_hypercarries >= 1 and role == "UTILITY" and traits.intersection({"enchanter", "peel"}):
                comp_bonus += 8.0
                synergy_notes.append("Peels & amplifies your allied hypercarry in teamfights")
            if has_ally_yasuo and "knockup" in traits:
                comp_bonus += _take_wombo(9.0)
                _add_fit_tag("YASUO_WOMBO")
                synergy_notes.append("Reliable knockup enables allied Yasuo Last Breath wombo")
            if needs_waveclear and "waveclear" in traits:
                comp_bonus += 6.5 * last_pick_mult
                _add_fit_tag("WAVECLEAR")
                synergy_notes.append("Fixes team waveclear gap to defend sieges")

            # Iconic Top+Jgl & Mid+Jgl Solo Queue duos (when not already quantified by live OP.GG edges)
            if role in {"TOP", "JUNGLE", "MIDDLE"}:
                for ally_name in ally_champs:
                    a_low = ally_name.lower()
                    if a_low in seen_ally_edges:
                        continue
                    pair_key = frozenset({low, a_low})
                    if pair_key in _ICONIC_SOLO_JGL_DUOS:
                        ico_delta, ico_desc = _ICONIC_SOLO_JGL_DUOS[pair_key]
                        synergy_delta += round(ico_delta, 1)
                        weighted_synergy_pts += ico_delta * 1.15
                        seen_ally_edges.add(a_low)
                        synergy_notes.insert(0, f"Skirmish/Wombo Duo with {ally_name} — {ico_desc}")
                        syn_pos_entries.append((2, ico_delta, f"{ally_name}(duo+)"))
                        _add_fit_tag("MID_JGL_DUO" if role == "MIDDLE" or a_low == ally_mid_low else "TOP_JGL_DUO")

            # Orianna Ball delivery & Sejuani Permafrost melee synergies
            if has_ally_orianna and (
                low in _ORIANNA_BALL_DELIVERY or (traits.intersection({"diver", "engage"}) and "mobility" in traits)
            ):
                comp_bonus += _take_wombo(6.5)
                _add_fit_tag("WOMBO")
                synergy_notes.append("High-reliability Ball delivery target for allied Orianna Shockwave")
            elif low == "orianna" and any(a in _ORIANNA_BALL_DELIVERY for a in ally_names_low):
                comp_bonus += _take_wombo(6.5)
                _add_fit_tag("WOMBO")
                synergy_notes.append("Allied dive/engage reliably delivers Command: Shockwave")

            if has_ally_sejuani and (
                low in _SEJUANI_MELEE_PARTNERS
                or (
                    not traits.intersection({"marksman", "artillery", "mage", "enchanter"})
                    and traits.intersection({"fighter", "bruiser", "assassin", "skirmisher", "tank"})
                )
            ):
                comp_bonus += 5.5
                _add_fit_tag("TOP_JGL_DUO" if role == "TOP" else "MID_JGL_DUO")
                synergy_notes.append("Melee skirmish quickly stacks allied Sejuani Permafrost stun")
            elif low == "sejuani" and any(
                a in _SEJUANI_MELEE_PARTNERS
                or bool({"bruiser", "diver", "assassin", "skirmisher", "tank"}.intersection(champ_traits.get(a, {}).get("traits", [])))
                for a in ally_names_low
            ):
                comp_bonus += 5.0
                _add_fit_tag("MID_JGL_DUO")
                synergy_notes.append("Allied melee laners rapidly proc Sejuani Permafrost stuns")

            # Mid + Jungle 2v2 damage split (avoid Top+Jgl+Mid triple same-damage vulnerability in skirmishes)
            if role == "MIDDLE" and ally_jgl_low and dmg in {"AD", "AP"}:
                ally_jgl_dmg = champ_traits.get(ally_jgl_low, {}).get("damage_type", "")
                if ally_jgl_dmg in {"AD", "AP"}:
                    if dmg != ally_jgl_dmg:
                        comp_bonus += 3.5
                        synergy_notes.append(f"Splits Mid+Jgl damage alongside {ally_jgl_name} ({dmg}/{ally_jgl_dmg})")
                    elif ally_top_dmg == dmg:
                        comp_bonus -= 3.5
                        counter_notes.append(f"Caution: Top+Jgl+Mid triple {dmg} invites early armor/MR rush")
            elif role == "JUNGLE" and ally_mid_low and dmg in {"AD", "AP"}:
                ally_mid_dmg = champ_traits.get(ally_mid_low, {}).get("damage_type", "")
                if ally_mid_dmg in {"AD", "AP"}:
                    if dmg != ally_mid_dmg:
                        comp_bonus += 3.5
                        synergy_notes.append(f"Splits Mid+Jgl damage alongside {ally_mid_name} ({dmg}/{ally_mid_dmg})")
                    elif ally_top_dmg == dmg:
                        comp_bonus -= 3.5
                        counter_notes.append(f"Caution: Top+Jgl+Mid triple {dmg} invites early armor/MR rush")

            # Hard CC Deficit fix (amplified on final R5/B5 pick when no teammates remain to cover gaps)
            if needs_cc:
                if "hard_cc" in traits:
                    comp_bonus += 8.5 * last_pick_mult
                    _add_fit_tag("HARD_CC")
                    synergy_notes.append("Supplies reliable hard CC missing from your team comp")
                    comp_reasons.append("fixes team hard-CC deficit")
                elif allies_picked >= 3 and role in {"TOP", "JUNGLE", "UTILITY"}:
                    comp_bonus -= 4.0 * last_pick_mult
                    counter_notes.append("Caution: team lacks reliable hard CC for picks & teamfights")

            # Early vs Scaling Tempo Balance (when comp leans 3+ one way without balance)
            if scaling_c >= 3 and early_c == 0:
                if "early" in traits:
                    comp_bonus += 6.5
                    _add_fit_tag("TEMPO_FIX")
                    synergy_notes.append("Bridges early skirmish/objective tempo for your late-scaling teammates")
                elif "scaling" in traits:
                    comp_bonus -= 4.0
                    counter_notes.append("Tempo risk: 4+ scaling picks risk losing early drakes & Voidgrubs")
            elif early_c >= 3 and scaling_c == 0 and "scaling" in traits:
                comp_bonus += 6.0
                _add_fit_tag("TEMPO_FIX")
                synergy_notes.append("Adds late-game insurance for an early-snowball team comp")

            # Cross-Role Mechanic Counter Matrix (Channels, Dash Stack, Projectiles, Stealth, Heavy Melee, Splitpush)
            mech_bonus = 0.0
            if channel_reset_cnt >= 1 and low in _INSTANT_INTERRUPT_COUNTERS:
                pts = 7.5 if channel_reset_cnt >= 2 else 4.5
                mech_bonus += pts
                _add_fit_tag("CHANNEL_STOP")
                c_list = ", ".join(channel_threat_names[:2])
                counter_notes.append(f"Instant interrupt CC shuts down enemy {c_list} channels/resets")
                comp_reasons.append("interrupts key enemy channels")
            if high_dash_cnt >= 2 and low in _ANTI_DASH_LOCKDOWN_CHAMPS:
                if has_dive_or_assassin and "anti_dive" in traits:
                    pts = 4.0 if high_dash_cnt >= 3 else 3.0
                else:
                    pts = 6.5 if high_dash_cnt >= 3 else 4.5
                mech_bonus += _take_anti_dive(pts)
                _add_fit_tag("ANTI_DIVE")
                counter_notes.append(f"Anti-mobility lockdown neutralizes {high_dash_cnt} high-dash enemies")
                comp_reasons.append("locks down high-mobility dashes")
            if projectile_cnt >= 2 and low in _PROJECTILE_DENIAL_CHAMPS:
                pts = 7.0 if projectile_cnt >= 3 else 5.0
                mech_bonus += pts
                _add_fit_tag("PROJ_DENY")
                counter_notes.append(f"Blocks/reflects high-impact projectiles across {projectile_cnt} enemies")
                comp_reasons.append("blocks key enemy projectiles")
            if (enemy_melee >= 3 or "Heavy Melee" in enemy_threats) and low in _ANTI_MELEE_PUNISHERS:
                pts = 7.0 if enemy_melee >= 4 else 5.5
                mech_bonus += pts
                _add_fit_tag("ANTI_MELEE")
                counter_notes.append(
                    f"Punishes enemy Heavy Melee ({max(enemy_melee, 3)} melee threats) in choke fights"
                )
                comp_reasons.append("punishes heavy melee clump")
            if (stealth_cnt >= 2 or (stealth_cnt >= 1 and allies_hypercarries >= 1)) and low in _ANTI_STEALTH_PEEL_CHAMPS:
                mech_bonus += _take_anti_dive(5.0)
                _add_fit_tag("ANTI_DIVE")
                counter_notes.append("Anti-stealth reveal/instant peel guards carries vs flankers")
            if "Splitpush Threat" in enemy_threats or has_enemy_splitpusher:
                if role in {"TOP", "MIDDLE"} and low in _SIDELANE_SPLIT_MATCHERS:
                    mech_bonus += 5.0
                    _add_fit_tag("ANTI_SPLIT")
                    counter_notes.append("Matches & checks enemy sidelane splitpush pressure 1v1")
                elif role in {"JUNGLE", "UTILITY"} and traits.intersection({"engage", "global"}):
                    mech_bonus += 4.0
                    _add_fit_tag("ANTI_SPLIT")
                    counter_notes.append("Hard engage / global collapse punishes sidelane splitpush")
            comp_bonus += max(-8.0, min(10.0, mech_bonus))

            # 5v5 Win-Condition Coherence & Enemy Comp Archetype Counter
            arch_bonus = 0.0
            if ally_arch == "Teamfight / Wombo":
                if traits.intersection({"engage", "teamfight", "knockup"}):
                    arch_bonus += _take_wombo(5.5)
                    _add_fit_tag("WINCON_FIT")
                    synergy_notes.append("Amplifies allied Teamfight / Wombo win condition")
                elif "splitpush" in traits and not traits.intersection({"teamfight", "engage"}):
                    arch_bonus -= 3.5
            elif ally_arch == "Protect Carry":
                if traits.intersection({"peel", "enchanter", "tank", "frontline", "anti_dive", "shield"}):
                    arch_bonus += 5.5
                    _add_fit_tag("WINCON_FIT")
                    synergy_notes.append("Reinforces Protect-the-Carry frontline & peel win condition")
                elif "assassin" in traits and role in {"TOP", "JUNGLE", "UTILITY"}:
                    arch_bonus -= 4.0
            elif ally_arch == "Poke / Siege":
                if traits.intersection({"poke", "siege", "waveclear", "peel", "anti_engage"}):
                    arch_bonus += 5.5
                    _add_fit_tag("WINCON_FIT")
                    synergy_notes.append("Strengthens allied Poke / Siege zoning win condition")
                elif "diver" in traits and not traits.intersection({"poke", "peel", "tank"}):
                    arch_bonus -= 3.5
            elif ally_arch == "Pick / Dive":
                if traits.intersection({"diver", "pick", "global", "mobility", "engage", "assassin"}):
                    arch_bonus += 5.5
                    _add_fit_tag("WINCON_FIT")
                    synergy_notes.append("Follows up on allied Pick / Dive collapse win condition")
            elif ally_arch == "Splitpush":
                if traits.intersection({"global", "waveclear", "anti_engage", "peel"}):
                    arch_bonus += 5.5
                    _add_fit_tag("WINCON_FIT")
                    synergy_notes.append("Holds mid/4v4 disengage while sidelaner splits")

            if enemy_arch == "Teamfight / Wombo" and (low in _DISENGAGE_TEAMFIGHT_COUNTERS or "splitpush" in traits):
                arch_bonus += 6.0
                _add_fit_tag("COMP_CTR")
                counter_notes.append("Disengages or out-splits enemy Teamfight / Wombo comp")
            elif enemy_arch == "Protect Carry" and (
                traits.intersection({"assassin", "diver", "poke", "anti_shield"})
            ):
                arch_bonus += 6.0
                _add_fit_tag("COMP_CTR")
                counter_notes.append("Threatens enemy Protect-the-Carry backline through shields/peel")
            elif enemy_arch == "Poke / Siege" and traits.intersection({"diver", "healing"}) and "engage" not in traits:
                arch_bonus += 4.0
                _add_fit_tag("COMP_CTR")
                counter_notes.append("Closes gap or sustains against enemy Poke / Siege")
            elif enemy_arch == "Pick / Dive" and traits.intersection({"peel", "anti_dive", "tank", "frontline"}):
                arch_bonus += _take_anti_dive(3.5)
                _add_fit_tag("COMP_CTR")
                counter_notes.append("Stabilizes teamfights against enemy Pick / Dive execution")
            elif enemy_arch == "Splitpush" and (low in _SIDELANE_SPLIT_MATCHERS or "engage" in traits):
                arch_bonus += 5.0
                _add_fit_tag("COMP_CTR")
                counter_notes.append("Neutralizes enemy Splitpush sidelane map pressure")
            comp_bonus += max(-6.0, min(11.0, arch_bonus))

            # Melee-vs-4+-ranged kiting penalty for immobile bruisers/juggernauts lacking gap-close/hard-engage
            if (
                enemy_ranged >= 4
                and traits.intersection({"bruiser", "juggernaut"})
                and not traits.intersection({"mobility", "engage", "diver", "global"})
                and low not in {"urgot", "swain", "jax"}
            ):
                comp_bonus -= 4.5
                counter_notes.append(
                    f"Caution: immobile melee bruiser easily kited by {enemy_ranged} ranged enemies"
                )

            # Solo-Lane Gank Safety (TOP/MID) & Jungle Gank-Setup Synergy
            gank_warn = False
            if role in {"TOP", "MIDDLE"} and enemy_gankers:
                if "immobile" in traits and not traits.intersection({"anti_dive", "mobility", "anti_cc", "tank", "frontline"}):
                    comp_bonus -= 4.5
                    gank_warn = True
                    counter_notes.append(f"Gank vulnerability: immobile into enemy {', '.join(enemy_gankers[:2])}")
                elif "mobility" in traits and "immobile" not in traits:
                    comp_bonus += 3.0
                    _add_fit_tag("GANK_SAFE")
                    synergy_notes.append(f"Slippery/anti-gank kit survives enemy {enemy_gankers[0]} pressure")
            elif role == "JUNGLE" and allies_picked >= 2:
                if ally_gank_setup_cnt >= 2 and traits.intersection({"early", "diver", "skirmisher", "assassin"}):
                    comp_bonus += 4.5
                    _add_fit_tag("GANK_SYNERGY")
                    synergy_notes.append("High-tempo skirmish jungler capitalizes on allied lane CC setup")
                elif ally_gank_setup_cnt == 0:
                    if "hard_cc" in traits:
                        comp_bonus += 4.5
                        if "HARD_CC" not in fit_tags:
                            _add_fit_tag("HARD_CC")
                        synergy_notes.append("Supplies hard-CC gank threat for low-CC lanes")
                    elif low in {"master yi", "shyvana", "karthus", "graves", "nidalee"}:
                        comp_bonus -= 4.0
                        counter_notes.append("Caution: zero hard-CC jungler with low-CC laners struggles to force ganks")

            # Pick-Order Awareness: Blind-Pick Safety & Multi-Role Flex Deception vs Counter-Pick
            if is_blind_pick:
                if "blind_safe" in traits:
                    comp_bonus += 9.0 if role in {"TOP", "MIDDLE"} else 7.5
                    _add_fit_tag("BLIND_SAFE")
                    synergy_notes.append(
                        f"Blind-pick safe with neutral matchup spread ({enemies_remaining or 'multiple'} enemy picks left)"
                    )
                    comp_reasons.append("safe blind pick with flex laning")
                elif "counter_vulnerable" in traits:
                    comp_bonus -= 11.5 if role in {"TOP", "MIDDLE"} else 7.0
                    _add_fit_tag("BLIND_RISK")
                    counter_notes.append(
                        f"Blind-pick risk: sharp hard-counters remain open ({enemies_remaining or 'multiple'} enemy picks left)"
                    )
                if roles_len_by_low.get(low, 0) >= 2 and (
                    enemies_remaining >= 2
                    or lane_read.get("pick_position_mode") == "blind_pick"
                    or allies_picked >= 1
                    or bool(enemy_champs)
                ):
                    comp_bonus += 3.5
                    _add_fit_tag("FLEX_PICK")
                    synergy_notes.append("Multi-role flex hides your lane assignment from enemy counter-picks")
            elif direct_enemy_low and (weighted_counter_pts >= 2.0 or counter_delta >= 1.5):
                _add_fit_tag("COUNTER_PICK")
                if is_counter_pick and weighted_counter_pts >= 2.0:
                    comp_bonus += 2.0

            # 4. Personal Readiness (Empirical Bayes WR edge vs OP.GG baseline, recency decay, KDA/streak/trajectory, complexity, draft-suitability gate)
            _ps_wc = (
                (player_playstyle.get("win_conditions") if isinstance(player_playstyle, dict) else None)
                or {}
            )
            acct_streak_ctx = str(context.get("account_streak") or _ps_wc.get("account_streak") or "")
            mom_delta_ctx = float(
                context.get("momentum_delta")
                if context.get("momentum_delta") is not None
                else (_ps_wc.get("momentum_delta") or 0.0)
            )
            readiness = StatisticalFallbackProvider.compute_personal_readiness(
                mastery_pts=mastery_pts,
                mastery_level=mastery_level,
                last_play_time_ms=last_play_time,
                personal_games=personal_games,
                personal_wr=personal_wr,
                personal_kda=personal_kda,
                personal_role=personal_role,
                recent_streak=recent_streak,
                trend_delta=trend_delta,
                recent_games=recent_games_cnt,
                account_streak=acct_streak_ctx,
                momentum_delta=mom_delta_ctx,
                target_role=role,
                meta_wr=meta_wr,
                traits=traits,
                has_real_riot_profile=has_real_riot_profile,
                has_real_masteries=has_real_masteries,
                weighted_counter_pts=weighted_counter_pts,
                comp_bonus=comp_bonus,
                fit_tags=fit_tags,
                now_ms=now_ms,
            )
            comfort_score = float(readiness["comfort_score"])
            high_skill_novice = bool(readiness["high_skill_novice"])
            is_rusty = bool(readiness["is_rusty"])
            is_cold_form = bool(readiness["is_cold_form"])
            is_hot_streak = bool(readiness["is_hot_streak"])
            is_proven_main = bool(readiness["is_proven_main"])
            days_since_played = readiness["days_since_played"]
            raw_ev_delta = float(readiness["raw_ev_delta"])

            if is_cold_form:
                _add_fit_tag("COLD_FORM")
            elif is_hot_streak:
                _add_fit_tag("COMFORT_HOT")
            elif is_proven_main:
                _add_fit_tag("MASTERY_COMFORT")
            elif is_rusty and mastery_pts >= 30_000 and len(fit_tags) < 3:
                _add_fit_tag("RUSTY_MASTERY")

            draft_suitability = float(readiness.get("draft_suitability", 1.0))
            if style_fit_fn is not None:
                style_res = style_fit_fn(
                    name,
                    role,
                    player_playstyle,
                    traits=traits,
                    personal_games=personal_games,
                    mastery_pts=mastery_pts,
                    draft_suitability=draft_suitability,
                    meta_wr=meta_wr,
                )
                raw_style_score = float(style_res["style_score"])
                combined_personal = max(-7.0, min(9.5, comfort_score + raw_style_score))
                style_score = round(combined_personal - comfort_score, 2)
                style_raw_fit = float(style_res["raw_fit"])
                is_style_fit = bool(style_res["is_style_fit"]) and style_score >= 1.5
                style_tag = str(style_res["style_tag"])
                style_note = str(style_res["style_note"])
                if is_style_fit:
                    _add_fit_tag("STYLE_FIT")
            else:
                combined_personal = comfort_score
                style_score = 0.0
                style_raw_fit = 0.0
                is_style_fit = False
                style_tag = ""
                style_note = ""

            # 5. OP.GG Win Rate STRICTLY prioritized over Tier (with Bayesian low-sample PR shrinkage)
            effective_wr = meta_wr
            sample_penalty = 0.0
            if is_low_sample:
                shrink = max(0.0, min(1.0, meta_pr / max(min_pick_rate, 0.1)))
                effective_wr = 50.0 + (meta_wr - 50.0) * shrink * 0.5
                sample_penalty = -6.0 if is_active_high_mastery else -22.0

            if ranking_priority == "win_rate":
                meta_score = (effective_wr - 49.0) * 8.4 + (4 - tier) * 0.25
            else:
                meta_score = (effective_wr - 49.0) * 4.5 + (4 - tier) * 2.8

            # Clamp counter & synergy runaways so no single lane stat overrides catastrophic 4-AP/4-AD comp errors
            clamped_counter_pts = max(-10.0, min(10.5, weighted_counter_pts))
            clamped_synergy_pts = max(-7.5, min(11.5, weighted_synergy_pts))

            # 6. Multi-Factor Harmony Bonus: reward well-rounded picks satisfying 3-4 pillars simultaneously!
            harmony_bonus = 0.0
            has_red_flag = bool({"WARN_4AP", "WARN_4AD", "NO_PEEL_DIVE", "WEAK_DUO", "BLIND_RISK"}.intersection(fit_tags))
            if (
                not has_red_flag
                and sample_penalty == 0.0
                and comp_bonus >= -5.0
                and clamped_counter_pts >= -1.5
                and clamped_synergy_pts >= -1.5
            ):
                pillars_met = (
                    int(effective_wr >= 50.8)
                    + int(weighted_counter_pts >= 1.2 or bot_2v2_bonus >= 4.0)
                    + int(weighted_synergy_pts >= 1.2)
                    + int(comp_bonus >= 4.0)
                )
                if pillars_met >= 4:
                    harmony_bonus = 6.5
                    _add_fit_tag("ALL_IN_ONE")
                elif pillars_met == 3:
                    harmony_bonus = 3.5

            total = (
                46.0
                + meta_score
                + sample_penalty
                + clamped_counter_pts * 5.2
                + clamped_synergy_pts * 4.4
                + comp_bonus
                + harmony_bonus
                + combined_personal
            )

            comfort_meta_wr_ok = meta_wr >= 50.0 or (
                personal_games >= 5
                and personal_wr is not None
                and personal_wr >= 54.0
                and meta_wr >= 48.0
            )
            # Assign primary strategic archetype tag (Comp Fix -> Counter -> Top Win Rate -> Synergy -> Comfort)
            if comp_bonus >= 15.0:
                tag = "Comp Fix"
            elif (
                weighted_counter_pts >= 2.0
                and matchup_delta_mean > 0.0
                and not is_low_sample
                and meta_wr >= 50.5
                and comp_bonus >= -5.0
            ):
                tag = "Hard Counter"
            elif wr_rank in {1, 2, 3} and meta_wr >= 52.3 and comp_bonus >= -5.0:
                tag = "Top Win Rate"
            elif (
                (is_hot_streak or (is_proven_main and comfort_score >= 5.5))
                and weighted_synergy_pts < 2.5
                and comfort_meta_wr_ok
                and counter_delta >= -0.5
                and comp_bonus >= -5.0
            ):
                tag = "Comfort + Meta"
            elif weighted_synergy_pts >= 2.5 or comp_bonus >= 8.0:
                tag = "Team Synergy"
            elif (
                weighted_counter_pts >= 1.5
                and matchup_delta_mean > 0.0
                and not is_low_sample
                and comp_bonus >= -5.0
            ):
                tag = "Hard Counter"
            elif (
                comfort_score >= 3.5
                and not is_rusty
                and not is_cold_form
                and comfort_meta_wr_ok
                and counter_delta >= -0.5
                and comp_bonus >= -5.0
            ):
                tag = "Comfort + Meta"
            else:
                tag = "Blind-Safe Flex"

            vs_pos_entries.sort(key=lambda x: (x[0], x[1]), reverse=True)
            vs_neg_entries.sort(key=lambda x: (x[0], x[1]), reverse=True)
            syn_pos_entries.sort(key=lambda x: (x[0], x[1]), reverse=True)
            syn_neg_entries.sort(key=lambda x: (x[0], x[1]), reverse=True)

            scored.append(
                {
                    "name": name,
                    "tag": tag,
                    "score": total,
                    "meta_wr": meta_wr,
                    "wr_rank": wr_rank,
                    "tier": tier,
                    "damage_type": dmg,
                    "comp_bonus": round(comp_bonus, 1),
                    "comp_reasons": comp_reasons,
                    "comp_penalty_warn": comp_penalty_warn,
                    "counter_delta": round(counter_delta, 1),
                    "matchup_delta_mean": matchup_delta_mean,
                    "matched_enemy_count": matched_enemy_count,
                    "weighted_counter_pts": round(weighted_counter_pts, 2),
                    "is_low_sample": is_low_sample,
                    "synergy_delta": round(synergy_delta, 1),
                    "weighted_synergy_pts": round(weighted_synergy_pts, 2),
                    "personal_wr": personal_wr,
                    "personal_games": personal_games,
                    "mastery_pts": mastery_pts,
                    "mastery_level": mastery_level,
                    "comfort_score": round(comfort_score, 2),
                    "style_score": style_score,
                    "style_raw_fit": style_raw_fit,
                    "is_style_fit": is_style_fit,
                    "style_tag": style_tag,
                    "style_note": style_note,
                    "raw_ev_delta": round(raw_ev_delta, 2),
                    "days_since_played": days_since_played,
                    "is_rusty": is_rusty,
                    "is_cold_form": is_cold_form,
                    "is_hot_streak": is_hot_streak,
                    "is_proven_main": is_proven_main,
                    "recent_streak": recent_streak,
                    "my_tag": str(readiness["prompt_tag"]),
                    "counter_notes": counter_notes,
                    "synergy_notes": synergy_notes,
                    "vs_pos": [x[2] for x in vs_pos_entries[:3]],
                    "vs_neg": [x[2] for x in vs_neg_entries[:2]],
                    "syn_pos": [x[2] for x in syn_pos_entries[:2]],
                    "syn_neg": [x[2] for x in syn_neg_entries[:2]],
                    "fit_tags": prioritize_fit_tags(fit_tags)[:3],
                    "traits": traits,
                    "gank_warn": gank_warn,
                    "sylas_warn": bool(has_enemy_sylas and low in _SYLAS_PRIME_ULTS),
                    "high_skill_novice": high_skill_novice,
                }
            )

        scored.sort(key=lambda x: (x["score"], x["meta_wr"]), reverse=True)

        # Extreme late-draft safeguard: if nearly all lane_meta champions are banned/picked (< 3 left),
        # supplement with highest-WR unpicked/unbanned flex picks from all_roles_meta to preserve >= 3 choices.
        if len(scored) < 3:
            seen_scored = {item["name"].lower() for item in scored}
            all_roles_meta: dict[str, list[dict[str, Any]]] = context.get("all_roles_meta", {})
            flex_extras: list[dict[str, Any]] = []
            for r_stats in all_roles_meta.values():
                for st in r_stats:
                    cname = st.get("champion_name", "")
                    low = cname.lower()
                    if not cname or low in unavailable or low in seen_scored:
                        continue
                    seen_scored.add(low)
                    wr = float(st.get("win_rate", 50.0))
                    t_info = champ_traits.get(low, {})
                    flex_extras.append(
                        {
                            "name": cname,
                            "tag": "Blind-Safe Flex",
                            "score": 45.0 + (wr - 49.0) * 6.0,
                            "meta_wr": wr,
                            "wr_rank": int(st.get("win_rate_rank", 0) or 0),
                            "tier": 3 if st.get("tier") is None else int(st.get("tier")),
                            "damage_type": t_info.get("damage_type", ""),
                            "comp_bonus": 0.0,
                            "comp_reasons": [],
                            "comp_penalty_warn": "",
                            "counter_delta": 0.0,
                            "matchup_delta_mean": 0.0,
                            "matched_enemy_count": 0,
                            "weighted_counter_pts": 0.0,
                            "is_low_sample": False,
                            "synergy_delta": 0.0,
                            "weighted_synergy_pts": 0.0,
                            "personal_wr": None,
                            "personal_games": 0,
                            "mastery_pts": 0,
                            "mastery_level": 0,
                            "comfort_score": 0.0,
                            "style_score": 0.0,
                            "style_raw_fit": 0.0,
                            "is_style_fit": False,
                            "style_tag": "",
                            "style_note": "",
                            "raw_ev_delta": 0.0,
                            "days_since_played": None,
                            "is_rusty": False,
                            "is_cold_form": False,
                            "is_hot_streak": False,
                            "is_proven_main": False,
                            "recent_streak": "",
                            "my_tag": "",
                            "counter_notes": [f"Cross-role flex option ({wr:.1f}% OP.GG WR)"],
                            "synergy_notes": [],
                            "vs_pos": [],
                            "vs_neg": [],
                            "syn_pos": [],
                            "syn_neg": [],
                            "fit_tags": [],
                            "traits": set(t_info.get("traits", [])),
                        }
                    )
            flex_extras.sort(key=lambda x: x["meta_wr"], reverse=True)
            scored.extend(flex_extras[: max(0, 4 - len(scored))])

        return scored

    @staticmethod
    def _finite_float(value: Any, default: float = 0.0) -> float:
        if value is None or isinstance(value, bool):
            return default
        try:
            num = float(value)
        except (TypeError, ValueError):
            return default
        return num if math.isfinite(num) else default

    @staticmethod
    def _pad_recommendations_to_min(
        recs: list[ChampionRecommendation],
        *,
        context: dict[str, Any],
        turn_type: str,
        game_mode: str,
        min_choices: int = 3,
    ) -> list[ChampionRecommendation]:
        """Pad recommendations up to min_choices using real unbanned/unpicked League champions."""
        if len(recs) >= min_choices:
            return recs

        from draftsage.services.ddragon import _CORE_CHAMPIONS

        core_by_low = {
            name.lower(): (name, key, roles, dmg)
            for _, key, name, roles, dmg, _ in _CORE_CHAMPIONS
        }
        key_to_low = {key.lower(): name.lower() for _, key, name, _, _, _ in _CORE_CHAMPIONS}

        def _canon_low(raw: str) -> str:
            norm = raw.strip().lower()
            if norm in core_by_low:
                return norm
            if norm in key_to_low:
                return key_to_low[norm]
            cleaned = norm.replace("'", "").replace(" ", "").replace(".", "")
            return key_to_low.get(cleaned, norm)

        forbidden_low: set[str] = {
            _canon_low(str(c)) for c in context.get("unavailable_champions", []) if c
        }
        forbidden_low.update(_canon_low(r.champion_name) for r in recs if r.champion_name)
        if turn_type == "ban":
            forbidden_low.update(_canon_low(str(c)) for c in context.get("ally_champions", []) if c)
            self_intent = str(context.get("self_intent_champion", "") or "")
            if self_intent:
                forbidden_low.add(_canon_low(self_intent))

        role = str(context.get("role", "MIDDLE") or "MIDDLE").upper()
        candidates: list[tuple[str, float, int, int, str]] = []

        all_roles_meta: dict[str, list[dict[str, Any]]] = context.get("all_roles_meta") or {}
        role_entries = sorted(
            all_roles_meta.get(role) or [],
            key=lambda s: StatisticalFallbackProvider._finite_float(s.get("win_rate"), 50.0),
            reverse=True,
        )
        other_entries: list[dict[str, Any]] = []
        for r_key, r_list in all_roles_meta.items():
            if str(r_key).upper() != role and isinstance(r_list, list):
                other_entries.extend(r_list)
        other_entries.sort(
            key=lambda s: StatisticalFallbackProvider._finite_float(s.get("win_rate"), 50.0),
            reverse=True,
        )
        for stat in (*role_entries, *other_entries):
            raw_name = str(stat.get("champion_name", "") or "").strip()
            if not raw_name:
                continue
            c_low = _canon_low(raw_name)
            core_match = core_by_low.get(c_low)
            disp_name = core_match[0] if core_match else raw_name
            dmg = core_match[3] if core_match else ""
            wr = StatisticalFallbackProvider._finite_float(stat.get("win_rate"), 50.0)
            wr_rank = int(stat.get("win_rate_rank", 0) or 0)
            tier = int(stat.get("tier", 3) or 3)
            candidates.append((disp_name, wr, wr_rank, tier, dmg))

        core_matching_role = [
            (name, 50.0, 0, 3, dmg)
            for _, _, name, roles, dmg, _ in _CORE_CHAMPIONS
            if role in roles
        ]
        core_other_roles = [
            (name, 50.0, 0, 3, dmg)
            for _, _, name, roles, dmg, _ in _CORE_CHAMPIONS
            if role not in roles
        ]
        candidates.extend(core_matching_role)
        candidates.extend(core_other_roles)

        padded = list(recs)
        for disp_name, wr, wr_rank, tier, dmg in candidates:
            if len(padded) >= min_choices:
                break
            c_low = _canon_low(disp_name)
            if c_low in forbidden_low:
                continue
            forbidden_low.add(c_low)
            if game_mode in {"aram", "aram_mayhem"}:
                tag = "Trade Target · Bridge Fit"
                pool_status = "trade_target"
                rationale = (
                    f"Consider trading for {disp_name}: fallback option added because fewer than "
                    f"{min_choices} unbanned meta pool candidates were available."
                )
                tradeoff = "Outside current roll/bench pool; verify team frontline and damage balance before trading."
                synergy_notes = ["Backup option preserving multi-choice draft diversity"]
                counter_notes = ["Unbanned, unpicked fallback candidate"]
            elif turn_type == "ban":
                tag = "High-Threat Ban"
                pool_status = ""
                rationale = (
                    f"Consider banning {disp_name}: fallback ban option added because fewer than "
                    f"{min_choices} role meta candidates were available."
                )
                tradeoff = "General precaution ban when direct lane threat data is sparse."
                synergy_notes = ["Keeps your planned picks and allies unbanned"]
                counter_notes = ["Unbanned, unpicked fallback ban target"]
            else:
                tag = "Flex Backup"
                pool_status = ""
                rationale = (
                    f"Backup option {disp_name}: added because fewer than "
                    f"{min_choices} unbanned {role} meta candidates were available."
                )
                tradeoff = "Fallback flex pick — confirm lane comfort and team damage balance."
                synergy_notes = ["Preserves multi-choice draft diversity across open champions"]
                counter_notes = ["Unbanned, unpicked fallback pick option"]
            padded.append(
                ChampionRecommendation(
                    rank=len(padded) + 1,
                    champion_name=disp_name,
                    tag=tag,
                    pool_status=pool_status,
                    confidence_score=55,
                    meta_win_rate=wr,
                    win_rate_rank=wr_rank,
                    opgg_tier=tier,
                    matchup_delta=0.0,
                    damage_type=dmg,
                    rationale=rationale,
                    synergy_notes=synergy_notes,
                    counter_notes=counter_notes,
                    tradeoff=tradeoff,
                )
            )

        if len(padded) < min_choices:
            raise ValueError(
                f"Unable to produce {min_choices} legal distinct {turn_type} recommendations "
                f"(only {len(padded)} unbanned/unpicked candidates remain)."
            )
        return padded

    @staticmethod
    def compute_personal_readiness(
        *,
        mastery_pts: int,
        mastery_level: int = 0,
        last_play_time_ms: int = 0,
        personal_games: int = 0,
        personal_wr: float | None = None,
        personal_kda: float = 0.0,
        personal_role: str = "",
        recent_streak: str = "",
        trend_delta: float = 0.0,
        recent_games: int = 0,
        account_streak: str = "",
        momentum_delta: float = 0.0,
        target_role: str = "MIDDLE",
        meta_wr: float = 50.0,
        traits: set[str] | frozenset[str] = frozenset(),
        has_real_riot_profile: bool = False,
        has_real_masteries: bool | None = None,
        weighted_counter_pts: float = 0.0,
        comp_bonus: float = 0.0,
        fit_tags: set[str] | list[str] | None = None,
        ignore_role_mismatch: bool = False,
        now_ms: int | None = None,
    ) -> dict[str, Any]:
        """Compute Empirical Bayes personal expected value, recency decay, and draft-gated comfort score."""
        cur_ms = now_ms if now_ms is not None else int(time.time() * 1000)
        tag_set = set(fit_tags or ())

        # Sanitize float inputs against NaN/inf and clamp win rate to [0, 100]
        if personal_wr is not None and not isinstance(personal_wr, bool):
            try:
                pwr_f = float(personal_wr)
                personal_wr = max(0.0, min(100.0, pwr_f)) if math.isfinite(pwr_f) else None
            except (TypeError, ValueError):
                personal_wr = None
        else:
            personal_wr = None
        personal_kda = StatisticalFallbackProvider._finite_float(personal_kda, 0.0)
        meta_wr = StatisticalFallbackProvider._finite_float(meta_wr, 50.0)
        weighted_counter_pts = StatisticalFallbackProvider._finite_float(weighted_counter_pts, 0.0)
        comp_bonus = StatisticalFallbackProvider._finite_float(comp_bonus, 0.0)
        trend_delta = max(-35.0, min(35.0, StatisticalFallbackProvider._finite_float(trend_delta, 0.0)))
        momentum_delta = max(-30.0, min(30.0, StatisticalFallbackProvider._finite_float(momentum_delta, 0.0)))
        eff_recent_games = recent_games if recent_games > 0 else personal_games

        # Normalize epoch-seconds timestamps (0 < ts < 1e11) to epoch milliseconds
        raw_lpt = StatisticalFallbackProvider._finite_float(last_play_time_ms, 0.0)
        if 0.0 < raw_lpt < 1e11:
            raw_lpt *= 1000.0
        last_play_time_ms = int(raw_lpt) if raw_lpt > 0.0 else 0

        role_match = (
            ignore_role_mismatch
            or not personal_role
            or personal_role.upper() == target_role.upper()
        )
        role_form_factor = 1.0 if role_match else 0.45
        role_mast_factor = 1.0 if role_match else 0.65

        # 1. Recency / rust decay from Riot `lastPlayTime` (epoch ms)
        days_since_played: int | None = None
        if personal_games >= 1:
            recency_factor = 1.0
            if last_play_time_ms > 0:
                days_since_played = int(max(0.0, (cur_ms - last_play_time_ms) / 86_400_000.0))
        elif last_play_time_ms > 0:
            days_f = max(0.0, (cur_ms - last_play_time_ms) / 86_400_000.0)
            days_since_played = int(days_f)
            if days_f <= 30.0:
                recency_factor = 1.0
            elif days_f <= 90.0:
                recency_factor = 0.85
            elif days_f <= 180.0:
                recency_factor = 0.65
            elif days_f <= 365.0:
                recency_factor = 0.42
            else:
                recency_factor = 0.25
        else:
            # Timestamp omitted (e.g., synthetic profile): mild discount below verified active play
            recency_factor = 0.85

        is_rusty = (
            mastery_pts >= 25_000
            and personal_games == 0
            and days_since_played is not None
            and days_since_played > 180
        )

        # 2. Empirical Bayes personal win-rate edge anchored at champion's OP.GG meta baseline
        raw_ev_delta = 0.0
        form_pts = 0.0
        if personal_games >= 1 and personal_wr is not None:
            prior_wr = max(45.0, min(55.0, meta_wr))
            wins_est = (personal_wr / 100.0) * personal_games
            prior_games = 10.0
            posterior_wr = ((wins_est + prior_games * (prior_wr / 100.0)) / (personal_games + prior_games)) * 100.0
            trust = min(1.0, personal_games / 4.0)
            raw_ev_delta = (posterior_wr - prior_wr) * trust * role_form_factor
            form_pts = max(-6.0, min(6.5, raw_ev_delta * 0.65))

        # 3. KDA execution, recent streak momentum & trajectory
        momentum_pts = 0.0
        if personal_games >= 3 and personal_kda > 0.0:
            if personal_kda >= 3.5:
                momentum_pts += 0.7 * role_form_factor
            elif personal_kda >= 2.8:
                momentum_pts += 0.3 * role_form_factor
            elif personal_kda < 1.8:
                momentum_pts -= 0.7 * role_form_factor

        streak_upper = str(recent_streak or "").strip().upper()
        is_valid_streak = (
            len(streak_upper) >= 2
            and streak_upper[0] in {"W", "L"}
            and streak_upper[1:].isascii()
            and streak_upper[1:].isdigit()
        )
        if is_valid_streak:
            s_len = int(streak_upper[1:])
            if streak_upper[0] == "W":
                if personal_games >= 3 and s_len >= 3:
                    momentum_pts += 0.6 * role_form_factor
                elif s_len >= 2:
                    momentum_pts += 0.25 * role_form_factor
            else:
                if personal_games >= 3 and s_len >= 3:
                    momentum_pts -= 0.7 * role_form_factor
                elif s_len >= 2:
                    momentum_pts -= 0.25 * role_form_factor

        if personal_games >= 5:
            if trend_delta >= 12.0:
                momentum_pts += 0.75 * role_form_factor
            elif trend_delta <= -12.0:
                momentum_pts -= 0.75 * role_form_factor

        # 4. Logarithmic mastery × champion complexity × recency
        if mastery_pts >= 10_000:
            base_mast = min(1.0, math.log10(max(mastery_pts, 1_000) / 1_000.0) / math.log10(250.0))
        elif mastery_level >= 4:
            base_mast = 0.25
        else:
            base_mast = 0.0

        complexity_mult = 1.30 if "high_skill" in traits else 1.0
        mastery_pts_bonus = base_mast * recency_factor * complexity_mult * role_mast_factor * 3.5

        # 5. Cold-form & high-skill novice detection (gated on role_match so off-role losses stay off main role)
        is_cold_form = (
            role_match
            and personal_games >= 4
            and personal_wr is not None
            and (
                (raw_ev_delta <= -5.5 and personal_wr <= 44.0)
                or (personal_games >= 5 and personal_wr <= 40.0)
            )
        )
        effective_has_real_masteries = (
            has_real_riot_profile if has_real_masteries is None else bool(has_real_masteries)
        )
        high_skill_novice = bool(
            has_real_riot_profile
            and effective_has_real_masteries
            and "high_skill" in traits
            and mastery_pts < 20_000
            and personal_games < 5
        )

        # 6. Combine and gate ONLY positive bonuses by draft suitability (never suppress negative warnings!)
        if tag_set & {"WARN_4AP", "WARN_4AD"}:
            draft_suitability = 0.0
        elif (
            weighted_counter_pts <= -4.5
            or bool(tag_set & {"NO_PEEL_DIVE", "BLIND_RISK", "WEAK_DUO"})
        ):
            draft_suitability = 0.25
        elif weighted_counter_pts <= -2.0 or comp_bonus <= -6.0:
            draft_suitability = 0.55
        elif meta_wr < 48.0 and personal_games < 5:
            draft_suitability = 0.5
        else:
            draft_suitability = 1.0

        # Account-level streak & momentum stabilization (cold tilt -> steady comfort; hot streak -> ride hot main)
        acct_str = str(account_streak or "").strip().upper()
        acct_win_streak = 0
        acct_loss_streak = 0
        if (
            len(acct_str) >= 2
            and acct_str[0] in {"W", "L"}
            and acct_str[1:].isascii()
            and acct_str[1:].isdigit()
        ):
            if acct_str[0] == "W":
                acct_win_streak = int(acct_str[1:])
            else:
                acct_loss_streak = int(acct_str[1:])

        acct_penalty = 0.0
        if acct_loss_streak >= 3 or momentum_delta <= -15.0:
            if (
                role_match
                and not is_cold_form
                and not is_rusty
                and draft_suitability >= 0.8
                and (
                    mastery_pts >= 25_000
                    or (personal_games >= 4 and (personal_wr or 0.0) >= 50.0)
                )
            ):
                momentum_pts += 0.8
            elif (
                "high_skill" in traits
                and personal_games < 3
                and mastery_pts < 15_000
                and has_real_riot_profile
            ):
                acct_penalty = 0.8
        elif acct_win_streak >= 3 or momentum_delta >= 15.0:
            if (
                role_match
                and not is_cold_form
                and eff_recent_games >= 3
                and is_valid_streak
                and streak_upper.startswith("W")
            ):
                momentum_pts += 0.5

        raw_comfort = form_pts + momentum_pts + mastery_pts_bonus - acct_penalty
        if high_skill_novice:
            raw_comfort -= 2.5

        if raw_comfort > 0.0:
            comfort_score = min(8.5, raw_comfort * draft_suitability)
        else:
            comfort_score = max(-6.0, raw_comfort)

        is_hot_streak = (
            personal_games >= 4
            and personal_wr is not None
            and personal_wr >= 56.0
            and raw_ev_delta >= 2.5
            and role_match
            and not is_cold_form
            and draft_suitability >= 0.55
        )
        is_proven_main = (
            not is_cold_form
            and not is_rusty
            and not is_hot_streak
            and role_match
            and draft_suitability >= 0.8
            and comfort_score >= 3.0
            and (
                mastery_pts >= 25_000
                or mastery_level >= 5
                or (personal_games >= 3 and (personal_wr or 0.0) >= 50.0)
            )
        )

        # 7. Compact inline prompt summary (`my` field for LLM context)
        my_parts: list[str] = []
        if mastery_pts >= 5_000:
            my_parts.append(f"{round(mastery_pts / 1000)}k")
        if personal_games >= 1 and personal_wr is not None:
            my_parts.append(f"{personal_games}g/{round(personal_wr)}%")
        if is_valid_streak and int(streak_upper[1:]) >= 2 and personal_games >= 3:
            my_parts.append(streak_upper)
        if personal_games >= 5 and trend_delta >= 15.0:
            my_parts.append("up")
        elif personal_games >= 5 and trend_delta <= -15.0:
            my_parts.append("dn")
        if is_cold_form:
            my_parts.append("cold")
        elif is_rusty:
            my_parts.append("rusty")
        elif not role_match and personal_games >= 1:
            my_parts.append("offrole")

        return {
            "comfort_score": comfort_score,
            "raw_ev_delta": raw_ev_delta,
            "recency_factor": recency_factor,
            "days_since_played": days_since_played,
            "is_rusty": is_rusty,
            "is_cold_form": is_cold_form,
            "is_hot_streak": is_hot_streak,
            "is_proven_main": is_proven_main,
            "role_match": role_match,
            "high_skill_novice": high_skill_novice,
            "draft_suitability": draft_suitability,
            "prompt_tag": ",".join(my_parts),
        }

    @staticmethod
    def is_competitive_mastery_candidate(item: dict[str, Any], *, ref_score: float) -> bool:
        """Return True only when a mastery/history pick genuinely competes on draft EV (no blind forcing)."""
        if item.get("is_rusty") or item.get("is_cold_form"):
            return False
        try:
            comfort = float(item.get("comfort_score", 0.0) or 0.0)
            w_ctr = float(item.get("weighted_counter_pts", 0.0) or 0.0)
            score = float(item.get("score", 0.0) or 0.0)
            ref = float(ref_score)
        except (TypeError, ValueError):
            return False
        if not (
            math.isfinite(comfort)
            and math.isfinite(w_ctr)
            and math.isfinite(score)
            and math.isfinite(ref)
        ):
            return False
        if comfort < 1.5:
            return False
        if w_ctr <= -2.5:
            return False
        if set(item.get("fit_tags") or ()) & {
            "WARN_4AP",
            "WARN_4AD",
            "NO_PEEL_DIVE",
            "BLIND_RISK",
            "WEAK_DUO",
            "COLD_FORM",
        }:
            return False
        return score >= (ref - 22.0)

    @staticmethod
    def _critical_comp_selection_pool(
        scored: list[dict[str, Any]], context: dict[str, Any]
    ) -> list[dict[str, Any]]:
        """Filter out 4th-AP / 4th-AD candidates under critical damage skew when >= 4 balanced options exist."""
        role = str(context.get("role", "MIDDLE") or "MIDDLE").upper()
        ally_champs: list[str] = context.get("ally_champions", [])
        comp_needs: dict[str, Any] = context.get("team_comp_needs", {})

        needed_dmg = comp_needs.get("needed_damage_type", "")
        skew_severity = str(comp_needs.get("damage_skew_severity", "") or "")
        allies_picked = int(comp_needs.get("picked_count", len(ally_champs)))
        allies_ad = int(comp_needs.get("ad_count", 0))
        allies_pure_ad = int(comp_needs.get("pure_ad_count", allies_ad))
        allies_ap = int(comp_needs.get("ap_count", 0))
        allies_pure_ap = int(comp_needs.get("pure_ap_count", allies_ap))
        ap_carry_w = float(comp_needs.get("ap_carry_weight", allies_pure_ap))
        ad_carry_w = float(comp_needs.get("ad_carry_weight", allies_pure_ad))
        has_explicit_skew = "damage_skew_severity" in comp_needs
        if not needed_dmg and not has_explicit_skew:
            if ap_carry_w >= 2.5 or (allies_pure_ap >= 2 and allies_ad == 0):
                needed_dmg = "AD"
            elif ad_carry_w >= 2.5 or (allies_ad >= 2 and allies_pure_ap == 0):
                needed_dmg = "AP"
        if not skew_severity and needed_dmg:
            if (
                needed_dmg == "AD"
                and (ap_carry_w >= 2.5 or (allies_pure_ap >= 2 and allies_picked >= 3 and allies_ad == 0))
            ) or (
                needed_dmg == "AP"
                and (ad_carry_w >= 2.5 or (allies_ad >= 2 and allies_picked >= 3 and allies_pure_ap == 0))
            ):
                skew_severity = "critical"
            else:
                skew_severity = "moderate"

        selection_pool = list(scored)
        is_crit_ap = skew_severity == "critical" or (not has_explicit_skew and allies_pure_ap >= 3)
        is_crit_ad = skew_severity == "critical" or (not has_explicit_skew and allies_pure_ad >= 3)
        if needed_dmg == "AD" and is_crit_ap and role != "UTILITY":
            non_ap = [c for c in scored if c["damage_type"] != "AP"]
            if len(non_ap) >= 4:
                selection_pool = non_ap
        elif needed_dmg == "AP" and is_crit_ad and role in {"MIDDLE", "JUNGLE", "TOP"}:
            non_ad = [c for c in scored if c["damage_type"] != "AD"]
            if len(non_ad) >= 4:
                selection_pool = non_ad
        return selection_pool

    @staticmethod
    def _compress_comp_reason(raw_reason: str) -> str:
        """Compress a verbose comp_reason into a short natural esports clause."""
        low = raw_reason.lower()
        if "crucial ad dps" in low or "balances ap-heavy" in low:
            return "fixes your AP-heavy comp"
        if "physical/mixed dps" in low:
            return "adds mixed DPS for an AP-heavy squad"
        if "crucial ap magic" in low or "balances ad-heavy" in low:
            return "fixes your AD-heavy comp"
        if "mixed magic/physical" in low:
            return "adds mixed magic threat vs armor"
        if "primary engage" in low:
            return "adds primary engage"
        if "anchors frontline" in low:
            return "adds needed frontline"
        if "heavy ad" in low:
            return "counters enemy heavy AD"
        if "heavy ap" in low:
            return "checks enemy heavy AP"
        if "multi-tank" in low:
            return "shreds enemy tanks"
        if "dive/assassins" in low:
            return "shuts down enemy dive"
        if "healing sustain" in low:
            return "checks enemy sustain"
        if "breaks enemy shields" in low:
            return "breaks enemy shields"
        if "heavy cc" in low:
            return "neutralizes enemy CC"
        if "hard-cc deficit" in low:
            return "adds missing hard CC"
        if "key enemy channels" in low:
            return "interrupts enemy channels"
        if "high-mobility dashes" in low:
            return "locks down enemy dashes"
        if "key enemy projectiles" in low:
            return "blocks key projectiles"
        if "melee clump" in low:
            return "punishes melee clumps"
        if "safe blind pick" in low:
            return "safe blind pick"
        short = raw_reason.split("—")[0].strip().rstrip(".")
        return short[:1].lower() + short[1:] if short else ""

    @staticmethod
    def build_pick_recommendation(
        item: dict[str, Any],
        rank: int,
        context: dict[str, Any],
        *,
        top_score: float | None = None,
    ) -> ChampionRecommendation:
        """Build a standardized ChampionRecommendation card from a scored pick dict."""
        role = str(context.get("role", "MIDDLE") or "MIDDLE").upper()
        enemy_champs: list[str] = context.get("enemy_champions", [])
        ally_champs: list[str] = context.get("ally_champions", [])
        enemy_comp: dict[str, Any] = context.get("enemy_comp_threats", {})
        enemy_threats: set[str] = set(enemy_comp.get("threat_tags", []))
        lane_read: dict[str, Any] = context.get("lane_matchup_read", {})
        direct_enemy_opp = str(lane_read.get("enemy_lane_opponent", "") or "")
        direct_enemy_status = str(lane_read.get("enemy_lane_status", "") or "")
        ally_lane_partner = str(lane_read.get("ally_lane_partner", "") or "")
        is_bot_duo = bool(lane_read.get("is_bot_duo", role in {"BOTTOM", "UTILITY"}))
        has_dive_or_assassin = bool(
            enemy_threats.intersection({"Heavy Dive/Mobility", "Assassin Threat", "Double Assassin"})
        )

        m_delta = float(item.get("matchup_delta_mean", item["counter_delta"]))
        matched_enemy_cnt = int(item.get("matched_enemy_count", 0) or 0)
        vs_pos = list(item.get("vs_pos") or [])
        syn_pos = list(item.get("syn_pos") or [])

        clauses: list[str] = []
        if item["comp_reasons"]:
            c_txt = StatisticalFallbackProvider._compress_comp_reason(str(item["comp_reasons"][0]))
            if c_txt:
                clauses.append(c_txt)
        if m_delta > 0:
            if direct_enemy_opp and direct_enemy_status == "predicted":
                if matched_enemy_cnt <= 1:
                    clauses.append(f"edges likely {direct_enemy_opp} (+{m_delta:.1f}%)")
                else:
                    clauses.append(f"edges likely {direct_enemy_opp} & comp (+{m_delta:.1f}% avg)")
            elif direct_enemy_opp and matched_enemy_cnt <= 1:
                clauses.append(f"beats {direct_enemy_opp} (+{m_delta:.1f}% lane)")
            elif direct_enemy_opp:
                clauses.append(f"beats {direct_enemy_opp} & enemies (+{m_delta:.1f}% avg)")
            elif vs_pos and matched_enemy_cnt <= 1:
                first_opp = vs_pos[0].split("(")[0].lstrip("~").strip()
                clauses.append(f"beats {first_opp} (+{m_delta:.1f}%)")
            elif vs_pos:
                clauses.append(f"+{m_delta:.1f}% edge into enemy picks")
            else:
                clauses.append(f"+{m_delta:.1f}% edge vs enemy team")
        if item["synergy_delta"] > 0:
            if ally_lane_partner and is_bot_duo:
                clauses.append(f"strong duo with {ally_lane_partner}")
            elif syn_pos:
                first_ally = syn_pos[0].split("(")[0].strip()
                clauses.append(f"clean synergy with {first_ally}" if first_ally else "clean teamfight synergy")
            else:
                clauses.append("clean teamfight synergy")

        is_cold = bool(item.get("is_cold_form"))
        is_rusty = bool(item.get("is_rusty"))
        days_ago = item.get("days_since_played")
        s_note = str(item.get("style_note") or "").strip()
        s_score = float(item.get("style_score", 0.0) or 0.0)

        personal_clause = ""
        if not is_cold and item["personal_games"] >= 2 and item["personal_wr"] is not None and item["personal_wr"] >= 50.0:
            personal_clause = f"strong {item['personal_wr']:.0f}% personal WR"
        elif not is_cold and not is_rusty and item["mastery_pts"] >= 25_000:
            personal_clause = "proven mastery comfort"

        if s_note and s_score >= 2.0:
            clauses.append(s_note)
        if personal_clause and len(clauses) < 3:
            clauses.append(personal_clause)

        clauses = clauses[:3]
        if not clauses:
            rationale = f"Top meta option in {role} with reliable laning and clean teamfight impact."
        elif len(clauses) == 1:
            lead = clauses[0][:1].upper() + clauses[0][1:]
            if lead.lower().startswith(("beats ", "edges ", "fixes ", "adds ", "checks ", "counters ", "shreds ", "shuts ", "breaks ", "neutralizes ", "interrupts ", "locks ", "blocks ", "punishes ", "fits ", "matches ", "aligns ")):
                rationale = f"Strong meta pick that {clauses[0]}."
            else:
                rationale = f"{lead}."
        elif len(clauses) == 2:
            lead = clauses[0][:1].upper() + clauses[0][1:]
            connector = " and " if not clauses[1].startswith("+") else " with "
            rationale = f"{lead}{connector}{clauses[1]}."
        else:
            lead = clauses[0][:1].upper() + clauses[0][1:]
            rationale = f"{lead}, {clauses[1]}, and {clauses[2]}."

        item_fit_tags = item.get("fit_tags") or []
        style_clash_note = (
            f"Style clash: {s_note[:1].upper() + s_note[1:]}."
            if (s_note and s_score <= -1.8)
            else ""
        )
        if item["comp_penalty_warn"]:
            tradeoff = f"{item['comp_penalty_warn']}; only pick if teammates adjust damage profile."
        elif is_cold and item["personal_wr"] is not None:
            tradeoff = (
                f"Cold recent form ({item['personal_wr']}% WR over {item['personal_games']} games) "
                f"— consider a warmer meta alternative."
            )
        elif item["syn_neg"]:
            tradeoff = f"Suboptimal duo pairing ({item['syn_neg'][0]}); play around scaling spikes."
        elif "BLIND_RISK" in item_fit_tags:
            tradeoff = "Exposed to sharp lane counter-picks; manage wave states defensively and track jungle."
        elif style_clash_note:
            tradeoff = f"{style_clash_note[:-1]}; adapt pacing around your win condition."
        elif item.get("sylas_warn"):
            tradeoff = "Enemy Sylas gets high value stealing your ultimate; track his hijack cooldown in fights."
        elif "immobile" in item["traits"] and has_dive_or_assassin:
            tradeoff = "Immobile into enemy dive/assassins — position tightly around peel and track enemy engage cooldowns."
        elif "immobile" in item["traits"] and item.get("gank_warn"):
            tradeoff = "Immobile into heavy enemy gank pressure; respect early jungle timers and ward flanks."
        elif is_rusty and days_ago is not None:
            months = max(6, days_ago // 30)
            tradeoff = f"Haven't played this champion in {months}+ months — watch for mechanical rust."
        elif item.get("high_skill_novice"):
            tradeoff = "High mechanical skill floor with limited recent reps; focus on clean fundamentals."
        elif "scaling" in item["traits"]:
            tradeoff = "Slower early lane tempo; track jungle pathing until first item spike."
        elif "early" in item["traits"] or "assassin" in item["traits"]:
            tradeoff = "Demands proactive mid-game skirmish execution to convert early pressure."
        else:
            tradeoff = "Balanced lane/teamfight profile; tune defensive rune shard to primary lane threat."

        if style_clash_note and "Style clash:" not in tradeoff:
            tradeoff = f"{tradeoff.rstrip('.')} ({s_note})."

        return ChampionRecommendation(
            rank=rank,
            champion_name=item["name"],
            tag=item["tag"],
            confidence_score=StatisticalFallbackProvider._calibrate_confidence(
                item["score"],
                mode="pick",
                rank=rank,
                top_score=top_score,
            ),
            meta_win_rate=item["meta_wr"],
            win_rate_rank=item["wr_rank"],
            opgg_tier=item["tier"],
            matchup_delta=m_delta,
            personal_win_rate=item["personal_wr"],
            personal_games=item["personal_games"],
            mastery_points=item["mastery_pts"],
            rationale=rationale,
            synergy_notes=item["synergy_notes"][:3]
            or [f"Flexible fit alongside {', '.join(ally_champs[:3]) or 'current comp'}"],
            counter_notes=item["counter_notes"][:3]
            or [
                f"Solid spread vs guessed {direct_enemy_opp}"
                if direct_enemy_opp and direct_enemy_status == "predicted"
                else f"Solid matchup spread into {', '.join(enemy_champs[:3]) or 'blind draft'}"
            ],
            tradeoff=tradeoff,
        )

    def _recommend_picks(
        self,
        context: dict[str, Any],
        precomputed_scored: list[dict[str, Any]] | None = None,
    ) -> DraftRecommendationPayload:
        role = str(context.get("role", "MIDDLE") or "MIDDLE").upper()
        enemy_champs: list[str] = context.get("enemy_champions", [])
        ally_champs: list[str] = context.get("ally_champions", [])
        comp_needs: dict[str, Any] = context.get("team_comp_needs", {})
        lane_read: dict[str, Any] = context.get("lane_matchup_read", {})
        direct_enemy_opp = str(lane_read.get("enemy_lane_opponent", "") or "")
        direct_enemy_status = str(lane_read.get("enemy_lane_status", "") or "")
        predicted_opps: list[dict[str, Any]] = list(lane_read.get("predicted_lane_opponents") or [])

        needed_dmg = comp_needs.get("needed_damage_type", "")
        skew_severity = str(comp_needs.get("damage_skew_severity", "") or "")
        allies_pure_ad = int(comp_needs.get("pure_ad_count", int(comp_needs.get("ad_count", 0))))
        allies_pure_ap = int(comp_needs.get("pure_ap_count", int(comp_needs.get("ap_count", 0))))

        scored = precomputed_scored if precomputed_scored is not None else self.score_pick_candidates(context)

        # Hard comp-sanity filter for selection pool (avoids 4+ AP / 4+ AD floods when balanced options exist)
        selection_pool = self._critical_comp_selection_pool(scored, context)

        # Pure merit + tight archetype diversity (NO forced mastery guarantee — comfort picks must earn their spot!)
        chosen: list[dict[str, Any]] = []
        used_tags: set[str] = set()
        if selection_pool:
            first_item = dict(selection_pool[0])
            chosen.append(first_item)
            used_tags.add(first_item["tag"])

        remaining = selection_pool[1:]
        while len(chosen) < 4 and remaining:
            best_next = remaining[0]

            def _is_valid_diverse(c: dict[str, Any]) -> bool:
                if c["tag"] in used_tags:
                    return False
                gap = best_next["score"] - c["score"]
                if c["tag"] == "Comfort + Meta":
                    return (
                        gap <= 8.0
                        and not c.get("is_rusty")
                        and not c.get("is_cold_form")
                        and float(c.get("weighted_counter_pts", 0.0) or 0.0) > -2.5
                        and (
                            c["meta_wr"] >= 49.5
                            or (
                                int(c.get("personal_games", 0) or 0) >= 5
                                and float(c.get("personal_wr") or 0.0) >= 54.0
                                and c["meta_wr"] >= 48.0
                            )
                        )
                    )
                return gap <= 10.0 and c["meta_wr"] >= 50.0

            diverse_cand = next((c for c in remaining if _is_valid_diverse(c)), None)
            orig_item = diverse_cand or best_next
            pick_item = dict(orig_item)
            if pick_item["tag"] in used_tags:
                if pick_item["wr_rank"] in {1, 2, 3} and "Top Win Rate" not in used_tags and pick_item["comp_bonus"] >= 0:
                    pick_item["tag"] = "Top Win Rate"
                elif pick_item["synergy_delta"] >= 1.5 and "Team Synergy" not in used_tags:
                    pick_item["tag"] = "Team Synergy"
                elif (
                    float(pick_item.get("weighted_counter_pts", 0.0) or 0.0) >= 1.5
                    and float(pick_item.get("matchup_delta_mean", 0.0) or 0.0) > 0.0
                    and not pick_item.get("is_low_sample")
                    and "Hard Counter" not in used_tags
                ):
                    pick_item["tag"] = "Hard Counter"
                elif (
                    (pick_item.get("is_hot_streak") or pick_item.get("is_proven_main"))
                    and "Comfort + Meta" not in used_tags
                    and (
                        pick_item["meta_wr"] >= 50.0
                        or (
                            int(pick_item.get("personal_games", 0) or 0) >= 5
                            and pick_item.get("personal_wr") is not None
                            and float(pick_item["personal_wr"]) >= 54.0
                            and pick_item["meta_wr"] >= 48.0
                        )
                    )
                    and pick_item["comp_bonus"] >= -5.0
                ):
                    pick_item["tag"] = "Comfort + Meta"
                elif "Blind-Safe Flex" not in used_tags:
                    pick_item["tag"] = "Blind-Safe Flex"
            chosen.append(pick_item)
            used_tags.add(pick_item["tag"])
            remaining = [c for c in remaining if c is not orig_item]

        top_score = float(chosen[0]["score"]) if chosen else None
        recs = [
            self.build_pick_recommendation(item, rank=idx, context=context, top_score=top_score)
            for idx, item in enumerate(chosen[:4], start=1)
        ]

        if direct_enemy_opp and direct_enemy_status == "predicted":
            guess_list = "/".join(p["champion"] for p in predicted_opps[:2]) or direct_enemy_opp
            opp_summary = f"guessed enemy {role} ({guess_list})"
            if enemy_champs:
                opp_summary += f" + revealed enemies ({', '.join(enemy_champs)})"
        elif enemy_champs:
            opp_summary = f"enemy picks ({', '.join(enemy_champs)})"
        else:
            opp_summary = "unrevealed opponents"

        ally_part = f" and allied picks ({', '.join(ally_champs)})" if ally_champs else ""
        comp_headline = ""
        if needed_dmg == "AD" and (skew_severity == "critical" or allies_pure_ap >= 3):
            comp_headline = f" Prioritized AD physical DPS to fix {allies_pure_ap}-AP comp skew."
        elif needed_dmg == "AP" and (skew_severity == "critical" or allies_pure_ad >= 3):
            comp_headline = f" Prioritized AP/mixed magic threat to fix {allies_pure_ad}-AD comp skew."

        recs = self._pad_recommendations_to_min(
            recs,
            context=context,
            turn_type="pick",
            game_mode="draft",
        )
        return DraftRecommendationPayload(
            turn_type="pick",
            strategic_summary=(
                f"Holistic comp, counter, synergy, win-rate & personal-EV analysis for {role} evaluating {len(scored)} candidates "
                f"against {opp_summary}{ally_part}.{comp_headline}"
            ),
            team_comp_gap=context.get(
                "team_comp_gap", "Balanced damage profile and reliable engage."
            ),
            recommendations=recs,
        )

    @classmethod
    def score_aram_candidates(cls, context: dict[str, Any]) -> list[dict[str, Any]]:
        """Score available Howling Abyss ARAM / ARAM: Mayhem pool (current roll + shared bench)."""
        game_mode = context.get("game_mode", "aram")
        is_mayhem = game_mode == "aram_mayhem"

        meta_stats: list[dict[str, Any]] = context.get("lane_meta", [])
        unavailable: set[str] = {c.lower() for c in context.get("unavailable_champions", [])}
        pool_status_map: dict[str, str] = context.get("pool_status_map", {})
        ally_champs: list[str] = context.get("ally_champions", [])
        comp_needs: dict[str, Any] = context.get("team_comp_needs", {})
        enemy_comp: dict[str, Any] = context.get("enemy_comp_threats") or {}
        champ_traits: dict[str, dict[str, Any]] = context.get("champion_traits", {})
        recent_map: dict[str, dict[str, Any]] = {
            c["champion_name"].lower(): c for c in context.get("recent_champions", [])
        }
        mastery_map: dict[str, dict[str, Any]] = {
            c["champion_name"].lower(): c for c in context.get("masteries", [])
        }

        allies_ad = int(comp_needs.get("ad_count", 0) or 0)
        allies_pure_ad = int(comp_needs.get("pure_ad_count", allies_ad) or 0)
        allies_ap = int(comp_needs.get("ap_count", 0) or 0)
        allies_pure_ap = int(comp_needs.get("pure_ap_count", allies_ap) or 0)
        allies_tanks = int(comp_needs.get("tank_count", 0) or 0)
        allies_engage = int(comp_needs.get("engage_count", 0) or 0)
        allies_poke = int(comp_needs.get("poke_count", 0) or 0)
        allies_picked = int(comp_needs.get("picked_count", 0) or 0)
        needed_dmg = comp_needs.get("needed_damage_type", "")

        def _ally_trait_count(comp_key: str, trait_names: set[str]) -> int:
            if comp_key in comp_needs and comp_needs[comp_key] is not None:
                return int(comp_needs[comp_key] or 0)
            return sum(
                1
                for a in ally_champs
                if trait_names.intersection(champ_traits.get(a.lower(), {}).get("traits", []))
            )

        allies_waveclear = _ally_trait_count("waveclear_count", {"waveclear"})
        allies_healing = _ally_trait_count("healing_count", {"healing", "sustain"})
        allies_hard_cc = _ally_trait_count("hard_cc_count", {"hard_cc"})
        allies_assassins = _ally_trait_count("assassin_count", {"assassin"})

        enemy_threats = set(enemy_comp.get("threat_tags", []))
        enemy_tanks = int(enemy_comp.get("tank_count", 0) or 0)
        enemy_healing = int(enemy_comp.get("healing_count", 0) or 0)
        has_enemy_multi_tank = "Multi-Tank" in enemy_threats or enemy_tanks >= 2
        has_enemy_sustain = "Heavy Sustain/Healing" in enemy_threats or enemy_healing >= 2

        has_ally_hypercarry = any(
            {"hypercarry", "marksman"}.intersection(champ_traits.get(a.lower(), {}).get("traits", []))
            for a in ally_champs
        )

        now_ms = int(time.time() * 1000)
        scored: list[dict[str, Any]] = []
        for stat in meta_stats:
            name = stat["champion_name"]
            low = name.lower()
            if low in unavailable:
                continue

            pool_status = pool_status_map.get(low, "bench")
            meta_wr = float(stat.get("win_rate", 50.0))
            wr_rank = int(stat.get("win_rate_rank", 0) or 0)
            tier = int(stat.get("tier", 3) or 3)
            traits_info = champ_traits.get(low, {})
            dmg = traits_info.get("damage_type", "")
            traits = set(traits_info.get("traits", []))

            rec = recent_map.get(low)
            mast = mastery_map.get(low)
            personal_wr = float(rec["win_rate"]) if rec else None
            personal_games = int(rec["games"]) if rec else 0
            personal_kda = float(rec.get("kda", 0.0) or 0.0) if rec else 0.0
            recent_streak = str(rec.get("recent_streak", "") or "") if rec else ""
            trend_delta_aram = float(rec.get("trend_delta", 0.0) or 0.0) if rec else 0.0
            recent_games_aram = int(rec.get("recent_games", 0) or 0) if rec else 0
            mastery_pts = int(mast["mastery_points"]) if mast else 0
            mastery_level = int(mast.get("mastery_level", 0) or 0) if mast else 0
            last_play_time = int(mast.get("last_play_time", 0) or 0) if mast else 0

            # 1. OP.GG ARAM Win Rate (primary baseline)
            wr_score = (meta_wr - 49.0) * 7.8 + (4 - tier) * 0.4

            # 2. 5v5 Howling Abyss Comp Balance (huge impact on single-lane teamfights!)
            comp_bonus = 0.0
            synergy_notes: list[str] = []
            bridge_notes: list[str] = []
            fit_tags: list[str] = []

            def _add_aram_tag(tag_name: str) -> None:
                if tag_name not in fit_tags:
                    fit_tags.append(tag_name)

            if needed_dmg == "AD" or allies_pure_ap >= 3:
                if dmg == "AD":
                    comp_bonus += 15.0 if allies_pure_ap >= 3 else 10.5
                    _add_aram_tag("FIX_AD")
                    synergy_notes.append("Fixes heavy-AP skew with crucial AD physical DPS")
                elif dmg == "MIXED":
                    comp_bonus += 9.5
                    _add_aram_tag("FIX_AD")
                    synergy_notes.append("Fixes heavy-AP skew with mixed AD/DPS threat")
                elif dmg == "AP" and allies_pure_ap >= 3:
                    comp_bonus -= 18.0
                    _add_aram_tag("WARN_4AP")
                    bridge_notes.append("Comp risk: stacks 4+ AP — enemies easily stack MR")
            elif needed_dmg == "AP" or allies_pure_ad >= 3:
                if dmg == "AP":
                    comp_bonus += 15.0 if allies_pure_ad >= 3 else 10.5
                    _add_aram_tag("FIX_AP")
                    synergy_notes.append("Fixes heavy-AD skew with essential AP magic damage")
                elif dmg == "MIXED":
                    comp_bonus += 8.0
                    _add_aram_tag("FIX_AP")
                    synergy_notes.append("Adds mixed magic threat against enemy armor")
                elif dmg == "AD" and allies_pure_ad >= 3:
                    comp_bonus -= 18.0
                    _add_aram_tag("WARN_4AD")
                    bridge_notes.append("Comp risk: stacks 4+ AD — enemies easily stack armor")

            if allies_picked >= 2 and allies_tanks == 0 and traits.intersection({"tank", "frontline"}):
                comp_bonus += 10.5
                _add_aram_tag("FRONTLINE")
                synergy_notes.append("Anchors frontline your squishy ARAM squad lacks")
            if allies_picked >= 2 and allies_engage == 0 and "engage" in traits:
                comp_bonus += 7.0
                _add_aram_tag("ENGAGE")
                synergy_notes.append("Adds reliable 5v5 engage down the bridge")
            if allies_picked >= 2 and allies_waveclear == 0 and "waveclear" in traits:
                comp_bonus += 5.5
                _add_aram_tag("WAVECLEAR")
                synergy_notes.append("Adds vital ARAM waveclear to stall sieges")
            if allies_picked >= 2 and allies_healing == 0 and traits.intersection({"sustain", "healing", "enchanter"}):
                comp_bonus += 4.0
                _add_aram_tag("SUSTAIN")
                synergy_notes.append("Adds team sustain/healing across drawn-out bridge pokes")
            if allies_picked >= 2 and allies_hard_cc == 0 and "hard_cc" in traits:
                comp_bonus += 6.0
                _add_aram_tag("HARD_CC")
                synergy_notes.append("Provides reliable hard CC missing from your ARAM comp")
            if has_enemy_multi_tank and traits.intersection({"anti_tank", "hypercarry"}):
                comp_bonus += 6.0 if "anti_tank" in traits else 4.0
                _add_aram_tag("ANTI_TANK")
                bridge_notes.append("Shreds enemy multi-tank frontline in 5v5 bridge fights")
            if has_enemy_sustain and ("anti_heal" in traits or low in _ANTI_HEAL_DPS_CHAMPS):
                comp_bonus += 5.0
                _add_aram_tag("ANTI_HEAL")
                bridge_notes.append("Applies Grievous Wounds/anti-heal pressure vs enemy sustain")
            if allies_picked >= 1 and allies_poke == 0 and traits.intersection({"poke", "artillery", "siege"}):
                comp_bonus += 4.5
                bridge_notes.append("Adds long-range poke & waveclear pressure")
            if allies_picked >= 3 and allies_poke >= 3 and traits.intersection({"poke", "artillery", "siege"}):
                comp_bonus -= 3.5
                bridge_notes.append("Comp risk: 4+ poke champs struggle once enemies close distance")
            elif allies_picked >= 3 and allies_assassins >= 3 and "assassin" in traits:
                comp_bonus -= 3.5
                bridge_notes.append("Comp risk: 4+ assassins lack frontline/DPS in 5v5 teamfights")
            if has_ally_hypercarry and traits.intersection({"enchanter", "peel"}):
                comp_bonus += 6.5
                synergy_notes.append("Amplifies & peels your allied hypercarry in 5v5 fights")
            if traits.intersection({"hypercarry", "marksman"}) and allies_tanks >= 1:
                comp_bonus += 4.5
                synergy_notes.append("Free-hits safely behind your allied frontline")
            if allies_picked >= 1 and traits.intersection({"assassin"}) and allies_tanks == 0 and allies_engage == 0:
                comp_bonus -= 4.5
                bridge_notes.append("Harder to find clean flanks without allied frontline engage")

            # 3. ARAM: Mayhem Augment Synergy Ceiling (strictly tier/effect only — zero augment win rates!)
            raw_augments: list[dict[str, Any]] = stat.get("top_augments", []) or []
            rec_augments: list[AramAugmentRecommendation] = []
            mayhem_bonus = 0.0
            if is_mayhem and raw_augments:
                tier_to_grade = {0: "S+", 1: "S", 2: "A", 3: "B", 4: "C", 5: "D"}
                for aug in raw_augments[:4]:
                    raw_t = aug.get("tier")
                    a_tier = int(raw_t) if raw_t is not None else 2
                    grade = tier_to_grade.get(max(0, min(5, a_tier)), "B")
                    rec_augments.append(
                        AramAugmentRecommendation(
                            id=int(aug.get("id", 0) or 0),
                            name=str(aug.get("name", "")),
                            rarity=str(aug.get("rarity", "") or ""),
                            tier=a_tier,
                            grade=grade,
                            description=str(aug.get("description", "")),
                        )
                    )
                s_plus_count = sum(1 for a in rec_augments if a.grade == "S+")
                s_count = sum(1 for a in rec_augments if a.grade == "S")
                mayhem_bonus = min(6.5, s_plus_count * 2.5 + s_count * 1.4)
                # Gate melee Mayhem durability bonus on real high-tier (S+/S) live augments
                has_real_strong_aug = any(a.name.strip() and a.tier <= 1 for a in rec_augments)
                if has_real_strong_aug and traits.intersection({"tank", "frontline", "bruiser", "juggernaut"}):
                    mayhem_bonus += 2.0
                top_aug_names = ", ".join(a.name for a in rec_augments[:3] if a.name)
                if top_aug_names:
                    bridge_notes.append(f"Top Mayhem augments to hunt: {top_aug_names}")

            # 4. Personal Readiness (Empirical Bayes WR edge, recency decay, KDA/streak; role-agnostic for ARAM)
            has_real_riot_profile = bool(context.get("has_real_riot_profile", False))
            has_real_masteries: bool | None = (
                bool(context["has_real_masteries"])
                if "has_real_masteries" in context and context["has_real_masteries"] is not None
                else None
            )
            readiness = cls.compute_personal_readiness(
                mastery_pts=mastery_pts,
                mastery_level=mastery_level,
                last_play_time_ms=last_play_time,
                personal_games=personal_games,
                personal_wr=personal_wr,
                personal_kda=personal_kda,
                recent_streak=recent_streak,
                trend_delta=trend_delta_aram,
                recent_games=recent_games_aram,
                target_role="ARAM",
                meta_wr=meta_wr,
                traits=traits,
                has_real_riot_profile=has_real_riot_profile,
                has_real_masteries=has_real_masteries,
                comp_bonus=comp_bonus,
                fit_tags=fit_tags,
                ignore_role_mismatch=True,
                now_ms=now_ms,
            )
            comfort_score = max(-4.5, min(6.5, float(readiness["comfort_score"]) * 0.8))
            is_rusty = bool(readiness["is_rusty"])
            is_cold_form = bool(readiness["is_cold_form"])
            is_hot_streak = bool(readiness["is_hot_streak"])
            is_proven_main = bool(readiness["is_proven_main"])
            days_since_played = readiness["days_since_played"]
            high_skill_novice = bool(readiness["high_skill_novice"])
            if is_cold_form:
                _add_aram_tag("COLD_FORM")
            elif is_hot_streak:
                _add_aram_tag("COMFORT_HOT")
            elif is_proven_main:
                _add_aram_tag("MASTERY_COMFORT")
            elif is_rusty:
                _add_aram_tag("RUSTY_MASTERY")

            # Penalize trade_target slightly so real current + bench picks always rank first
            pool_priority = -8.0 if pool_status == "trade_target" else 0.0

            total = 52.0 + wr_score + comp_bonus + mayhem_bonus + comfort_score + pool_priority

            action_prefix = (
                "Keep Current"
                if pool_status == "current"
                else ("Swap from Bench" if pool_status == "bench" else "Trade Target")
            )
            if comp_bonus >= 9.0:
                tag = f"{action_prefix} · Comp Fix"
            elif is_mayhem and mayhem_bonus >= 4.5:
                tag = f"{action_prefix} · Mayhem High-Roll"
            elif meta_wr >= 52.8:
                tag = f"{action_prefix} · Top ARAM WR"
            elif traits.intersection({"tank", "frontline", "engage"}):
                tag = f"{action_prefix} · Frontline"
            elif comfort_score >= 3.2 and not is_rusty and not is_cold_form:
                tag = f"{action_prefix} · Comfort Fit"
            else:
                tag = f"{action_prefix} · Bridge Fit"

            scored.append(
                {
                    "name": name,
                    "pool_status": pool_status,
                    "tag": tag,
                    "score": total,
                    "meta_wr": meta_wr,
                    "wr_rank": wr_rank,
                    "tier": tier,
                    "comp_bonus": round(comp_bonus, 1),
                    "fit_tags": prioritize_fit_tags(fit_tags)[:3],
                    "personal_wr": personal_wr,
                    "personal_games": personal_games,
                    "mastery_pts": mastery_pts,
                    "is_rusty": is_rusty,
                    "is_cold_form": is_cold_form,
                    "is_hot_streak": is_hot_streak,
                    "is_proven_main": is_proven_main,
                    "days_since_played": days_since_played,
                    "high_skill_novice": high_skill_novice,
                    "my_tag": str(readiness["prompt_tag"]),
                    "synergy_notes": synergy_notes,
                    "bridge_notes": bridge_notes,
                    "recommended_augments": rec_augments,
                    "traits": traits,
                }
            )

        scored.sort(key=lambda x: (x["score"], x["meta_wr"]), reverse=True)
        return scored

    def _recommend_aram_picks(self, context: dict[str, Any]) -> DraftRecommendationPayload:
        """Build ranked Howling Abyss ARAM / ARAM: Mayhem recommendation cards from score_aram_candidates."""
        game_mode = context.get("game_mode", "aram")
        is_mayhem = game_mode == "aram_mayhem"
        mode_label = "ARAM: Mayhem" if is_mayhem else "ARAM"
        current_champ = str(context.get("current_champion", "") or "")
        ally_champs: list[str] = context.get("ally_champions", [])
        bench_champs: list[str] = context.get("bench_champions", [])

        scored = self.score_aram_candidates(context)
        top_score = float(scored[0]["score"]) if scored else None
        current_entry = next(
            (it for it in scored if current_champ and it["name"].lower() == current_champ.lower()),
            None,
        )

        recs: list[ChampionRecommendation] = []
        for idx, item in enumerate(scored[:5], start=1):
            action_verb = (
                "Keep"
                if item["pool_status"] == "current"
                else ("Swap from bench to" if item["pool_status"] == "bench" else "Consider trading for")
            )
            parts = [f"{item['meta_wr']:.1f}% OP.GG ARAM WR"]
            if item["synergy_notes"]:
                parts.append(item["synergy_notes"][0].lower())
            if is_mayhem and item["recommended_augments"]:
                parts.append(
                    f"high-rolls with {', '.join(a.name for a in item['recommended_augments'][:2])}"
                )
            if not item.get("is_cold_form") and item["personal_games"] >= 2 and item["personal_wr"] is not None:
                if item["mastery_pts"] >= 15_000 and not item.get("is_rusty"):
                    parts.append(
                        f"your comfort ({item['personal_wr']}% WR in {item['personal_games']}g, {item['mastery_pts']:,} mastery)"
                    )
                else:
                    parts.append(
                        f"your recent form ({item['personal_wr']}% WR in {item['personal_games']}g)"
                    )
            elif not item.get("is_cold_form") and not item.get("is_rusty") and item["mastery_pts"] >= 15_000:
                parts.append(f"{item['mastery_pts']:,} mastery comfort")

            if item.get("is_cold_form"):
                base_tradeoff = (
                    f"Cold recent form ({item['personal_wr']}% WR in {item['personal_games']}g)"
                    " — rely on teammates or swap if a stronger bridge option is open."
                    if item.get("personal_wr") is not None and item.get("personal_games")
                    else "Cold recent form — rely on teammates or swap if a stronger bridge option is open."
                )
            elif item.get("is_rusty"):
                days_ago = item.get("days_since_played")
                if days_ago is not None:
                    months = max(6, int(days_ago) // 30)
                    base_tradeoff = f"Haven't played this champion in {months}+ months — watch for mechanical rust."
                else:
                    base_tradeoff = "Rusty high-mastery pick — watch for mechanical rust early."
            elif is_mayhem:
                base_tradeoff = (
                    "Relies on strong Augment rolls at start and levels 7/11/15 (runes & Exhaust disabled in Mayhem)."
                )
            elif item["traits"].intersection({"tank", "frontline", "engage"}):
                base_tradeoff = (
                    "Melee engage takes poke early — wait for Snowball/level-6 spikes before hard committing."
                )
            else:
                base_tradeoff = (
                    "Squishy into heavy dive; position behind frontline and track enemy Snowball marks."
                )
            if (
                item["pool_status"] == "bench"
                and current_entry is not None
                and item["name"].lower() != current_champ.lower()
            ):
                swap_delta = round(float(item["score"]) - float(current_entry["score"]), 1)
                tradeoff = f"{swap_delta:+.1f} vs keeping {current_champ}. {base_tradeoff}"
            else:
                tradeoff = base_tradeoff

            recs.append(
                ChampionRecommendation(
                    rank=idx,
                    champion_name=item["name"],
                    tag=item["tag"],
                    pool_status=item["pool_status"],
                    confidence_score=self._calibrate_confidence(
                        item["score"],
                        mode="aram",
                        rank=idx,
                        top_score=top_score,
                    ),
                    meta_win_rate=item["meta_wr"],
                    win_rate_rank=item["wr_rank"],
                    opgg_tier=item["tier"],
                    matchup_delta=round(item["comp_bonus"] * 0.4, 1),
                    personal_win_rate=item["personal_wr"],
                    personal_games=item["personal_games"],
                    mastery_points=item["mastery_pts"],
                    rationale=f"{action_verb} {item['name']}: " + "; ".join(parts) + ".",
                    synergy_notes=item["synergy_notes"][:3]
                    or [f"Fits 5v5 bridge alongside {', '.join(ally_champs[:4]) or 'your squad'}"],
                    counter_notes=item["bridge_notes"][:3]
                    or [f"Strong 5v5 Howling Abyss impact ({item['meta_wr']:.1f}% OP.GG WR)"],
                    recommended_augments=item["recommended_augments"],
                    tradeoff=tradeoff,
                )
            )

        best_opt = recs[0] if recs else None
        headline_call = ""
        if best_opt:
            if best_opt.pool_status == "current":
                headline_call = f"Recommendation: KEEP {best_opt.champion_name} (top fit in your pool)."
            elif best_opt.pool_status == "bench":
                headline_call = (
                    f"Recommendation: SWAP from {current_champ or 'current roll'} to Bench {best_opt.champion_name}!"
                )

        recs = self._pad_recommendations_to_min(
            recs,
            context=context,
            turn_type="pick",
            game_mode=game_mode,
        )
        return DraftRecommendationPayload(
            turn_type="pick",
            strategic_summary=(
                f"{mode_label} pool evaluation across {len(scored)} available picks "
                f"(Current: {current_champ or '—'}, Bench: {len(bench_champs)} champs, "
                f"Allies: {', '.join(ally_champs) or 'none'}). {headline_call}".strip()
            ),
            team_comp_gap=context.get(
                "team_comp_gap", "Balance frontline, AD/AP mix, and 5v5 teamfight reach."
            ),
            recommendations=recs[:4] if len(recs) >= 4 else recs,
        )
