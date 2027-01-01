"""Strict Pydantic schemas for DraftSage AI Ban/Pick recommendations and failover telemetry."""

from __future__ import annotations

import re
import time
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from draftsage.compliance.policy import _FORBIDDEN_OUTPUT_PATTERNS

_WIN_RATE_RE = re.compile(r"\bwin\s*rate\b", re.I)


class AramAugmentRecommendation(BaseModel):
    """Riot-compliant ARAM: Mayhem augment highlight (tier & synergy only; never displays augment win rates)."""

    id: int = 0
    name: str
    rarity: str = ""
    tier: int = 3
    grade: str = "S"  # "Prismatic/S+" | "S" | "A"
    description: str = ""

    @field_validator("description", mode="before")
    @classmethod
    def _scrub_description(cls, value: Any) -> str:
        if not value:
            return ""
        text = str(value)
        cleaned = _WIN_RATE_RE.sub("strength", text) if "win" in text.lower() else text
        low = cleaned.lower()
        if any(tok in low for tok in ("win", "mmr", "elo", "timer")):
            for rule_id, pattern in _FORBIDDEN_OUTPUT_PATTERNS:
                if pattern.search(cleaned):
                    cleaned = pattern.sub(
                        "strength" if rule_id == "arena_augment_winrate" else "",
                        cleaned,
                    )
        if cleaned != text:
            cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
        return cleaned


class ChampionRecommendation(BaseModel):
    rank: int = Field(ge=1, le=5, description="Priority rank (1 = highest fit).")
    champion_name: str = Field(description="Exact League of Legends champion name.")
    champion_key: str = Field(default="", description="Data Dragon asset key.")
    icon_url: str = Field(default="", description="Data Dragon square portrait URL.")
    tag: str = Field(
        description="Strategic archetype, e.g. 'Comfort + Meta', 'Hard Counter', 'Team Synergy', 'Blind-Safe Flex', or 'Pool Protector Ban'."
    )
    pool_status: str = Field(
        default="",
        description="In ARAM / ARAM: Mayhem: 'current' (keep), 'bench' (swap from bench), or '' in draft.",
    )
    confidence_score: int = Field(ge=0, le=100, description="Composite tactical fit score (0-100).")
    meta_win_rate: float = Field(default=50.0, description="Recent OP.GG role or mode win rate (%).")
    win_rate_rank: int = Field(
        default=0, description="OP.GG win-rate rank in this role/mode (#1 = highest win rate)."
    )
    opgg_tier: int = Field(
        default=0, description="OP.GG tier label (secondary reference; win rate is prioritized)."
    )
    matchup_delta: float = Field(
        default=0.0, description="Win rate delta vs known/predicted lane & enemy picks (%)."
    )
    personal_win_rate: float | None = Field(
        default=None, description="User's recent personal win rate on this champion (%)."
    )
    personal_games: int = Field(default=0, description="User's recent match count on this champion.")
    mastery_points: int = Field(default=0, description="User's Riot Champion Mastery points.")
    rationale: str = Field(
        description="Concise 1-2 sentence tactical explanation grounded in counters, synergy, mastery, and OP.GG win-rate stats."
    )
    synergy_notes: list[str] = Field(
        default_factory=list, description="Key ally synergies or team-comp fits across all allies."
    )
    counter_notes: list[str] = Field(
        default_factory=list, description="Key enemy counters or threat answers across all enemies."
    )
    recommended_augments: list[AramAugmentRecommendation] = Field(
        default_factory=list,
        description="Top OP.GG ARAM: Mayhem augments to target for this champion (tier/effect only; no augment win rates).",
    )
    damage_type: str = Field(
        default="", description="Champion primary damage profile: 'AD', 'AP', 'MIXED', or 'UTILITY'."
    )
    signal_badges: list[str] = Field(
        default_factory=list,
        description="Compact holistic 5-pillar badges (e.g. 'AD Balance', 'Bot+Sup Duo', '2v2 Counter', 'Anti-Tank').",
    )
    tradeoff: str = Field(
        default="",
        description="Explicit risk or tradeoff so the player can weigh multiple options freely.",
    )


class DraftRecommendationPayload(BaseModel):
    """Structured JSON output contract enforced across all LLM providers."""

    turn_type: Literal["ban", "pick"] = Field(description="Whether this advice is for BAN or PICK.")
    strategic_summary: str = Field(
        description="High-level 2-sentence read of the current draft or ARAM state."
    )
    team_comp_gap: str = Field(
        description="What the allied composition currently lacks and what enemy threats need answering."
    )
    recommendations: list[ChampionRecommendation] = Field(
        min_length=3,
        max_length=5,
        description="3 to 5 distinct, diverse champion options (never dictate a single mandatory choice).",
    )


class CompactChampionRecommendation(BaseModel):
    """Minimal LLM output item (deterministic OP.GG/DDragon/Riot stats are hydrated locally)."""

    rank: int = Field(ge=1, le=5)
    champion_name: str
    tag: str
    confidence_score: int = Field(ge=0, le=100)
    rationale: str
    synergy_notes: list[str] = Field(default_factory=list, max_length=3)
    counter_notes: list[str] = Field(default_factory=list, max_length=3)
    tradeoff: str = ""

    def to_full(self) -> ChampionRecommendation:
        return ChampionRecommendation(
            rank=self.rank,
            champion_name=self.champion_name,
            tag=self.tag,
            confidence_score=self.confidence_score,
            rationale=self.rationale,
            synergy_notes=self.synergy_notes[:3],
            counter_notes=self.counter_notes[:3],
            tradeoff=self.tradeoff,
        )


class CompactLLMRecommendationPayload(BaseModel):
    """Token-optimized JSON contract sent to remote LLM providers (~75% smaller schema & ~55% fewer output tokens)."""

    turn_type: Literal["ban", "pick"]
    strategic_summary: str
    team_comp_gap: str
    recommendations: list[CompactChampionRecommendation] = Field(min_length=3, max_length=5)

    def to_full_payload(self) -> DraftRecommendationPayload:
        return DraftRecommendationPayload(
            turn_type=self.turn_type,
            strategic_summary=self.strategic_summary,
            team_comp_gap=self.team_comp_gap,
            recommendations=[r.to_full() for r in self.recommendations],
        )


class FastChampionRecommendation(BaseModel):
    """Ultra-lean LLM output item for low-latency structured generation."""

    c: str = Field(min_length=1)
    tag: str
    sc: int = Field(ge=0, le=100)
    why: str
    risk: str = ""


class FastLLMRecommendationPayload(BaseModel):
    """Fastest JSON contract sent to remote LLM providers (< 600 char schema, minimal output tokens)."""

    summary: str
    gap: str
    picks: list[FastChampionRecommendation] = Field(min_length=3, max_length=4)

    def to_full_payload(
        self, turn_type: Literal["ban", "pick"] = "pick"
    ) -> DraftRecommendationPayload:
        return DraftRecommendationPayload(
            turn_type=turn_type,
            strategic_summary=self.summary,
            team_comp_gap=self.gap,
            recommendations=[
                ChampionRecommendation(
                    rank=i + 1,
                    champion_name=p.c,
                    tag=p.tag,
                    confidence_score=p.sc,
                    rationale=p.why,
                    synergy_notes=[],
                    counter_notes=[],
                    tradeoff=p.risk,
                )
                for i, p in enumerate(self.picks)
            ],
        )


def _strip_schema_titles(obj: Any) -> Any:
    """Recursively strip verbose Pydantic `title` / `description` noise from JSON schema."""
    if isinstance(obj, dict):
        return {
            k: _strip_schema_titles(v)
            for k, v in obj.items()
            if k not in {"title", "description"}
        }
    if isinstance(obj, list):
        return [_strip_schema_titles(x) for x in obj]
    return obj


_COMPACT_SCHEMA_CACHE: dict[str, Any] | None = None


def compact_llm_json_schema() -> dict[str, Any]:
    """Return cached minimal JSON schema for LLM structured outputs."""
    global _COMPACT_SCHEMA_CACHE
    if _COMPACT_SCHEMA_CACHE is None:
        _COMPACT_SCHEMA_CACHE = _strip_schema_titles(
            FastLLMRecommendationPayload.model_json_schema()
        )
    return _COMPACT_SCHEMA_CACHE


def parse_llm_recommendation_payload(
    raw: Any,
    turn_type: Literal["ban", "pick"] = "pick",
) -> DraftRecommendationPayload:
    """Validate Fast, Compact, or full DraftRecommendationPayload transparently."""
    if isinstance(raw, DraftRecommendationPayload):
        return raw
    if isinstance(raw, FastLLMRecommendationPayload):
        return raw.to_full_payload(turn_type=turn_type)
    if isinstance(raw, CompactLLMRecommendationPayload):
        return raw.to_full_payload()
    if isinstance(raw, str):
        try:
            return FastLLMRecommendationPayload.model_validate_json(raw).to_full_payload(
                turn_type=turn_type
            )
        except Exception:
            try:
                return CompactLLMRecommendationPayload.model_validate_json(raw).to_full_payload()
            except Exception:
                return DraftRecommendationPayload.model_validate_json(raw)
    try:
        return FastLLMRecommendationPayload.model_validate(raw).to_full_payload(
            turn_type=turn_type
        )
    except Exception:
        try:
            return CompactLLMRecommendationPayload.model_validate(raw).to_full_payload()
        except Exception:
            return DraftRecommendationPayload.model_validate(raw)


class TokenUsage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    total_tokens: int = 0
    cached: bool = False


class FailoverEvent(BaseModel):
    timestamp: float = Field(default_factory=time.time)
    from_provider: str
    to_provider: str
    reason: str
    detail: str


class ProviderHealth(BaseModel):
    provider_id: str
    display_name: str
    enabled: bool
    model: str
    status: Literal["ready", "active", "exhausted", "unavailable", "disabled"]
    reason: str = ""
    session_tokens_used: int = 0
    session_tokens_saved: int = 0
    cache_hits: int = 0
    soft_token_budget: int = 0
    requests_served: int = 0
    cooldown_remaining_seconds: int = 0
    quota_note: str = ""
    daily_requests_used: int = 0
    daily_tokens_used: int = 0
    monthly_tokens_used: int = 0
    monthly_usd_used: float = 0.0
    daily_request_cap: int = 0
    monthly_usd_cap: float = 0.0
    budget_blocked_reason: str = ""
    relay_configured: bool = False


class DraftRecommendationResponse(DraftRecommendationPayload):
    """Full API/WebSocket payload enriched with provider telemetry, full-board coverage, and compliance status."""

    role: str = "MIDDLE"
    game_mode: str = "draft"  # "draft" | "aram" | "aram_mayhem"
    provider_used: str = ""
    model_used: str = ""
    usage: TokenUsage = Field(default_factory=TokenUsage)
    failover_events: list[FailoverEvent] = Field(default_factory=list)
    data_sources: dict[str, str] = Field(default_factory=dict)
    opgg_ranking_priority: str = "win_rate"
    evaluated_candidates_count: int = 0
    board_picks_considered: dict[str, list[str]] = Field(default_factory=dict)
    lane_matchup_read: dict[str, Any] = Field(default_factory=dict)
    compliance_verified: bool = True
    compliance_notes: list[str] = Field(default_factory=list)
    latency_ms: int = 0
    generated_at: float = Field(default_factory=time.time)
    auto_pushed: bool = False
    is_preliminary: bool = False
