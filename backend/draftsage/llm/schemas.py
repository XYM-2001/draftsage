"""Strict Pydantic schemas for DraftSage AI Ban/Pick recommendations and failover telemetry."""

from __future__ import annotations

import time
from typing import Any, Literal

from pydantic import BaseModel, Field


class AramAugmentRecommendation(BaseModel):
    """Riot-compliant ARAM: Mayhem augment highlight (tier & synergy only; never displays augment win rates)."""

    id: int = 0
    name: str
    tier: int = 3
    grade: str = "S"  # "Prismatic/S+" | "S" | "A"
    description: str = ""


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


class TokenUsage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    total_tokens: int = 0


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
    soft_token_budget: int = 0
    requests_served: int = 0
    cooldown_remaining_seconds: int = 0
    quota_note: str = ""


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
