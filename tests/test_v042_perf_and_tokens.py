"""Regression and benchmark tests for v0.4.2 performance and AI agent token optimization."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from draftsage.agent.draft_agent import (
    ARAM_SYSTEM_INSTRUCTION,
    DRAFT_SYSTEM_INSTRUCTION,
    DraftAdvisorAgent,
)
from draftsage.api.app import create_app
from draftsage.config import AppConfig, SecretStore
from draftsage.llm.providers.base import LLMCallResult, LLMProvider
from draftsage.llm.router import LLMRouter
from draftsage.llm.schemas import (
    CompactChampionRecommendation,
    CompactLLMRecommendationPayload,
    DraftRecommendationPayload,
    TokenUsage,
    compact_llm_json_schema,
    parse_llm_recommendation_payload,
)
from draftsage.services.cache import SqliteCache
from draftsage.services.ddragon import DataDragonService
from draftsage.services.draft_simulator import DraftSimulator
from draftsage.services.mayhem_advisor import evaluate_augment_offer
from draftsage.services.opgg_mcp import OpggMcpClient
from draftsage.services.riot_api import build_demo_player_profile


class _SlowCompactMockProvider(LLMProvider):
    """Simulates a remote LLM returning the lean CompactLLMRecommendationPayload."""

    provider_id = "gemini_api"
    display_name = "Compact Mock Gemini"

    def __init__(self, delay: float = 0.04, tokens_per_call: int = 950) -> None:
        self.delay = delay
        self.tokens_per_call = tokens_per_call
        self.calls = 0
        self.last_prompt = ""

    async def check_availability(self) -> tuple[bool, str]:
        return (True, "Ready")

    async def generate_recommendations(
        self,
        system_instruction: str,
        user_prompt: str,
        context: dict[str, Any],
    ) -> LLMCallResult:
        self.calls += 1
        self.last_prompt = user_prompt
        if self.delay > 0:
            await asyncio.sleep(self.delay)
        compact = CompactLLMRecommendationPayload(
            turn_type="pick",
            strategic_summary="Enemy Sylas/Lee Sin dive comp rewards anti-dash AP control.",
            team_comp_gap="Need AP burst and counter-engage.",
            recommendations=[
                CompactChampionRecommendation(
                    rank=1,
                    champion_name="Galio",
                    tag="Hard Counter",
                    confidence_score=92,
                    rationale="Counters Sylas skirmishes and pairs with Jarvan IV engage.",
                    synergy_notes=["Jarvan IV R combo"],
                    counter_notes=["Taunts Sylas & Lee Sin dive"],
                    tradeoff="Lower late-game single-target DPS.",
                ),
                CompactChampionRecommendation(
                    rank=2,
                    champion_name="Vex",
                    tag="Anti-Dive Counter",
                    confidence_score=89,
                    rationale="Fear passive punishes Sylas and Lee Sin dashes.",
                    synergy_notes=["Follows Ornn knockups"],
                    counter_notes=["Stops mobile skirmishers"],
                    tradeoff="Vulnerable when passive is down.",
                ),
                CompactChampionRecommendation(
                    rank=3,
                    champion_name="Ahri",
                    tag="Comfort + Meta",
                    confidence_score=86,
                    rationale="Safe mobility and pick potential across mid/river.",
                    synergy_notes=["Skirmish follow-up"],
                    counter_notes=["Kites melee engage"],
                    tradeoff="Requires landing Charm in fights.",
                ),
            ],
        )
        return LLMCallResult(
            payload=compact.to_full_payload(),
            provider_id=self.provider_id,
            model_used="gemini-4-hydrogen",
            usage=TokenUsage(
                input_tokens=650,
                output_tokens=300,
                total_tokens=self.tokens_per_call,
            ),
        )


def test_compact_llm_schema_is_dramatically_smaller_and_backwards_compatible():
    full_str = json.dumps(DraftRecommendationPayload.model_json_schema(), separators=(",", ":"))
    compact_str = json.dumps(compact_llm_json_schema(), separators=(",", ":"))

    # At least 70% smaller wire schema sent to remote LLMs
    assert len(compact_str) < len(full_str) * 0.30
    assert len(compact_str) < 1200

    # Parser accepts lean compact JSON cleanly and expands to full DraftRecommendationPayload
    lean_json = json.dumps(
        {
            "turn_type": "pick",
            "strategic_summary": "Counter dive with AP control.",
            "team_comp_gap": "Needs AP damage.",
            "recommendations": [
                {"rank": 1, "champion_name": "Galio", "tag": "Counter", "confidence_score": 91, "rationale": "Beats Sylas.", "tradeoff": "Lower DPS."},
                {"rank": 2, "champion_name": "Vex", "tag": "Counter", "confidence_score": 88, "rationale": "Punishes dashes.", "tradeoff": "Cooldown dependent."},
                {"rank": 3, "champion_name": "Ahri", "tag": "Safe", "confidence_score": 85, "rationale": "High mobility.", "tradeoff": "Skillshot reliant."},
            ],
        }
    )
    expanded = parse_llm_recommendation_payload(lean_json)
    assert isinstance(expanded, DraftRecommendationPayload)
    assert len(expanded.recommendations) == 3
    assert expanded.recommendations[0].champion_name == "Galio"
    # Deterministic fields default cleanly for local hydration
    assert expanded.recommendations[0].meta_win_rate == 50.0
    assert expanded.recommendations[0].win_rate_rank == 0


@pytest.mark.asyncio
async def test_prompt_compaction_shortlisting_and_deterministic_stat_hydration():
    ddragon = DataDragonService()
    sim = DraftSimulator(ddragon)
    profile = build_demo_player_profile(ddragon=ddragon, preferred_role="MIDDLE")

    cfg = AppConfig()
    cfg.llm.provider_order = ["gemini_api", "statistical_fallback"]
    router = LLMRouter(cfg, SecretStore(), enable_response_cache=True)
    mock_llm = _SlowCompactMockProvider(delay=0.0, tokens_per_call=950)
    router.register_provider(mock_llm)

    opgg = OpggMcpClient(mcp_url="http://127.0.0.1:1/unreachable", ranking_priority="win_rate")
    agent = DraftAdvisorAgent(ddragon, opgg, router)

    draft = sim.select_scenario("mid_ranked_draft", 2)
    rec1 = await agent.recommend_with_llm(draft, profile)

    # Verify prompt stayed ultra-compact (< 5,000 chars total with system + schema!)
    schema_len = len(json.dumps(compact_llm_json_schema(), separators=(",", ":")))
    total_chars = len(DRAFT_SYSTEM_INSTRUCTION) + len(mock_llm.last_prompt) + schema_len
    assert total_chars < 5000, f"Prompt + schema bloated: {total_chars} chars"
    assert len(ARAM_SYSTEM_INSTRUCTION) < 900

    prompt_data = json.loads(mock_llm.last_prompt)
    assert len(prompt_data["cands"]) <= 14
    assert "unavailable" not in prompt_data["board"]
    # Candidate pool still evaluated the entire role locally
    assert rec1.evaluated_candidates_count >= 15

    # Verify deterministic hydration populated Data Dragon portraits, OP.GG WR/rank, and matchup_delta
    galio = rec1.recommendations[0]
    assert galio.champion_name == "Galio"
    assert galio.icon_url.startswith("http")
    assert galio.meta_win_rate != 50.0
    assert galio.win_rate_rank > 0
    assert galio.matchup_delta > 0.0

    # Verify second call on identical draft hits semantic cache (0 tokens billed, 1 total LLM call!)
    rec2 = await agent.recommend_with_llm(draft, profile)
    assert mock_llm.calls == 1
    assert rec2.usage.cached is True
    assert rec2.usage.total_tokens == 0

    statuses = {s.provider_id: s for s in await router.get_provider_statuses()}
    assert statuses["gemini_api"].cache_hits == 1
    assert statuses["gemini_api"].session_tokens_saved == 950
    await opgg.aclose()
    await router.aclose()


@pytest.mark.asyncio
async def test_llm_router_inflight_coalescing_prevents_duplicate_token_spend():
    cfg = AppConfig()
    cfg.llm.provider_order = ["gemini_api", "statistical_fallback"]
    router = LLMRouter(cfg, SecretStore())
    mock_llm = _SlowCompactMockProvider(delay=0.06, tokens_per_call=1000)
    router.register_provider(mock_llm)

    # Fire 3 concurrent requests for the exact same prompt
    results = await asyncio.gather(
        router.route_recommendation("sys", "same-prompt", {"turn_type": "pick"}, use_cache=True),
        router.route_recommendation("sys", "same-prompt", {"turn_type": "pick"}, use_cache=True),
        router.route_recommendation("sys", "same-prompt", {"turn_type": "pick"}, use_cache=True),
    )

    assert mock_llm.calls == 1
    billed = sum(r[0].usage.total_tokens for r in results)
    assert billed == 1000
    assert sum(1 for r in results if r[0].usage.cached) == 2
    await router.aclose()


def test_sqlite_cache_persistent_connection_and_close(tmp_path: Path):
    cache = SqliteCache(tmp_path / "perf_cache.db")
    for i in range(50):
        cache.set(f"k:{i}", {"idx": i, "items": ["a", "b"]}, ttl_seconds=60)
    assert cache.get("k:49") == {"idx": 49, "items": ["a", "b"]}
    assert cache.delete_prefix("k:") == 50
    assert cache.get("k:0") is None
    cache.close()
    # Re-opening lazily after close still works cleanly
    cache.set("after_close", {"ok": True}, ttl_seconds=60)
    assert cache.get("after_close") == {"ok": True}
    cache.close()


@pytest.mark.asyncio
async def test_backend_hot_path_latency_budgets():
    ddragon = DataDragonService()
    sim = DraftSimulator(ddragon)
    profile = build_demo_player_profile(ddragon=ddragon, preferred_role="MIDDLE")
    cfg = AppConfig()
    cfg.llm.provider_order = ["statistical_fallback"]
    router = LLMRouter(cfg, SecretStore())
    opgg = OpggMcpClient(mcp_url="http://127.0.0.1:1/unreachable", ranking_priority="win_rate")
    agent = DraftAdvisorAgent(ddragon, opgg, router)

    # Warm instant draft recommendation must stay well under 40ms
    draft = sim.select_scenario("mid_ranked_draft", 2)
    await agent.recommend_instant(draft, profile)
    t0 = time.perf_counter()
    for _ in range(10):
        await agent.recommend_instant(draft, profile)
    avg_draft_ms = (time.perf_counter() - t0) * 100.0
    assert avg_draft_ms < 40.0, f"Warm recommend_instant regressed: {avg_draft_ms:.2f}ms/call"

    # Warm Mayhem catalog lookup & evaluator must be sub-5ms
    augs, _ = await opgg.get_champion_mayhem_augments("Jinx")
    t1 = time.perf_counter()
    for _ in range(50):
        evaluate_augment_offer("Jinx", augs, ["Scopier Weapons", "Bread And Jam", "Apex Inventor"])
    avg_eval_ms = (time.perf_counter() - t1) * 20.0
    assert avg_eval_ms < 5.0, f"evaluate_augment_offer regressed: {avg_eval_ms:.2f}ms/call"

    await opgg.aclose()
    await router.aclose()


def test_api_gzip_compression_middleware(tmp_path: Path):
    cfg = AppConfig()
    cfg.lcu.enabled = False
    cfg.opgg.mcp_url = "http://127.0.0.1:1/unreachable"
    app = create_app(config=cfg, secrets=SecretStore(), cache_path=tmp_path / "c.db", start_lcu=False)
    with TestClient(app) as client:
        resp = client.get("/api/champions", headers={"Accept-Encoding": "gzip"})
        assert resp.status_code == 200
        assert resp.headers.get("content-encoding") == "gzip"
        assert len(resp.json()["champions"]) >= 100
