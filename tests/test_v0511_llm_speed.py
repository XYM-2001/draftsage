"""Regression and unit tests for DraftSage v0.5.11 LLM speed & latency optimizations."""

from __future__ import annotations

import asyncio
import importlib.machinery
import json
import sys
import time
import types
from pathlib import Path
from typing import Any

import httpx
import pytest

from draftsage.agent.draft_agent import DraftAdvisorAgent
from draftsage.api.app import AppStateContainer
from draftsage.config import AppConfig, ProviderConfig, SecretStore
from draftsage.llm.providers import antigravity_cli as agy_cli_mod
from draftsage.llm.providers.antigravity_cli import AntigravityCliProvider
from draftsage.llm.providers.antigravity_sdk import AntigravitySdkProvider
from draftsage.llm.providers.base import (
    LLMCallResult,
    LLMProvider,
    ProviderUnavailableError,
)
from draftsage.llm.providers.gemini_api import GeminiApiProvider
from draftsage.llm.providers.openai_compat import OpenAICompatibleProvider
from draftsage.llm.router import LLMRouter
from draftsage.llm.schemas import (
    CompactChampionRecommendation,
    CompactLLMRecommendationPayload,
    DraftRecommendationPayload,
    FastChampionRecommendation,
    FastLLMRecommendationPayload,
    TokenUsage,
    compact_llm_json_schema,
    parse_llm_recommendation_payload,
)
from draftsage.services.ddragon import DataDragonService
from draftsage.services.lcu_watcher import DraftSlot, DraftState
from draftsage.services.opgg_mcp import ChampionMetaStats, OpggMcpClient
from draftsage.services.riot_api import build_demo_player_profile


def _fast_dict(champs: list[str] | None = None) -> dict[str, Any]:
    names = champs or ["Galio", "Orianna", "Ahri"]
    return {
        "summary": "Fast tactical draft plan.",
        "gap": "Needs AP control and engage.",
        "picks": [
            {
                "c": name,
                "tag": "Top Counter" if i == 0 else "Meta Fit",
                "sc": 92 - i * 3,
                "why": f"Strong choice for {name}.",
                "risk": "Track enemy jungler." if i == 0 else "",
            }
            for i, name in enumerate(names)
        ],
    }


def _compact_dict(champs: list[str] | None = None) -> dict[str, Any]:
    names = champs or ["Galio", "Orianna", "Ahri"]
    return {
        "turn_type": "pick",
        "strategic_summary": "Compact draft summary.",
        "team_comp_gap": "Reliable AP control.",
        "recommendations": [
            {
                "rank": i + 1,
                "champion_name": name,
                "tag": "Meta Fit",
                "confidence_score": 88 - i * 2,
                "rationale": f"Solid compact pick {name}.",
                "synergy_notes": ["Engage follow-up"],
                "counter_notes": ["Lane priority"],
                "tradeoff": "Cooldown dependent.",
            }
            for i, name in enumerate(names)
        ],
    }


def _full_dict(champs: list[str] | None = None, turn_type: str = "ban") -> dict[str, Any]:
    names = champs or ["Zed", "Yasuo", "Sylas"]
    return {
        "turn_type": turn_type,
        "strategic_summary": "Full payload summary.",
        "team_comp_gap": "Shield ally carry hover.",
        "recommendations": [
            {
                "rank": i + 1,
                "champion_name": name,
                "tag": "Hard Ban",
                "confidence_score": 90 - i * 4,
                "meta_win_rate": 51.5,
                "matchup_delta": 2.4,
                "rationale": f"High threat ban {name}.",
                "synergy_notes": ["Denies combo"],
                "counter_notes": ["Counters hover"],
                "tradeoff": "Leaves flex open.",
            }
            for i, name in enumerate(names)
        ],
    }


# ---------------------------------------------------------------------------
# 1. FastLLMRecommendationPayload schema, parsing compat, local note hydration
# ---------------------------------------------------------------------------


def test_fast_schema_size_and_parsing_backwards_compatibility() -> None:
    schema = compact_llm_json_schema()
    compact_json = json.dumps(schema, separators=(",", ":"))
    assert len(compact_json) < 600, f"Expected schema < 600 chars, got {len(compact_json)}"
    assert "FastChampionRecommendation" in compact_json

    # Fast (model, dict, JSON string) with pick and ban turn_type
    fast_model = FastLLMRecommendationPayload.model_validate(_fast_dict())
    from_model = parse_llm_recommendation_payload(fast_model, turn_type="ban")
    assert from_model.turn_type == "ban"
    assert from_model.strategic_summary == "Fast tactical draft plan."
    assert from_model.team_comp_gap == "Needs AP control and engage."
    assert [r.champion_name for r in from_model.recommendations] == ["Galio", "Orianna", "Ahri"]
    assert [r.rank for r in from_model.recommendations] == [1, 2, 3]
    assert from_model.recommendations[0].synergy_notes == []
    assert from_model.recommendations[0].counter_notes == []
    assert from_model.recommendations[0].tradeoff == "Track enemy jungler."

    from_dict = parse_llm_recommendation_payload(_fast_dict(), turn_type="pick")
    assert from_dict.turn_type == "pick"
    assert from_dict.recommendations[0].confidence_score == 92

    from_json = parse_llm_recommendation_payload(json.dumps(_fast_dict()), turn_type="ban")
    assert from_json.turn_type == "ban"
    assert len(from_json.recommendations) == 3

    # Compact (model, dict, JSON string)
    compact_model = CompactLLMRecommendationPayload(
        turn_type="pick",
        strategic_summary="Compact model.",
        team_comp_gap="Frontline.",
        recommendations=[
            CompactChampionRecommendation(
                rank=i + 1,
                champion_name=c,
                tag="Compact",
                confidence_score=85 - i,
                rationale=f"Why {c}",
                synergy_notes=["Synergy A"],
                counter_notes=["Counter B"],
            )
            for i, c in enumerate(["Galio", "Orianna", "Ahri"])
        ],
    )
    assert parse_llm_recommendation_payload(compact_model).recommendations[0].synergy_notes == [
        "Synergy A"
    ]
    assert parse_llm_recommendation_payload(_compact_dict()).strategic_summary == "Compact draft summary."
    assert (
        parse_llm_recommendation_payload(json.dumps(_compact_dict())).recommendations[0].counter_notes
        == ["Lane priority"]
    )

    # Full (model, dict, JSON string); 4 synergy_notes exceeds Compact's max_length=3 so Full branch executes
    full_data = _full_dict()
    full_data["recommendations"][0]["synergy_notes"] = ["S1", "S2", "S3", "S4"]
    full_model = DraftRecommendationPayload.model_validate(full_data)
    assert parse_llm_recommendation_payload(full_model).recommendations[0].meta_win_rate == 51.5
    parsed_full_dict = parse_llm_recommendation_payload(full_data)
    assert parsed_full_dict.turn_type == "ban"
    assert parsed_full_dict.recommendations[0].meta_win_rate == 51.5
    parsed_full_json = parse_llm_recommendation_payload(json.dumps(full_data))
    assert parsed_full_json.strategic_summary == "Full payload summary."
    assert parsed_full_json.recommendations[0].meta_win_rate == 51.5


def _base_prep(
    *,
    game_mode: str,
    turn_type: str,
    full_lane_meta: list[ChampionMetaStats],
    pool_status_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    return {
        "game_mode": game_mode,
        "role": "MIDDLE",
        "turn_type": turn_type,
        "opgg_source": "test",
        "full_lane_meta": full_lane_meta,
        "unavailable": set(),
        "evaluated_count": len(full_lane_meta),
        "allies_locked": [],
        "allies_hovered": [],
        "ally_champs": [],
        "enemy_champs": [],
        "banned_champs": [],
        "bench_champs": [],
        "pool_status_map": pool_status_map or {},
        "augment_lookup": {},
        "lane_matchup_read": {},
        "system_instruction": "Return JSON.",
        "context": {
            "game_mode": game_mode,
            "turn_type": turn_type,
            "role": "MIDDLE",
        },
    }


@pytest.mark.asyncio
async def test_finalize_response_hydrates_notes_across_pick_ban_and_mayhem() -> None:
    dd = DataDragonService()
    opgg = OpggMcpClient(mcp_url="http://127.0.0.1:1/offline")
    cfg = AppConfig()
    router = LLMRouter(cfg, SecretStore(), enable_response_cache=False)
    agent = DraftAdvisorAgent(dd, opgg, router)
    profile = build_demo_player_profile(dd, preferred_role="MIDDLE")
    draft = DraftState(
        source="lcu",
        gameflow_phase="ChampSelect",
        game_mode="draft",
        local_role="MIDDLE",
        phase="BAN_PICK",
        is_my_turn=True,
    )

    # --- PICK: empty notes hydrated from scored_picks, LLM-supplied notes preserved ---
    pick_payload = FastLLMRecommendationPayload(
        summary="Mid pick.",
        gap="AP engage.",
        picks=[
            FastChampionRecommendation(c="Galio", tag="Counter", sc=91, why="Shuts down Sylas."),
            FastChampionRecommendation(c="Orianna", tag="Synergy", sc=88, why="Ball delivery."),
            FastChampionRecommendation(c="Ahri", tag="Comfort", sc=85, why="Safe blind."),
        ],
    ).to_full_payload(turn_type="pick")
    pick_payload.recommendations[1].synergy_notes = ["LLM custom synergy"]
    pick_payload.recommendations[1].counter_notes = ["LLM custom counter"]

    pick_scored = [
        {
            "name": "Galio",
            "score": 88.0,
            "synergy_notes": ["Jarvan IV ult combo", "Camille dive follow", "Extra ignored"],
            "counter_notes": ["Beats Sylas +3.4%", "Beats Fizz +2.1%", "Extra ignored"],
            "fit_tags": [],
        },
        {
            "name": "Orianna",
            "score": 84.0,
            "synergy_notes": ["Should NOT overwrite"],
            "counter_notes": ["Should NOT overwrite"],
            "fit_tags": [],
        },
        {
            "name": "Ahri",
            "score": 81.0,
            "synergy_notes": ["Charm pick with Vi"],
            "counter_notes": ["Safe into Viktor"],
            "fit_tags": [],
        },
    ]
    pick_resp = await agent._finalize_response(
        llm_result=LLMCallResult(
            payload=pick_payload,
            provider_id="gemini_api",
            model_used="gemini-helium",
            usage=TokenUsage(total_tokens=100),
        ),
        failovers=[],
        prep=_base_prep(
            game_mode="draft",
            turn_type="pick",
            full_lane_meta=[
                ChampionMetaStats(champion_name="Galio", role="MIDDLE", win_rate=52.0),
                ChampionMetaStats(champion_name="Orianna", role="MIDDLE", win_rate=51.5),
                ChampionMetaStats(champion_name="Ahri", role="MIDDLE", win_rate=51.8),
            ],
        ),
        draft=draft,
        profile=profile,
        user_prompt="prompt",
        t0=time.perf_counter(),
        auto_pushed=True,
        scored_candidates=pick_scored,
    )
    by_name = {r.champion_name: r for r in pick_resp.recommendations}
    assert by_name["Galio"].synergy_notes == ["Jarvan IV ult combo", "Camille dive follow"]
    assert by_name["Galio"].counter_notes == ["Beats Sylas +3.4%", "Beats Fizz +2.1%"]
    assert by_name["Orianna"].synergy_notes == ["LLM custom synergy"]
    assert by_name["Orianna"].counter_notes == ["LLM custom counter"]
    assert by_name["Ahri"].synergy_notes == ["Charm pick with Vi"]
    assert by_name["Ahri"].counter_notes == ["Safe into Viktor"]

    # --- BAN: counter_notes from counters_hover/ally_threats/comp_denial, synergy_notes from synergy_denial ---
    ban_payload = FastLLMRecommendationPayload(
        summary="Ban threat.",
        gap="Shield hover.",
        picks=[
            FastChampionRecommendation(c="Zed", tag="Hover Shield", sc=90, why="Counters Viktor."),
            FastChampionRecommendation(c="Yasuo", tag="Combo Deny", sc=86, why="Blocks knockup duo."),
            FastChampionRecommendation(c="Sylas", tag="Top WR", sc=83, why="Strong into ults."),
        ],
    ).to_full_payload(turn_type="ban")
    ban_payload.recommendations[2].counter_notes = ["LLM ban counter note"]
    ban_payload.recommendations[2].synergy_notes = ["LLM ban synergy note"]

    ban_scored = [
        {
            "stat": {"champion_name": "Zed", "win_rate": 51.2},
            "delta": 2.9,
            "counters_hover": ["Counters Viktor hover"],
            "ally_threats": ["Threatens Jinx backline"],
            "comp_denial": ["Denies dive threat"],
            "synergy_denial": ["Breaks Nocturne combo", "Breaks Yuumi dive", "Extra ignored"],
            "fit_tags": [],
        },
        {
            "stat": {"champion_name": "Yasuo", "win_rate": 50.8},
            "delta": 1.8,
            "counters_hover": [],
            "ally_threats": ["Windwall blocks poke"],
            "comp_denial": ["Stops wombo setup"],
            "synergy_denial": ["Breaks Malphite combo"],
            "fit_tags": [],
        },
        {
            "stat": {"champion_name": "Sylas", "win_rate": 51.9},
            "delta": 2.1,
            "counters_hover": ["Should NOT overwrite"],
            "ally_threats": [],
            "comp_denial": [],
            "synergy_denial": ["Should NOT overwrite"],
            "fit_tags": [],
        },
    ]
    ban_resp = await agent._finalize_response(
        llm_result=LLMCallResult(
            payload=ban_payload,
            provider_id="gemini_api",
            model_used="gemini-helium",
            usage=TokenUsage(total_tokens=90),
        ),
        failovers=[],
        prep=_base_prep(
            game_mode="draft",
            turn_type="ban",
            full_lane_meta=[
                ChampionMetaStats(champion_name="Zed", role="MIDDLE", win_rate=51.2),
                ChampionMetaStats(champion_name="Yasuo", role="MIDDLE", win_rate=50.8),
                ChampionMetaStats(champion_name="Sylas", role="MIDDLE", win_rate=51.9),
            ],
        ),
        draft=draft,
        profile=profile,
        user_prompt="prompt",
        t0=time.perf_counter(),
        auto_pushed=True,
        scored_candidates=ban_scored,
    )
    ban_by_name = {r.champion_name: r for r in ban_resp.recommendations}
    assert ban_by_name["Zed"].counter_notes == ["Counters Viktor hover", "Threatens Jinx backline"]
    assert ban_by_name["Zed"].synergy_notes == ["Breaks Nocturne combo", "Breaks Yuumi dive"]
    assert ban_by_name["Yasuo"].counter_notes == ["Windwall blocks poke", "Stops wombo setup"]
    assert ban_by_name["Yasuo"].synergy_notes == ["Breaks Malphite combo"]
    assert ban_by_name["Sylas"].counter_notes == ["LLM ban counter note"]
    assert ban_by_name["Sylas"].synergy_notes == ["LLM ban synergy note"]

    # --- ARAM: Mayhem: synergy_notes from synergy_notes, counter_notes from bridge_notes ---
    mayhem_draft = DraftState(
        source="lcu",
        gameflow_phase="ChampSelect",
        game_mode="aram_mayhem",
        local_role="NONE",
        phase="BAN_PICK",
        is_my_turn=True,
    )
    mayhem_payload = FastLLMRecommendationPayload(
        summary="Mayhem high-roll.",
        gap="Need frontline + burn.",
        picks=[
            FastChampionRecommendation(c="Jinx", tag="Keep Current", sc=93, why="Scales hard."),
            FastChampionRecommendation(c="Brand", tag="Swap Bench", sc=89, why="Burn melts tanks."),
            FastChampionRecommendation(c="Amumu", tag="Frontline", sc=84, why="Reliable engage."),
        ],
    ).to_full_payload(turn_type="pick")
    mayhem_payload.recommendations[2].synergy_notes = ["LLM mayhem synergy"]
    mayhem_payload.recommendations[2].counter_notes = ["LLM mayhem bridge"]

    mayhem_scored = [
        {
            "name": "Jinx",
            "score": 90.0,
            "synergy_notes": ["Pairs with Leona peel", "Pairs with Lulu buffs", "Extra ignored"],
            "bridge_notes": ["Hypercarry win-con", "Shreds frontline", "Extra ignored"],
        },
        {
            "name": "Brand",
            "score": 86.0,
            "synergy_notes": ["AOE chain with Amumu"],
            "bridge_notes": ["Breaks tank walls"],
        },
        {
            "name": "Amumu",
            "score": 82.0,
            "synergy_notes": ["Should NOT overwrite"],
            "bridge_notes": ["Should NOT overwrite"],
        },
    ]
    mayhem_resp = await agent._finalize_response(
        llm_result=LLMCallResult(
            payload=mayhem_payload,
            provider_id="gemini_api",
            model_used="gemini-helium",
            usage=TokenUsage(total_tokens=95),
        ),
        failovers=[],
        prep=_base_prep(
            game_mode="aram_mayhem",
            turn_type="pick",
            full_lane_meta=[],
            pool_status_map={"jinx": "current", "brand": "bench", "amumu": "bench"},
        ),
        draft=mayhem_draft,
        profile=profile,
        user_prompt="prompt",
        t0=time.perf_counter(),
        auto_pushed=True,
        scored_candidates=mayhem_scored,
    )
    mayhem_by_name = {r.champion_name: r for r in mayhem_resp.recommendations}
    assert mayhem_by_name["Jinx"].synergy_notes == ["Pairs with Leona peel", "Pairs with Lulu buffs"]
    assert mayhem_by_name["Jinx"].counter_notes == ["Hypercarry win-con", "Shreds frontline"]
    assert mayhem_by_name["Brand"].synergy_notes == ["AOE chain with Amumu"]
    assert mayhem_by_name["Brand"].counter_notes == ["Breaks tank walls"]
    assert mayhem_by_name["Amumu"].synergy_notes == ["LLM mayhem synergy"]
    assert mayhem_by_name["Amumu"].counter_notes == ["LLM mayhem bridge"]


# ---------------------------------------------------------------------------
# 2. AntigravityCliProvider: early step_update return, TTL, legacy model fallback
# ---------------------------------------------------------------------------


class _FakeReader:
    def __init__(self, *, eof_when_empty: bool = False) -> None:
        self.queue: asyncio.Queue[bytes] = asyncio.Queue()
        self.eof_when_empty = eof_when_empty

    def feed(self, line: bytes) -> None:
        self.queue.put_nowait(line)

    async def readline(self) -> bytes:
        if self.eof_when_empty and self.queue.empty():
            return b""
        return await self.queue.get()

    async def read(self, _n: int = -1) -> bytes:
        if self.queue.empty():
            if self.eof_when_empty:
                return b""
            return await self.queue.get()
        return self.queue.get_nowait()


class _FakeWriter:
    def __init__(self, on_write: Any = None) -> None:
        self.written: list[bytes] = []
        self._closed = False
        self._on_write = on_write

    def write(self, data: bytes) -> None:
        self.written.append(data)
        if self._on_write:
            self._on_write(data)

    async def drain(self) -> None:
        return None

    def close(self) -> None:
        self._closed = True

    def is_closing(self) -> bool:
        return self._closed


class _EarlyReturnStreamProc:
    def __init__(self, trailing_delay: float = 0.65) -> None:
        self.returncode: int | None = None
        self.pid = 51001
        self.trailing_delay = trailing_delay
        self._turn = 0
        self._pending_tasks: list[asyncio.Task[None]] = []
        self.stdout = _FakeReader()
        self.stderr = _FakeReader(eof_when_empty=True)
        self.stdin = _FakeWriter(on_write=self._handle_write)

    def _handle_write(self, _data: bytes) -> None:
        self._turn += 1
        turn = self._turn
        if turn == 1:
            step_evt = {
                "event": "step_update",
                "step_update": {
                    "step_type": "agent_response",
                    "state": "DONE",
                    "text_delta": json.dumps(_fast_dict(["Galio", "Orianna", "Ahri"])),
                    "usage": {
                        "input_tokens": 100,
                        "output_tokens": 40,
                        "thinking_tokens": 10,
                        "total_tokens": 150,
                    },
                },
            }
            self.stdout.feed((json.dumps(step_evt) + "\n").encode("utf-8"))

            async def _emit_trailing() -> None:
                await asyncio.sleep(self.trailing_delay)
                self.stdout.feed((json.dumps({"event": "checkpoint"}) + "\n").encode("utf-8"))
                self.stdout.feed(
                    (
                        json.dumps(
                            {
                                "event": "result",
                                "result": {
                                    "status": "SUCCESS",
                                    "structured_output": _fast_dict(["Galio", "Orianna", "Ahri"]),
                                    "usage": {
                                        "input_tokens": 100,
                                        "output_tokens": 40,
                                        "thinking_tokens": 10,
                                        "total_tokens": 150,
                                    },
                                },
                            }
                        )
                        + "\n"
                    ).encode("utf-8")
                )

            self._pending_tasks.append(asyncio.create_task(_emit_trailing()))
        else:
            # Turn 2 returns cumulative usage on result event (no early step_update)
            self.stdout.feed(
                (
                    json.dumps(
                        {
                            "event": "result",
                            "result": {
                                "status": "SUCCESS",
                                "structured_output": _fast_dict(["Lux", "Syndra", "Vex"]),
                                "usage": {
                                    "input_tokens": 230,
                                    "output_tokens": 90,
                                    "thinking_tokens": 25,
                                    "total_tokens": 345,
                                },
                            },
                        }
                    )
                    + "\n"
                ).encode("utf-8")
            )

    def terminate(self) -> None:
        self.returncode = 0

    def kill(self) -> None:
        self.returncode = -9

    async def wait(self) -> int:
        if self.returncode is None:
            self.returncode = 0
        return self.returncode


def test_antigravity_cli_stream_idle_ttl_is_420() -> None:
    assert agy_cli_mod._STREAM_IDLE_TTL == 420.0


@pytest.mark.asyncio
async def test_antigravity_cli_early_return_and_turn2_usage_delta(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    trailing_delay = 0.65
    fake_proc = _EarlyReturnStreamProc(trailing_delay=trailing_delay)
    spawned: list[list[str]] = []

    async def _fake_exec(*cmd: Any, **_kwargs: Any) -> Any:
        spawned.append([str(c) for c in cmd])
        return fake_proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_exec)
    provider = AntigravityCliProvider(
        ProviderConfig(model="gemini-helium-low", timeout_seconds=8.0)
    )
    monkeypatch.setattr(provider, "_binary_path", lambda: "/usr/bin/agy")
    monkeypatch.setattr(provider, "_get_scratch_dir", lambda: tmp_path)

    try:
        t0 = time.perf_counter()
        res1 = await provider.generate_recommendations("sys", "u1", {"turn_type": "pick"})
        elapsed = time.perf_counter() - t0

        assert elapsed < trailing_delay * 0.6, f"Expected early return < {trailing_delay * 0.6:.2f}s, got {elapsed:.2f}s"
        assert [r.champion_name for r in res1.payload.recommendations] == ["Galio", "Orianna", "Ahri"]
        assert res1.usage.input_tokens == 100
        assert res1.usage.output_tokens == 40
        assert res1.usage.thinking_tokens == 10
        assert res1.usage.total_tokens == 150
        assert provider._stream_drain_task is not None

        drain_task = provider._stream_drain_task
        await asyncio.wait_for(drain_task, timeout=2.0)
        assert provider._stream_prev_usage == (100, 40, 10, 150)

        res2 = await provider.generate_recommendations("sys", "u2", {"turn_type": "pick"})
        assert [r.champion_name for r in res2.payload.recommendations] == ["Lux", "Syndra", "Vex"]
        assert len(spawned) == 1  # Reused same persistent stream worker
        assert res2.usage.input_tokens == 130
        assert res2.usage.output_tokens == 50
        assert res2.usage.thinking_tokens == 15
        assert res2.usage.total_tokens == 195
        assert provider._stream_prev_usage == (230, 90, 25, 345)
    finally:
        await provider.aclose()


@pytest.mark.asyncio
async def test_antigravity_cli_helium_legacy_model_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[list[str]] = []

    class _FallbackProc:
        def __init__(self, cmd: list[str]) -> None:
            self.returncode: int | None = None
            self.pid = 52000 + len(calls)
            self.cmd = cmd
            self.stdout = _FakeReader()
            self.stderr = _FakeReader(eof_when_empty=True)
            if "gemini-helium-low" in cmd:
                self.stdin = _FakeWriter(on_write=self._fail_model)
            else:
                self.stdin = _FakeWriter(on_write=self._succeed_model)

        def _fail_model(self, _data: bytes) -> None:
            self.stdout.feed(
                (
                    json.dumps(
                        {
                            "event": "result",
                            "result": {
                                "status": "ERROR",
                                "error": "Invalid model selection: gemini-helium-low",
                            },
                        }
                    )
                    + "\n"
                ).encode("utf-8")
            )

        def _succeed_model(self, _data: bytes) -> None:
            self.stdout.feed(
                (
                    json.dumps(
                        {
                            "event": "result",
                            "result": {
                                "status": "SUCCESS",
                                "structured_output": _fast_dict(["Galio", "Orianna", "Ahri"]),
                                "usage": {
                                    "input_tokens": 50,
                                    "output_tokens": 30,
                                    "total_tokens": 80,
                                },
                            },
                        }
                    )
                    + "\n"
                ).encode("utf-8")
            )

        def terminate(self) -> None:
            self.returncode = 0

        def kill(self) -> None:
            self.returncode = -9

        async def wait(self) -> int:
            if self.returncode is None:
                self.returncode = 0
            return self.returncode

    async def _fake_exec(*cmd: Any, **_kwargs: Any) -> Any:
        cmd_list = [str(c) for c in cmd]
        calls.append(cmd_list)
        return _FallbackProc(cmd_list)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_exec)
    provider = AntigravityCliProvider(
        ProviderConfig(model="gemini-helium-low", timeout_seconds=8.0)
    )
    monkeypatch.setattr(provider, "_binary_path", lambda: "/usr/bin/agy")
    monkeypatch.setattr(provider, "_get_scratch_dir", lambda: tmp_path)

    try:
        res = await provider.generate_recommendations("sys", "user", {"turn_type": "pick"})
        assert res.model_used == "gemini-4-hydrogen-low"
        assert provider._effective_model() == "gemini-4-hydrogen-low"
        assert len(calls) == 2
        assert "gemini-helium-low" in calls[0]
        assert "gemini-4-hydrogen-low" in calls[1]
    finally:
        await provider.aclose()


# ---------------------------------------------------------------------------
# 3. GeminiApiProvider: prewarm + service_tier="priority" + auto-fallback
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gemini_api_prewarm_and_priority_tier_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secrets = SecretStore()
    secrets.set_runtime("GEMINI_API_KEY", "test-key-123")
    cfg = ProviderConfig(
        model="gemini-helium",
        timeout_seconds=10.0,
        service_tier="priority",
    )
    provider = GeminiApiProvider(cfg, secrets)

    # prewarm swallows errors cleanly
    def _boom(_key: str) -> Any:
        raise RuntimeError("client init failed")

    monkeypatch.setattr(provider, "_get_client", _boom)
    await provider.prewarm()  # must not raise

    # prewarm initializes warm client with 0 interaction calls
    recorded_kwargs: list[dict[str, Any]] = []
    create_calls = 0

    class _FakeInteractions:
        async def create(self, **kwargs: Any) -> Any:
            nonlocal create_calls
            create_calls += 1
            recorded_kwargs.append(dict(kwargs))
            if kwargs.get("service_tier") == "priority":
                raise RuntimeError("400 INVALID_ARGUMENT: service_tier priority not available")
            return types.SimpleNamespace(
                output_text=json.dumps(_fast_dict(["Galio", "Orianna", "Ahri"])),
                usage=types.SimpleNamespace(
                    total_input_tokens=60,
                    total_output_tokens=30,
                    total_thought_tokens=5,
                    total_tokens=95,
                ),
            )

    fake_client = types.SimpleNamespace(
        aio=types.SimpleNamespace(interactions=_FakeInteractions()),
        close=lambda: None,
    )
    get_client_calls = 0

    def _get_fake(_key: str) -> Any:
        nonlocal get_client_calls
        get_client_calls += 1
        return fake_client

    monkeypatch.setattr(provider, "_get_client", _get_fake)
    await provider.prewarm()
    assert get_client_calls == 1
    assert create_calls == 0  # 0-token warm init

    res1 = await provider.generate_recommendations("sys", "user", {"turn_type": "pick"})
    assert [r.champion_name for r in res1.payload.recommendations] == ["Galio", "Orianna", "Ahri"]
    assert provider._priority_supported is False
    assert recorded_kwargs[0].get("service_tier") == "priority"
    assert "service_tier" not in recorded_kwargs[1]

    # Subsequent call skips priority automatically once disabled
    await provider.generate_recommendations("sys", "user2", {"turn_type": "pick"})
    assert len(recorded_kwargs) == 3
    assert "service_tier" not in recorded_kwargs[2]


# ---------------------------------------------------------------------------
# 4. OpenAICompatibleProvider: prewarm, max_tokens=360, conditional temperature
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "expect_temp"),
    [
        ("qwen2.5:14b", 0.2),
        ("gpt-4o-mini", 0.2),
        ("o3", None),
        ("o3-mini", None),
        ("gemini-helium", None),
        ("gemini-helium-low", None),
    ],
)
async def test_openai_compat_prewarm_max_tokens_and_temperature(
    monkeypatch: pytest.MonkeyPatch, model: str, expect_temp: float | None
) -> None:
    captured_bodies: list[dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        captured_bodies.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(_fast_dict(["Galio", "Orianna", "Ahri"]))
                        }
                    }
                ],
                "usage": {"prompt_tokens": 50, "completion_tokens": 40, "total_tokens": 90},
            },
        )

    secrets = SecretStore()
    secrets.set_runtime("OPENAI_API_KEY", "sk-test")
    provider = OpenAICompatibleProvider(
        ProviderConfig(
            model=model,
            base_url="http://localhost:11434/v1",
            timeout_seconds=10.0,
        ),
        secrets,
    )
    provider._http = httpx.AsyncClient(transport=httpx.MockTransport(_handler))

    try:
        await provider.prewarm()
        assert provider._http is not None
        res = await provider.generate_recommendations("sys", "user", {"turn_type": "pick"})
        assert len(res.payload.recommendations) == 3
        assert len(captured_bodies) == 1
        body = captured_bodies[0]
        if model.startswith(("o1", "o3", "o4", "gpt-5")):
            assert body["max_completion_tokens"] == 1000
            assert "max_tokens" not in body
        else:
            assert body["max_tokens"] == 750
        if expect_temp is None:
            assert "temperature" not in body
        else:
            assert body["temperature"] == expect_temp
    finally:
        await provider.aclose()


# ---------------------------------------------------------------------------
# 5. AntigravitySdkProvider: timeout enforcement via asyncio.wait_for
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_antigravity_sdk_enforces_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_google = types.ModuleType("google")
    fake_agy = types.ModuleType("google.antigravity")

    class _FakeBudgetConfig:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class _FakeLocalAgentConfig:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class _SlowAgent:
        def __init__(self, config: Any) -> None:
            self.config = config
            self.conversation = types.SimpleNamespace(total_usage=None)

        async def __aenter__(self) -> _SlowAgent:
            return self

        async def __aexit__(self, *_args: Any) -> None:
            return None

        async def chat(self, _prompt: str) -> Any:
            await asyncio.sleep(2.0)
            return None

    fake_agy.Agent = _SlowAgent  # type: ignore[attr-defined]
    fake_agy.LocalAgentConfig = _FakeLocalAgentConfig  # type: ignore[attr-defined]
    fake_agy.types = types.SimpleNamespace(BudgetConfig=_FakeBudgetConfig)  # type: ignore[attr-defined]
    fake_agy.__spec__ = importlib.machinery.ModuleSpec("google.antigravity", loader=None)
    fake_google.antigravity = fake_agy  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.antigravity", fake_agy)

    secrets = SecretStore()
    secrets.set_runtime("GEMINI_API_KEY", "test-key")
    provider = AntigravitySdkProvider(
        ProviderConfig(model="gemini-helium", timeout_seconds=5.0),
        secrets,
    )

    t0 = time.perf_counter()
    with pytest.raises(ProviderUnavailableError, match="timed out"):
        await provider.generate_recommendations(
            "sys", "user", {"effective_timeout_seconds": 0.15}
        )
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.0


# ---------------------------------------------------------------------------
# 6. LLMRouter turn-aware adaptive timeout capping
# ---------------------------------------------------------------------------


class _TimeoutRecordingProvider(LLMProvider):
    def __init__(
        self,
        provider_id: str,
        display_name: str,
        *,
        fail_timeout: bool = False,
        delay_s: float = 0.0,
    ) -> None:
        self.provider_id = provider_id
        self.display_name = display_name
        self.fail_timeout = fail_timeout
        self.delay_s = delay_s
        self.recorded_timeouts: list[float | None] = []
        self.calls = 0

    async def check_availability(self) -> tuple[bool, str]:
        return (True, "ready")

    async def generate_recommendations(
        self, system_instruction: str, user_prompt: str, context: dict[str, Any]
    ) -> LLMCallResult:
        self.calls += 1
        self.recorded_timeouts.append(context.get("effective_timeout_seconds"))
        if self.delay_s > 0:
            await asyncio.sleep(self.delay_s)
        if self.fail_timeout:
            raise ProviderUnavailableError(f"{self.provider_id} timed out.")
        return LLMCallResult(
            payload=FastLLMRecommendationPayload.model_validate(_fast_dict()).to_full_payload(),
            provider_id=self.provider_id,
            model_used=f"{self.provider_id}-model",
            usage=TokenUsage(total_tokens=100),
        )


@pytest.mark.asyncio
async def test_router_turn_aware_timeout_caps_primary_for_backup() -> None:
    cfg = AppConfig()
    cfg.llm.provider_order = ["antigravity_cli", "gemini_api", "statistical_fallback"]
    cfg.llm.providers["antigravity_cli"].timeout_seconds = 18.0
    cfg.llm.providers["gemini_api"].timeout_seconds = 12.0
    secrets = SecretStore()
    secrets.set_runtime("GEMINI_API_KEY", "test-key")

    router = LLMRouter(cfg, secrets, enable_response_cache=False)
    primary = _TimeoutRecordingProvider(
        "antigravity_cli", "Antigravity CLI", fail_timeout=True, delay_s=0.05
    )
    backup = _TimeoutRecordingProvider("gemini_api", "Gemini API", fail_timeout=False)
    router.register_provider(primary)
    router.register_provider(backup)

    res, failovers = await router.route_recommendation(
        "sys", "user", {"turn_time_budget_s": 14.0}
    )
    assert res.provider_id == "gemini_api"
    assert len(failovers) == 1
    assert primary.recorded_timeouts[0] is not None
    assert primary.recorded_timeouts[0] <= 10.0
    # 14.0 * 0.65 == 9.1s
    assert primary.recorded_timeouts[0] == pytest.approx(9.1, abs=0.1)
    assert backup.recorded_timeouts[0] is not None
    assert 6.0 <= backup.recorded_timeouts[0] <= 12.0


# ---------------------------------------------------------------------------
# 7. AppStateContainer silent Ban prefetch + queued matchup prewarm drain
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_app_state_silent_ban_prefetch_coalesces_without_broadcasts(
    tmp_path: Path,
) -> None:
    cfg = AppConfig()
    cfg.llm.provider_order = ["gemini_api", "statistical_fallback"]
    cfg.notifications.auto_push_on_turn = True
    secrets = SecretStore()
    secrets.set_runtime("GEMINI_API_KEY", "test-key")

    state = AppStateContainer(
        config=cfg,
        secrets=secrets,
        cache_path=tmp_path / "ban_prefetch.db",
        start_lcu=False,
    )
    state.current_profile = build_demo_player_profile(state.ddragon, preferred_role="MIDDLE")

    entered = asyncio.Event()
    release = asyncio.Event()

    class _CoalesceProvider(LLMProvider):
        provider_id = "gemini_api"
        display_name = "Gemini API"

        def __init__(self) -> None:
            self.calls = 0

        async def check_availability(self) -> tuple[bool, str]:
            return (True, "ready")

        async def generate_recommendations(
            self, system_instruction: str, user_prompt: str, context: dict[str, Any]
        ) -> LLMCallResult:
            self.calls += 1
            entered.set()
            await release.wait()
            return LLMCallResult(
                payload=FastLLMRecommendationPayload.model_validate(
                    _fast_dict(["Zed", "Yasuo", "Sylas"])
                ).to_full_payload(turn_type="ban"),
                provider_id=self.provider_id,
                model_used="gemini-helium",
                usage=TokenUsage(input_tokens=40, output_tokens=20, total_tokens=60),
            )

    fake_llm = _CoalesceProvider()
    state.router.register_provider(fake_llm)

    broadcast_events: list[str] = []
    orig_broadcast_model = state.ws_manager.broadcast_model
    orig_broadcast = state.ws_manager.broadcast

    async def _capture_broadcast_model(event_name: str, model: Any) -> None:
        broadcast_events.append(event_name)
        await orig_broadcast_model(event_name, model)

    async def _capture_broadcast(event_name: str, data: Any) -> None:
        broadcast_events.append(event_name)
        await orig_broadcast(event_name, data)

    state.ws_manager.broadcast_model = _capture_broadcast_model  # type: ignore[method-assign]
    state.ws_manager.broadcast = _capture_broadcast  # type: ignore[method-assign]

    async def _noop_prewarm() -> None:
        return None

    state._prewarm_opgg = _noop_prewarm  # type: ignore[method-assign]
    state.opgg.mcp_url = "http://127.0.0.1:1/offline"

    planning_draft = DraftState(
        source="lcu",
        gameflow_phase="ChampSelect",
        game_mode="draft",
        phase="PLANNING",
        local_cell_id=2,
        local_role="MIDDLE",
        my_side="blue",
        time_left_ms=7000,
        is_my_turn=False,
        my_team=[DraftSlot(cell_id=2, assigned_role="MIDDLE", display_label="You", is_self=True)],
    )
    # Seed offline meta across all 5 roles so _prepare_context never hits network
    mid_meta = [
        ChampionMetaStats(champion_name="Zed", role="MIDDLE", win_rate=51.5, pick_rate=9.0, ban_rate=25.0),
        ChampionMetaStats(champion_name="Yasuo", role="MIDDLE", win_rate=50.9, pick_rate=11.0, ban_rate=18.0),
        ChampionMetaStats(champion_name="Sylas", role="MIDDLE", win_rate=51.8, pick_rate=10.0, ban_rate=15.0),
        ChampionMetaStats(champion_name="Galio", role="MIDDLE", win_rate=52.1, pick_rate=5.0, ban_rate=4.0),
    ]
    state.opgg._mem_lanes = {
        "TOP": [],
        "JUNGLE": [],
        "MIDDLE": mid_meta,
        "BOTTOM": [],
        "UTILITY": [],
    }
    state.opgg._mem_lanes_expires_at = time.monotonic() + 300.0
    state.opgg._mem_lanes_sort_key = (state.opgg.ranking_priority, state.opgg.min_pick_rate)

    try:
        await state._handle_lcu_update(planning_draft, auto_push=True)
        await asyncio.wait_for(entered.wait(), timeout=2.0)

        # Concurrent call with identical Ban prompt coalesces via router._inflight
        prep = await state.agent._prepare_context(
            planning_draft, state.current_profile, turn_override="ban", enrich_live_matchups=True
        )
        scored = state.agent._compute_scored_candidates(prep["context"])
        user_prompt = state.agent._build_user_prompt(
            prep["context"], state.current_profile, scored_candidates=scored
        )
        concurrent_task = asyncio.create_task(
            state.router.route_recommendation(
                system_instruction=prep["system_instruction"],
                user_prompt=user_prompt,
                context=prep["context"],
                use_cache=True,
            )
        )
        await asyncio.sleep(0.02)
        assert len(state.router._inflight) == 1
        release.set()

        coalesced_res, _ = await asyncio.wait_for(concurrent_task, timeout=2.0)
        assert state._ban_prefetch_task is not None
        await asyncio.wait_for(state._ban_prefetch_task, timeout=2.0)

        assert fake_llm.calls == 1
        assert coalesced_res.usage.cached is True
        assert "recommendation_pushed" not in broadcast_events
        assert "recommendation_cleared" not in broadcast_events
    finally:
        await state.shutdown()


@pytest.mark.asyncio
async def test_app_state_matchup_prewarm_drains_pending_update(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg = AppConfig()
    state = AppStateContainer(
        config=cfg,
        secrets=SecretStore(),
        cache_path=tmp_path / "matchup_prewarm.db",
        start_lcu=False,
    )

    first_started = asyncio.Event()
    release_first = asyncio.Event()
    seen_enemies: list[int] = []

    async def _fake_prewarm(draft: DraftState) -> None:
        enemy_ids = [s.champion_id for s in draft.their_team if s.champion_id > 0]
        seen_enemies.append(enemy_ids[0] if enemy_ids else 0)
        if len(seen_enemies) == 1:
            first_started.set()
            await release_first.wait()

    monkeypatch.setattr(state.agent, "prewarm_draft_matchups", _fake_prewarm)

    draft1 = DraftState(
        source="lcu",
        gameflow_phase="ChampSelect",
        game_mode="draft",
        local_role="MIDDLE",
        their_team=[
            DraftSlot(
                cell_id=5,
                assigned_role="MIDDLE",
                display_label="Enemy 1",
                champion_id=238,
                champion_name="Zed",
                locked_in=True,
            )
        ],
    )
    draft2 = DraftState(
        source="lcu",
        gameflow_phase="ChampSelect",
        game_mode="draft",
        local_role="MIDDLE",
        their_team=[
            DraftSlot(
                cell_id=5,
                assigned_role="MIDDLE",
                display_label="Enemy 1",
                champion_id=157,
                champion_name="Yasuo",
                locked_in=True,
            )
        ],
    )

    try:
        state._schedule_matchup_prewarm(draft1)
        await asyncio.wait_for(first_started.wait(), timeout=2.0)

        # Queued while first prewarm is still running — must drain instead of dropping
        state._schedule_matchup_prewarm(draft2)
        assert state._pending_matchup_prewarm_draft is not None

        release_first.set()
        assert state._matchup_prewarm_task is not None
        await asyncio.wait_for(state._matchup_prewarm_task, timeout=2.0)

        assert seen_enemies == [238, 157]
        assert state._pending_matchup_prewarm_draft is None
    finally:
        await state.shutdown()
