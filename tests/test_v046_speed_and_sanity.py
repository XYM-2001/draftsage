"""Regression tests for v0.4.6 LLM latency optimizations, strict turn-only gating, and sanity fixes."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from draftsage.agent.draft_agent import DRAFT_SYSTEM_INSTRUCTION, DraftAdvisorAgent
from draftsage.api.app import AppStateContainer, create_app
from draftsage.config import AppConfig, ProviderConfig, SecretStore
from draftsage.llm.providers.antigravity_cli import AntigravityCliProvider
from draftsage.llm.providers.base import LLMCallResult, LLMProvider, ProviderUnavailableError
from draftsage.llm.providers.gemini_api import GeminiApiProvider
from draftsage.llm.providers.heuristic import StatisticalFallbackProvider
from draftsage.llm.router import LLMRouter
from draftsage.llm.schemas import (
    ChampionRecommendation,
    DraftRecommendationPayload,
    TokenUsage,
    compact_llm_json_schema,
)
from draftsage.services.ddragon import DataDragonService
from draftsage.services.draft_simulator import DraftSimulator
from draftsage.services.lcu_watcher import (
    LcuWatcher,
    _compute_auto_push_turn_key,
    parse_champ_select_session,
)
from draftsage.services.opgg_mcp import ChampionMetaStats, MatchupEdge, OpggMcpClient, SynergyEdge
from draftsage.services.riot_api import build_demo_player_profile


def _valid_compact_json(champs: list[str] | None = None, turn_type: str = "pick") -> str:
    picks = champs or ["Galio", "Vex", "Ahri"]
    return json.dumps(
        {
            "turn_type": turn_type,
            "strategic_summary": "Fast targeted draft answer.",
            "team_comp_gap": "Balanced damage and engage.",
            "recommendations": [
                {
                    "rank": i + 1,
                    "champion_name": name,
                    "tag": "Top Counter" if i == 0 else "Meta Pick",
                    "confidence_score": 92 - i * 3,
                    "rationale": f"Strong choice {name}.",
                    "synergy_notes": ["Team combo"],
                    "counter_notes": ["Lane edge"],
                    "tradeoff": "Cooldown window.",
                }
                for i, name in enumerate(picks)
            ],
        }
    )


def _session_payload(
    *,
    phase: str = "BAN_PICK",
    local_cell: int = 2,
    active_actor: int | None = 2,
    active_type: str = "pick",
    active_action_id: int = 10,
    my_picks: dict[int, int] | None = None,
    my_hovers: dict[int, int] | None = None,
    their_picks: dict[int, int] | None = None,
    my_bans: list[int] | None = None,
    their_bans: list[int] | None = None,
    extra_ban_actions: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    my_picks = my_picks or {}
    my_hovers = my_hovers or {}
    their_picks = their_picks or {}
    my_bans = my_bans or []
    their_bans = their_bans or []
    roles = ["top", "jungle", "middle", "bottom", "utility"]

    my_team = [
        {
            "cellId": i,
            "assignedPosition": roles[i],
            "championId": my_picks.get(i, 0),
            "championPickIntent": my_hovers.get(i, 0),
        }
        for i in range(5)
    ]
    their_team = [
        {
            "cellId": 5 + i,
            "assignedPosition": "",
            "championId": their_picks.get(5 + i, 0),
            "championPickIntent": 0,
        }
        for i in range(5)
    ]

    actions: list[list[dict[str, Any]]] = []
    if extra_ban_actions:
        actions.append(extra_ban_actions)
    if active_actor is not None:
        actions.append(
            [
                {
                    "id": active_action_id,
                    "actorCellId": active_actor,
                    "type": active_type,
                    "isInProgress": True,
                    "completed": False,
                    "championId": 0,
                }
            ]
        )

    return {
        "localPlayerCellId": local_cell,
        "timer": {"phase": phase, "adjustedTimeLeftInPhase": 26000},
        "myTeam": my_team,
        "theirTeam": their_team,
        "actions": actions,
        "bans": {"myTeamBans": my_bans, "theirTeamBans": their_bans},
    }


@pytest.mark.asyncio
async def test_gemini_provider_reuses_client_and_uses_native_async_fast_config(monkeypatch: pytest.MonkeyPatch) -> None:
    created_clients: list[Any] = []
    captured_kwargs: list[dict[str, Any]] = []
    closed_count = {"aio": 0}

    class _FakeAsyncInteractions:
        async def create(self, **kwargs: Any) -> Any:
            captured_kwargs.append(kwargs)
            return SimpleNamespace(
                output_text=_valid_compact_json(),
                usage=SimpleNamespace(input_tokens=400, output_tokens=180, total_tokens=580),
            )

    class _FakeAio:
        def __init__(self) -> None:
            self.interactions = _FakeAsyncInteractions()

        async def aclose(self) -> None:
            closed_count["aio"] += 1

    class _FakeClient:
        def __init__(self, **kwargs: Any) -> None:
            self.init_kwargs = kwargs
            self.aio = _FakeAio()
            created_clients.append(self)

    import google.genai as genai_mod

    monkeypatch.setattr(genai_mod, "Client", _FakeClient)
    secrets = SecretStore()
    secrets.set_runtime("GEMINI_API_KEY", "key-1")
    provider = GeminiApiProvider(ProviderConfig(model="gemini-4-hydrogen", timeout_seconds=16.0), secrets)

    r1 = await provider.generate_recommendations("sys", "user1", {})
    r2 = await provider.generate_recommendations("sys", "user2", {})

    assert r1.payload.recommendations[0].champion_name == "Galio"
    assert r2.payload.recommendations[0].champion_name == "Galio"
    # Persistent client reused across turns (no cold TLS handshake per turn!)
    assert len(created_clients) == 1
    assert len(captured_kwargs) == 2
    assert captured_kwargs[0]["store"] is False
    gen_cfg = captured_kwargs[0]["generation_config"]
    assert gen_cfg["thinking_level"] == "minimal"
    assert gen_cfg["thinking_summaries"] == "none"
    assert gen_cfg["max_output_tokens"] == 650

    # Changing API key cleanly replaces cached client; aclose() closes aio client
    secrets.set_runtime("GEMINI_API_KEY", "key-2")
    await provider.generate_recommendations("sys", "user3", {})
    assert len(created_clients) == 2
    await provider.aclose()
    assert closed_count["aio"] >= 1


@pytest.mark.asyncio
async def test_antigravity_cli_fast_flags_empty_cwd_and_legacy_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    invocations: list[tuple[tuple[str, ...], str | None]] = []

    class _FakeProc:
        def __init__(self, returncode: int, stdout: bytes, stderr: bytes) -> None:
            self.returncode = returncode
            self._stdout = stdout
            self._stderr = stderr

        async def communicate(self, _stdin: bytes | None = None) -> tuple[bytes, bytes]:
            return self._stdout, self._stderr

        def kill(self) -> None:
            pass

        async def wait(self) -> int:
            return self.returncode

    async def _fake_exec(*cmd: str, **kwargs: Any) -> _FakeProc:
        invocations.append((cmd, kwargs.get("cwd")))
        if "usage" in cmd:
            return _FakeProc(0, json.dumps({"remaining_percent": 80}).encode("utf-8"), b"")
        # Simulate an older agy binary rejecting --effort on the first attempt
        if "--effort" in cmd:
            return _FakeProc(2, b"", b"error: unknown option '--effort'")
        envelope = {
            "status": "SUCCESS",
            "structured_output": json.loads(_valid_compact_json()),
            "usage": {"input_tokens": 350, "output_tokens": 170, "total_tokens": 520},
        }
        return _FakeProc(0, json.dumps(envelope).encode("utf-8"), b"")

    monkeypatch.setattr("draftsage.llm.providers.antigravity_cli.shutil.which", lambda _n: "/usr/bin/agy")
    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_exec)

    provider = AntigravityCliProvider(ProviderConfig(model="gemini-4-hydrogen-low", timeout_seconds=20.0))
    res1 = await provider.generate_recommendations("sys", "prompt1", {})
    assert res1.payload.recommendations[0].champion_name == "Galio"

    # First prompt call used --effort low, --disable-slash-commands, NO --mode plan, and empty temp cwd
    prompt_calls = [item for item in invocations if "-p" in item[0]]
    assert len(prompt_calls) == 2  # initial with fast flags -> legacy retry without fast flags
    first_cmd, first_cwd = prompt_calls[0]
    assert "--effort" in first_cmd and "low" in first_cmd
    assert "--disable-slash-commands" in first_cmd
    assert "--mode" not in first_cmd
    assert first_cwd is not None and Path(first_cwd).is_dir()
    assert [p.name for p in Path(first_cwd).iterdir()] == ["schema.json"]

    # Second turn remembers legacy CLI lacks fast flags and succeeds on 1st attempt!
    res2 = await provider.generate_recommendations("sys", "prompt2", {})
    assert res2.payload.recommendations[0].champion_name == "Galio"
    prompt_calls_after = [item for item in invocations if "-p" in item[0]]
    assert len(prompt_calls_after) == 3
    assert "--effort" not in prompt_calls_after[2][0]

    scratch_path = Path(first_cwd)
    await provider.aclose()
    assert not scratch_path.exists()


@pytest.mark.asyncio
async def test_strict_turn_only_blocks_planning_waiting_finalization_and_late_ai_push(tmp_path: Path) -> None:
    dd = DataDragonService()

    # Even if Riot sends a stray isInProgress=True during PLANNING or FINALIZATION, parse enforces is_my_turn=False
    stray_planning = parse_champ_select_session(
        _session_payload(phase="PLANNING", local_cell=2, active_actor=2, active_type="ban"),
        ddragon=dd,
        source="lcu",
    )
    assert stray_planning.is_my_turn is False
    assert stray_planning.turn_action_type is None

    stray_final = parse_champ_select_session(
        _session_payload(phase="FINALIZATION", local_cell=2, active_actor=2, active_type="pick"),
        ddragon=dd,
        source="lcu",
    )
    assert stray_final.is_my_turn is False
    assert stray_final.turn_action_type is None

    # Test late background AI push guard + /api/draft/live strict turn-only rule
    cfg = AppConfig()
    cfg.opgg.mcp_url = "http://127.0.0.1:1/unreachable"
    cfg.llm.provider_order = ["gemini_api", "statistical_fallback"]
    cfg.llm.providers["antigravity_cli"].enabled = False
    cfg.llm.providers["gemini_api"].enabled = True

    app = create_app(config=cfg, secrets=SecretStore(), cache_path=tmp_path / "strict_turn.db", start_lcu=False)
    state: AppStateContainer = app.state.container
    state.opgg._live_fail_until = 9999999999.0
    state.current_profile = build_demo_player_profile(state.ddragon, preferred_role="MIDDLE")

    broadcasts: list[tuple[str, Any]] = []

    async def _capture(evt: str, payload: Any) -> None:
        broadcasts.append((evt, payload))

    state.ws_manager.broadcast = _capture  # type: ignore[method-assign]

    gate = asyncio.Event()

    class _GatedGemini(LLMProvider):
        provider_id = "gemini_api"
        display_name = "Gated Gemini"

        async def check_availability(self) -> tuple[bool, str]:
            return (True, "ready")

        async def generate_recommendations(self, system_instruction: str, user_prompt: str, context: dict[str, Any]) -> LLMCallResult:
            await gate.wait()
            fb = await StatisticalFallbackProvider().generate_recommendations(system_instruction, user_prompt, context)
            return LLMCallResult(payload=fb.payload, provider_id=self.provider_id, model_used="gemini-4-hydrogen")

    state.router.register_provider(_GatedGemini())

    # Active ban turn starts -> instant pushes, background AI waits on gate
    my_ban = parse_champ_select_session(
        _session_payload(phase="BAN_PICK", local_cell=2, active_actor=2, active_type="ban", active_action_id=5),
        ddragon=state.ddragon,
        source="lcu",
    )
    await state._handle_lcu_update(my_ban, auto_push=True)
    assert state.latest_recommendation is not None
    assert state._bg_llm_task is not None

    # Turn ends (waiting for teammate) -> cancels background LLM & clears latest_recommendation immediately!
    waiting = parse_champ_select_session(
        _session_payload(phase="BAN_PICK", local_cell=2, active_actor=0, active_type="pick", active_action_id=10),
        ddragon=state.ddragon,
        source="lcu",
    )
    await state._handle_lcu_update(waiting, auto_push=False)
    gate.set()
    await asyncio.sleep(0.05)
    assert state.latest_recommendation is None
    assert any(evt == "recommendation_cleared" for evt, _ in broadcasts)
    assert not any(evt == "recommendation_pushed" and p.get("provider_used") == "gemini_api" for evt, p in broadcasts)

    # /api/draft/live when in ChampSelect but NOT your turn must return latest_recommendation=None
    async def _mock_poll(*_a: Any, **_kw: Any):
        return waiting

    state.lcu_watcher.poll_once = _mock_poll  # type: ignore[method-assign]
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as ac:
        resp = await ac.post("/api/draft/live")
    assert resp.status_code == 200
    assert resp.json()["latest_recommendation"] is None
    await state.shutdown()


@pytest.mark.asyncio
async def test_ban_phase_simultaneous_bans_keep_llm_running_and_live_sanitize_swaps_banned_champ(tmp_path: Path) -> None:
    dd = DataDragonService()
    ban_t0 = parse_champ_select_session(
        _session_payload(phase="BAN_PICK", local_cell=2, active_actor=2, active_type="ban", active_action_id=5),
        ddragon=dd,
        source="lcu",
    )
    ban_t1 = parse_champ_select_session(
        _session_payload(
            phase="BAN_PICK",
            local_cell=2,
            active_actor=2,
            active_type="ban",
            active_action_id=5,
            my_bans=[238, 157],  # Teammates banned Zed & Yasuo simultaneously!
            their_bans=[517, 122],  # Enemies banned Sylas & Darius simultaneously!
        ),
        ddragon=dd,
        source="lcu",
    )
    # Simultaneous teammate/enemy bans MUST NOT change turn_key or cancel your in-flight ban LLM!
    assert _compute_auto_push_turn_key(ban_t0) == _compute_auto_push_turn_key(ban_t1)

    # Verify sanitize_live_unavailable swaps out ONLY Zed (newly banned) while keeping other AI bans intact
    cfg = AppConfig()
    cfg.opgg.mcp_url = "http://127.0.0.1:1/unreachable"
    cfg.llm.provider_order = ["gemini_api", "statistical_fallback"]
    router = LLMRouter(cfg, SecretStore())
    opgg = OpggMcpClient(mcp_url="http://127.0.0.1:1/unreachable")
    opgg._live_fail_until = 9999999999.0
    agent = DraftAdvisorAgent(dd, opgg, router)
    profile = build_demo_player_profile(dd, preferred_role="MIDDLE")

    class _BanMock(LLMProvider):
        provider_id = "gemini_api"
        display_name = "Ban Mock"

        async def check_availability(self) -> tuple[bool, str]:
            return (True, "ready")

        async def generate_recommendations(self, system_instruction: str, user_prompt: str, context: dict[str, Any]) -> LLMCallResult:
            payload = DraftRecommendationPayload(
                turn_type="ban",
                strategic_summary="Deny high-WR threats.",
                team_comp_gap="Protect lane.",
                recommendations=[
                    ChampionRecommendation(rank=1, champion_name="Zed", tag="High Threat", confidence_score=93, rationale="Snowball assassin."),
                    ChampionRecommendation(rank=2, champion_name="LeBlanc", tag="Lane Threat", confidence_score=89, rationale="Burst roam."),
                    ChampionRecommendation(rank=3, champion_name="Katarina", tag="Reset Threat", confidence_score=86, rationale="Skirmish snowball."),
                ],
            )
            return LLMCallResult(payload=payload, provider_id=self.provider_id, model_used="gemini-4-hydrogen")

    router.register_provider(_BanMock())
    ai_rec = await agent.recommend_with_llm(ban_t0, profile)
    assert [r.champion_name for r in ai_rec.recommendations] == ["Zed", "LeBlanc", "Katarina"]

    # Now Zed was banned by a teammate 1 second before ai_rec landed -> sanitize replaces Zed cleanly!
    sanitized = await agent.sanitize_live_unavailable(ai_rec, ban_t1, profile)
    names = [r.champion_name for r in sanitized.recommendations]
    assert "Zed" not in names
    assert "Yasuo" not in names
    assert "Sylas" not in names
    assert "LeBlanc" in names and "Katarina" in names
    assert len(names) >= 3
    assert [r.rank for r in sanitized.recommendations] == list(range(1, len(names) + 1))

    await opgg.aclose()
    await router.aclose()


def test_pick_phase_hover_to_lock_preserves_llm_while_unexpected_lock_refreshes() -> None:
    dd = DataDragonService()
    # Turn begins: Ally 1 (cell 1) is ALREADY hovering Jarvan IV (59)
    pick_start = parse_champ_select_session(
        _session_payload(
            phase="BAN_PICK",
            local_cell=2,
            active_actor=2,
            active_type="pick",
            active_action_id=12,
            my_hovers={1: 59},
            their_picks={7: 517},
        ),
        ddragon=dd,
        source="lcu",
    )
    ally_slot = next(s for s in pick_start.my_team if s.cell_id == 1)
    assert ally_slot.intent_champion_id == 59

    known_intents = {
        s.cell_id: (s.champion_id or s.intent_champion_id)
        for s in pick_start.my_team
        if not s.is_self and (s.champion_id > 0 or s.intent_champion_id > 0)
    }
    base_key = _compute_auto_push_turn_key(pick_start, known_intents)

    # 1. Ally 1 locks Jarvan IV (the exact champ they were already hovering) -> key MUST stay identical!
    ally_locked_same = parse_champ_select_session(
        _session_payload(
            phase="BAN_PICK",
            local_cell=2,
            active_actor=2,
            active_type="pick",
            active_action_id=12,
            my_picks={1: 59},
            their_picks={7: 517},
        ),
        ddragon=dd,
        source="lcu",
    )
    assert _compute_auto_push_turn_key(ally_locked_same, known_intents) == base_key

    # 2. Ally 1 browses other hovers without locking -> key MUST stay identical!
    ally_browsing = parse_champ_select_session(
        _session_payload(
            phase="BAN_PICK",
            local_cell=2,
            active_actor=2,
            active_type="pick",
            active_action_id=12,
            my_hovers={1: 64},
            their_picks={7: 517},
        ),
        ddragon=dd,
        source="lcu",
    )
    assert _compute_auto_push_turn_key(ally_browsing, known_intents) == base_key

    # 3. Ally 1 switches and LOCKS Lee Sin (64 != 59) -> key MUST change to trigger refresh!
    ally_locked_different = parse_champ_select_session(
        _session_payload(
            phase="BAN_PICK",
            local_cell=2,
            active_actor=2,
            active_type="pick",
            active_action_id=12,
            my_picks={1: 64},
            their_picks={7: 517},
        ),
        ddragon=dd,
        source="lcu",
    )
    assert _compute_auto_push_turn_key(ally_locked_different, known_intents) != base_key

    # 4. Enemy locks a new champion -> key MUST change!
    enemy_locked = parse_champ_select_session(
        _session_payload(
            phase="BAN_PICK",
            local_cell=2,
            active_actor=2,
            active_type="pick",
            active_action_id=12,
            my_hovers={1: 59},
            their_picks={7: 517, 5: 266},
        ),
        ddragon=dd,
        source="lcu",
    )
    assert _compute_auto_push_turn_key(enemy_locked, known_intents) != base_key


@pytest.mark.asyncio
async def test_prewarm_draft_matchups_eliminates_stage2_opgg_waits() -> None:
    dd = DataDragonService()

    class _CountingOpgg(OpggMcpClient):
        def __init__(self) -> None:
            super().__init__(mcp_url="http://127.0.0.1:1/unreachable")
            self._live_fail_until = 9999999999.0
            self.analysis_fetches: list[tuple[str, str]] = []
            self.synergy_fetches: list[tuple[str, str, str]] = []

        async def get_champion_analysis(self, champion_name: str, position: str, **_kw: Any) -> ChampionMetaStats | None:
            self.analysis_fetches.append((champion_name, position))
            stat = ChampionMetaStats(
                champion_name=champion_name,
                role=position,
                win_rate=51.0,
                pick_rate=8.0,
                weak_against=[MatchupEdge(opponent="Galio", win_rate=45.0, delta=-5.0)],
            )
            mem_key = f"{champion_name.lower()}:{position.upper()}:{self.tier}"
            self._mem_champ_analysis[mem_key] = (9999999999.0, stat)
            return stat

        async def get_champion_synergies(self, champion_name: str, position: str, partner_position: str = "", **_kw: Any) -> list[SynergyEdge]:
            self.synergy_fetches.append((champion_name, position, partner_position))
            edges = [SynergyEdge(ally="Galio", win_rate=56.0, synergy_delta=4.0)]
            mem_key = f"{champion_name.lower()}:{position.upper()}:{partner_position.upper()}"
            self._mem_synergies[mem_key] = (9999999999.0, edges)
            return edges

    opgg = _CountingOpgg()
    cfg = AppConfig()
    cfg.llm.provider_order = ["statistical_fallback"]
    router = LLMRouter(cfg, SecretStore())
    agent = DraftAdvisorAgent(dd, opgg, router)
    profile = build_demo_player_profile(dd, preferred_role="MIDDLE")

    # Waiting turn: enemy Sylas (517) + ally Jarvan IV (59) already revealed
    waiting_draft = parse_champ_select_session(
        _session_payload(
            phase="BAN_PICK",
            local_cell=2,
            active_actor=0,
            active_type="pick",
            my_picks={1: 59},
            their_picks={7: 517},
        ),
        ddragon=dd,
        source="lcu",
    )
    await agent.prewarm_draft_matchups(waiting_draft)
    assert len(opgg.analysis_fetches) >= 1
    assert len(opgg.synergy_fetches) >= 1

    # Reset counters -> now player's pick turn begins! Stage 2 should make 0 live OP.GG fetches!
    opgg.analysis_fetches.clear()
    opgg.synergy_fetches.clear()
    my_turn = parse_champ_select_session(
        _session_payload(
            phase="BAN_PICK",
            local_cell=2,
            active_actor=2,
            active_type="pick",
            my_picks={1: 59},
            their_picks={7: 517},
        ),
        ddragon=dd,
        source="lcu",
    )
    await agent.recommend_with_llm(my_turn, profile)
    assert opgg.analysis_fetches == []
    assert opgg.synergy_fetches == []
    await opgg.aclose()
    await router.aclose()


@pytest.mark.asyncio
async def test_router_arebuild_closes_old_providers_and_transient_unavailable_enables_cache_hits() -> None:
    cfg = AppConfig()
    cfg.llm.provider_order = ["antigravity_cli", "gemini_api", "statistical_fallback"]
    router = LLMRouter(cfg, SecretStore(), enable_response_cache=True)

    closed_ids: list[str] = []

    class _UnavailableAgy(LLMProvider):
        provider_id = "antigravity_cli"
        display_name = "Missing Agy"

        def __init__(self) -> None:
            self.calls = 0

        async def check_availability(self) -> tuple[bool, str]:
            return (False, "Antigravity CLI ('agy') not found on PATH.")

        async def generate_recommendations(self, system_instruction: str, user_prompt: str, context: dict[str, Any]) -> LLMCallResult:
            self.calls += 1
            raise ProviderUnavailableError("Antigravity CLI ('agy') not found on PATH.")

        async def aclose(self) -> None:
            closed_ids.append(self.provider_id)

    class _WorkingGemini(LLMProvider):
        provider_id = "gemini_api"
        display_name = "Working Gemini"

        def __init__(self) -> None:
            self.calls = 0

        async def check_availability(self) -> tuple[bool, str]:
            return (True, "Ready")

        async def generate_recommendations(self, system_instruction: str, user_prompt: str, context: dict[str, Any]) -> LLMCallResult:
            self.calls += 1
            payload = DraftRecommendationPayload(
                turn_type="pick",
                strategic_summary="Fast pick.",
                team_comp_gap="Balanced.",
                recommendations=[
                    ChampionRecommendation(rank=1, champion_name="Galio", tag="Counter", confidence_score=92, rationale="Wins."),
                    ChampionRecommendation(rank=2, champion_name="Vex", tag="Anti-Dive", confidence_score=88, rationale="Fears."),
                    ChampionRecommendation(rank=3, champion_name="Ahri", tag="Safe", confidence_score=85, rationale="Safe."),
                ],
            )
            return LLMCallResult(
                payload=payload,
                provider_id=self.provider_id,
                model_used="gemini-4-hydrogen",
                usage=TokenUsage(input_tokens=400, output_tokens=200, total_tokens=600),
            )

        async def aclose(self) -> None:
            closed_ids.append(self.provider_id)

    agy = _UnavailableAgy()
    gem = _WorkingGemini()
    router.register_provider(agy)
    router.register_provider(gem)

    # 1st call: agy unavailable -> fails over to gemini_api and puts agy in transient cooldown
    res1, evts1 = await router.route_recommendation("sys", "same-board", {"turn_type": "pick"})
    assert res1.provider_id == "gemini_api"
    assert agy.calls == 1 and gem.calls == 1
    assert any(e.from_provider == "antigravity_cli" and e.reason == "provider_unavailable" for e in evts1)

    # 2nd identical call: skips agy in 0ms AND hits semantic cache on gemini_api!
    res2, evts2 = await router.route_recommendation("sys", "same-board", {"turn_type": "pick"})
    assert res2.provider_id == "gemini_api"
    assert res2.usage.cached is True
    assert agy.calls == 1 and gem.calls == 1
    assert evts2 == []

    # Rebuilding providers asynchronously MUST close all replaced providers cleanly
    await router.arebuild_providers()
    assert "antigravity_cli" in closed_ids
    assert "gemini_api" in closed_ids
    await router.aclose()


@pytest.mark.asyncio
async def test_prompt_shortlist_capped_at_11_and_compact_budget() -> None:
    dd = DataDragonService()
    sim = DraftSimulator(dd)
    profile = build_demo_player_profile(dd, preferred_role="MIDDLE")
    cfg = AppConfig()
    cfg.llm.provider_order = ["statistical_fallback"]
    opgg = OpggMcpClient(mcp_url="http://127.0.0.1:1/unreachable")
    opgg._live_fail_until = 9999999999.0
    agent = DraftAdvisorAgent(dd, opgg, LLMRouter(cfg, SecretStore()))

    draft = sim.select_scenario("mid_ranked_draft", 2)
    prep = await agent._prepare_context(draft, profile, enrich_live_matchups=False)
    prompt_str = agent._build_user_prompt(prep["context"], profile)
    prompt_data = json.loads(prompt_str)

    assert len(prompt_data["cands"]) <= 11
    schema_len = len(json.dumps(compact_llm_json_schema(), separators=(",", ":")))
    total_chars = len(DRAFT_SYSTEM_INSTRUCTION) + len(prompt_str) + schema_len
    assert total_chars < 4800, f"Prompt + system + schema too large: {total_chars} chars"
    await opgg.aclose()
