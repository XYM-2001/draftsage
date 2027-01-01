"""Regression tests for v0.5.1 Antigravity CLI persistent stream worker, prewarm lifecycle, and UI/API failure surfacing."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import pytest

from draftsage.api.app import AppStateContainer, create_app
from draftsage.config import AppConfig, ProviderConfig, SecretStore
from draftsage.llm.providers.antigravity_cli import AntigravityCliProvider
from draftsage.llm.providers.base import LLMCallResult, LLMProvider, ProviderUnavailableError
from draftsage.llm.router import LLMRouter
from draftsage.services.lcu_watcher import parse_champ_select_session
from draftsage.services.riot_api import build_demo_player_profile


def _valid_compact_json(champs: list[str] | None = None, turn_type: str = "pick") -> str:
    picks = champs or ["Galio", "Orianna", "Ahri"]
    return json.dumps(
        {
            "turn_type": turn_type,
            "strategic_summary": "Targeted teamfight and lane matchup edge.",
            "team_comp_gap": "Reliable engage and AP control.",
            "recommendations": [
                {
                    "rank": i + 1,
                    "champion_name": name,
                    "tag": "Top Counter" if i == 0 else "Meta Pick",
                    "confidence_score": 92 - i * 3,
                    "rationale": f"Strong synergy and matchup for {name}.",
                    "synergy_notes": ["Engage follow-up"],
                    "counter_notes": ["Wins mid priority"],
                    "tradeoff": "Play around cooldowns.",
                }
                for i, name in enumerate(picks)
            ],
        }
    )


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


class _FakeStreamProcess:
    def __init__(
        self,
        cmd: tuple[Any, ...],
        *,
        pid: int = 41000,
        usage_sequence: list[dict[str, int]] | None = None,
        fail_stream: bool = False,
        stream_fail_delay: float = 0.0,
        stream_stderr: bytes = b"",
        hang_stream: bool = False,
        oneshot_delay: float = 0.0,
        oneshot_stdout: bytes | None = None,
    ) -> None:
        self.cmd = [str(c) for c in cmd]
        self.pid = pid
        self.returncode: int | None = None
        self.killed = False
        self.terminated = False
        self.waited = False
        self._usage_sequence = list(usage_sequence or [])
        self._turn_idx = 0
        self._hang_stream = hang_stream
        self._oneshot_delay = oneshot_delay
        self._oneshot_stdout = oneshot_stdout
        self._fail_stream = fail_stream
        self._stream_fail_delay = stream_fail_delay

        self.stdout = _FakeReader(eof_when_empty=fail_stream and stream_fail_delay <= 0)
        self.stderr = _FakeReader(eof_when_empty=True)
        if stream_stderr:
            self.stderr.feed(stream_stderr)

        def _handle_stdin(data: bytes) -> None:
            if self._hang_stream:
                return
            for raw_line in data.decode("utf-8").splitlines():
                raw_line = raw_line.strip()
                if not raw_line:
                    continue
                msg = json.loads(raw_line)
                if msg.get("event") != "user":
                    continue
                if self._fail_stream:
                    async def _fail_later() -> None:
                        if self._stream_fail_delay > 0:
                            await asyncio.sleep(self._stream_fail_delay)
                        self.returncode = 2
                        self.stdout.feed(b"")

                    if self._stream_fail_delay > 0:
                        asyncio.get_running_loop().create_task(_fail_later())
                    else:
                        self.returncode = 2
                        self.stdout.feed(b"")
                    return

                idx = self._turn_idx
                self._turn_idx += 1
                usage = (
                    self._usage_sequence[idx]
                    if idx < len(self._usage_sequence)
                    else {
                        "input_tokens": 100 * (idx + 1),
                        "output_tokens": 40 * (idx + 1),
                        "total_tokens": 140 * (idx + 1),
                    }
                )
                payload_obj = json.loads(_valid_compact_json())
                event = {
                    "event": "result",
                    "result": {
                        "status": "SUCCESS",
                        "structured_output": payload_obj,
                        "usage": usage,
                    },
                }
                self.stdout.feed((json.dumps(event) + "\n").encode("utf-8"))

        self.stdin = _FakeWriter(on_write=_handle_stdin)
        if self._fail_stream and self._stream_fail_delay <= 0:
            self.returncode = 2

    async def communicate(self, input: bytes | None = None) -> tuple[bytes, bytes]:
        if self._oneshot_delay > 0:
            await asyncio.sleep(self._oneshot_delay)
        self.returncode = 0
        if self._oneshot_stdout is not None:
            return self._oneshot_stdout, b""
        envelope = {
            "status": "SUCCESS",
            "structured_output": json.loads(_valid_compact_json()),
            "usage": {"input_tokens": 120, "output_tokens": 45, "total_tokens": 165},
        }
        return json.dumps(envelope).encode("utf-8"), b""

    def kill(self) -> None:
        self.killed = True
        if self.returncode is None:
            self.returncode = -9
        self.stdout.feed(b"")

    def terminate(self) -> None:
        self.terminated = True
        if self.returncode is None:
            self.returncode = -15
        self.stdout.feed(b"")

    async def wait(self) -> int:
        self.waited = True
        if self.returncode is None:
            self.returncode = 0
        return self.returncode


@pytest.mark.asyncio
async def test_warm_stream_worker_prewarm_reuse_usage_delta_and_recycle(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    spawned: list[dict[str, Any]] = []
    usage_seq = [
        {"input_tokens": 100, "output_tokens": 40, "total_tokens": 140},
        {"input_tokens": 260, "output_tokens": 100, "total_tokens": 360},
        {"input_tokens": 360, "output_tokens": 140, "total_tokens": 500},
        {"input_tokens": 460, "output_tokens": 180, "total_tokens": 640},
        {"input_tokens": 110, "output_tokens": 45, "total_tokens": 155},
    ]

    async def _fake_exec(*cmd: Any, **kwargs: Any) -> _FakeStreamProcess:
        turn_slice = usage_seq[:4] if len(spawned) == 0 else usage_seq[4:]
        proc = _FakeStreamProcess(cmd, pid=41000 + len(spawned), usage_sequence=turn_slice)
        spawned.append({"cmd": [str(c) for c in cmd], "kwargs": kwargs, "proc": proc})
        return proc

    monkeypatch.setattr("shutil.which", lambda name: "/usr/local/bin/agy" if name == "agy" else None)
    monkeypatch.setattr("asyncio.create_subprocess_exec", _fake_exec)

    cfg = ProviderConfig(enabled=True, model="gemini-4-hydrogen-low", timeout_seconds=10.0)
    provider = AntigravityCliProvider(cfg)
    provider._scratch_dir = tmp_path

    # Prewarm starts a single persistent worker before any draft turn
    await provider.prewarm()
    assert len(spawned) == 1
    first_cmd = spawned[0]["cmd"]
    first_kwargs = spawned[0]["kwargs"]
    assert "--input-format" in first_cmd and "stream-json" in first_cmd
    assert "--output-format" in first_cmd
    assert "--json-schema" in first_cmd
    assert "--effort" in first_cmd and "low" in first_cmd
    assert first_kwargs["stdin"] == asyncio.subprocess.PIPE
    assert first_kwargs["env"]["AGY_CLI_DISABLE_AUTO_UPDATE"] == "true"

    # Turns 1..4 reuse the same prewarmed process and subtract cumulative usage
    res1 = await provider.generate_recommendations("sys", "user turn 1", {"turn_type": "pick"})
    assert len(spawned) == 1
    assert res1.usage.input_tokens == 100
    assert res1.usage.output_tokens == 40
    assert res1.usage.total_tokens == 140

    res2 = await provider.generate_recommendations("sys", "user turn 2", {"turn_type": "pick"})
    assert len(spawned) == 1
    assert res2.usage.input_tokens == 160
    assert res2.usage.output_tokens == 60
    assert res2.usage.total_tokens == 220

    await provider.generate_recommendations("sys", "user turn 3", {"turn_type": "pick"})
    await provider.generate_recommendations("sys", "user turn 4", {"turn_type": "pick"})
    assert len(spawned) == 1

    # Turn 5 recycles after _MAX_STREAM_TURNS (= 4) on turn 4 stop, spawning worker #2
    res5 = await provider.generate_recommendations("sys", "user turn 5", {"turn_type": "pick"})
    assert len(spawned) == 2
    assert spawned[0]["proc"].killed or spawned[0]["proc"].terminated or spawned[0]["proc"].stdin.is_closing()
    assert res5.usage.input_tokens == 110
    assert res5.usage.output_tokens == 45

    await provider.stop_warm_worker()
    assert spawned[1]["proc"].killed or spawned[1]["proc"].terminated or spawned[1]["proc"].stdin.is_closing()


@pytest.mark.asyncio
async def test_stream_unsupported_falls_back_to_oneshot_with_devnull_and_shared_deadline(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[dict[str, Any]] = []

    async def _fake_exec(*cmd: Any, **kwargs: Any) -> _FakeStreamProcess:
        cmd_s = [str(c) for c in cmd]
        if "--input-format" in cmd_s:
            proc = _FakeStreamProcess(
                cmd,
                pid=42000,
                fail_stream=True,
                stream_stderr=b"unknown flag: --input-format\n",
            )
        else:
            proc = _FakeStreamProcess(cmd, pid=42001)
        calls.append({"cmd": cmd_s, "kwargs": kwargs, "proc": proc})
        return proc

    monkeypatch.setattr("shutil.which", lambda name: "/usr/local/bin/agy" if name == "agy" else None)
    monkeypatch.setattr("asyncio.create_subprocess_exec", _fake_exec)

    provider = AntigravityCliProvider(ProviderConfig(enabled=True, model="gemini-4-hydrogen-low", timeout_seconds=5.0))
    provider._scratch_dir = tmp_path

    res = await provider.generate_recommendations("sys", "user", {"turn_type": "pick"})
    assert res.payload.recommendations[0].champion_name == "Galio"
    assert len(calls) == 2
    assert "--input-format" in calls[0]["cmd"]
    assert "-p" in calls[1]["cmd"]
    assert calls[1]["kwargs"]["stdin"] == asyncio.subprocess.DEVNULL
    assert calls[1]["kwargs"]["env"]["AGY_CLI_DISABLE_AUTO_UPDATE"] == "true"

    # Second call goes straight to -p without retrying unsupported stream-json
    await provider.generate_recommendations("sys", "user 2", {"turn_type": "pick"})
    assert len(calls) == 3
    assert "-p" in calls[2]["cmd"]

    # Subtest B: shared deadline bounds fallback -p rather than granting a second full timeout
    deadline_calls: list[dict[str, Any]] = []

    async def _slow_fallback_exec(*cmd: Any, **kwargs: Any) -> _FakeStreamProcess:
        cmd_s = [str(c) for c in cmd]
        if "--input-format" in cmd_s:
            proc = _FakeStreamProcess(
                cmd,
                pid=43000,
                fail_stream=True,
                stream_fail_delay=0.15,
                stream_stderr=b"unknown flag: --input-format\n",
            )
        else:
            proc = _FakeStreamProcess(cmd, pid=43001, oneshot_delay=5.0)
        deadline_calls.append({"cmd": cmd_s, "kwargs": kwargs, "proc": proc})
        return proc

    monkeypatch.setattr("asyncio.create_subprocess_exec", _slow_fallback_exec)
    cfg2 = ProviderConfig(enabled=True, model="gemini-4-hydrogen-low")
    cfg2.timeout_seconds = 0.4
    provider2 = AntigravityCliProvider(cfg2)
    provider2._scratch_dir = tmp_path

    started = time.monotonic()
    with pytest.raises(ProviderUnavailableError, match="timed out"):
        await provider2.generate_recommendations("sys", "user slow", {"turn_type": "pick"})
    elapsed = time.monotonic() - started
    assert elapsed < 0.85
    assert len(deadline_calls) == 2
    assert deadline_calls[1]["proc"].killed or deadline_calls[1]["proc"].terminated

    # Subtest C: BrokenPipeError while writing/draining stdin still reads stderr and falls back to -p
    pipe_calls: list[list[str]] = []

    async def _broken_pipe_exec(*cmd: Any, **_kwargs: Any) -> _FakeStreamProcess:
        cmd_s = [str(c) for c in cmd]
        pipe_calls.append(cmd_s)
        if "--input-format" in cmd_s:
            proc = _FakeStreamProcess(
                cmd,
                pid=43100,
                fail_stream=True,
                stream_stderr=b"unknown flag: --input-format\n",
            )

            async def _broken_drain() -> None:
                raise BrokenPipeError("stream exited before stdin drain")

            proc.stdin.drain = _broken_drain  # type: ignore[method-assign]
            return proc
        return _FakeStreamProcess(cmd, pid=43101)

    monkeypatch.setattr("asyncio.create_subprocess_exec", _broken_pipe_exec)
    provider3 = AntigravityCliProvider(
        ProviderConfig(enabled=True, model="gemini-4-hydrogen-low", timeout_seconds=5.0)
    )
    provider3._scratch_dir = tmp_path
    res_pipe = await provider3.generate_recommendations("sys", "user broken pipe", {"turn_type": "pick"})
    assert res_pipe.payload.recommendations[0].champion_name == "Galio"
    assert len(pipe_calls) == 2
    assert "-p" in pipe_calls[1]


@pytest.mark.asyncio
async def test_antigravity_cli_terminates_process_on_timeout_and_cancellation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    procs: list[_FakeStreamProcess] = []

    async def _hung_stream_exec(*cmd: Any, **_kwargs: Any) -> _FakeStreamProcess:
        proc = _FakeStreamProcess(cmd, pid=44000 + len(procs), hang_stream=True)
        procs.append(proc)
        return proc

    monkeypatch.setattr("shutil.which", lambda name: "/usr/local/bin/agy" if name == "agy" else None)
    monkeypatch.setattr("asyncio.create_subprocess_exec", _hung_stream_exec)

    # 1) Timeout kills hung worker cleanly
    cfg1 = ProviderConfig(enabled=True, model="gemini-4-hydrogen-low")
    cfg1.timeout_seconds = 0.06
    provider = AntigravityCliProvider(cfg1)
    provider._scratch_dir = tmp_path
    with pytest.raises(ProviderUnavailableError, match="timed out"):
        await provider.generate_recommendations("sys", "user", {"turn_type": "pick"})
    assert procs[0].killed or procs[0].terminated

    # 2) CancelledError terminates active subprocess cleanly before propagating
    provider2 = AntigravityCliProvider(
        ProviderConfig(enabled=True, model="gemini-4-hydrogen-low", timeout_seconds=10.0)
    )
    provider2._scratch_dir = tmp_path
    task = asyncio.create_task(provider2.generate_recommendations("sys", "user", {"turn_type": "pick"}))
    await asyncio.sleep(0.03)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert procs[-1].killed or procs[-1].terminated


@pytest.mark.asyncio
async def test_router_prewarm_stop_and_short_timeout_cooldown() -> None:
    cfg = AppConfig()
    cfg.llm.provider_order = ["antigravity_cli", "gemini_api", "statistical_fallback"]
    router = LLMRouter(cfg, SecretStore())

    class _WarmMockProvider(LLMProvider):
        def __init__(self, provider_id: str) -> None:
            self.provider_id = provider_id
            self.display_name = provider_id
            self.prewarms = 0
            self.stops = 0

        async def check_availability(self) -> tuple[bool, str]:
            return (True, "ready")

        async def prewarm(self) -> None:
            self.prewarms += 1

        async def stop_warm_worker(self) -> None:
            self.stops += 1

        async def generate_recommendations(
            self, system_instruction: str, user_prompt: str, context: dict[str, Any]
        ) -> LLMCallResult:
            raise NotImplementedError

    agy = _WarmMockProvider("antigravity_cli")
    gemini = _WarmMockProvider("gemini_api")
    router.register_provider(agy)
    router.register_provider(gemini)

    await router.prewarm_primary_provider()
    assert agy.prewarms == 1
    assert gemini.prewarms == 0

    # Transient timeout cooldown should be 12s (and cooldown redirects prewarm to next eligible remote)
    router._mark_unavailable("antigravity_cli", "Antigravity CLI timed out after 20s")
    remaining = router._unavailable_until["antigravity_cli"] - time.time()
    assert 0 < remaining <= 12.1

    await router.prewarm_primary_provider()
    assert agy.prewarms == 1
    assert gemini.prewarms == 1

    await router.stop_warm_workers()
    assert agy.stops == 1
    assert gemini.stops == 1


@pytest.mark.asyncio
async def test_background_llm_error_clears_preliminary_and_broadcasts_status_and_prewarm_hooks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = AppConfig()
    cfg.opgg.mcp_url = "http://127.0.0.1:1/unreachable"
    cfg.llm.provider_order = ["antigravity_cli", "statistical_fallback"]
    cfg.llm.providers["antigravity_cli"].enabled = True
    cfg.llm.providers["gemini_api"].enabled = False
    cfg.llm.providers["statistical_fallback"].enabled = True

    app = create_app(config=cfg, secrets=SecretStore(), cache_path=tmp_path / "bg_err.db", start_lcu=False)
    state: AppStateContainer = app.state.container
    state.opgg._live_fail_until = 9999999999.0
    state.current_profile = build_demo_player_profile(state.ddragon, preferred_role="MIDDLE")

    broadcasts: list[tuple[str, Any]] = []

    async def _capture(evt: str, payload: Any) -> None:
        broadcasts.append((evt, payload))

    state.ws_manager.broadcast = _capture  # type: ignore[method-assign]

    prewarms = 0
    stops = 0

    class _FailingAgy(LLMProvider):
        provider_id = "antigravity_cli"
        display_name = "Antigravity CLI"

        async def check_availability(self) -> tuple[bool, str]:
            return (True, "ready")

        async def prewarm(self) -> None:
            nonlocal prewarms
            prewarms += 1

        async def stop_warm_worker(self) -> None:
            nonlocal stops
            stops += 1

        async def generate_recommendations(
            self, system_instruction: str, user_prompt: str, context: dict[str, Any]
        ) -> LLMCallResult:
            raise ProviderUnavailableError("agy stream stalled")

    state.router.register_provider(_FailingAgy())

    # 1) Entering ReadyCheck triggers LLM prewarming
    ready_draft = state.current_draft.model_copy(deep=True)
    ready_draft.source = "lcu"
    ready_draft.gameflow_phase = "ReadyCheck"
    await state._handle_lcu_update(ready_draft, auto_push=False)
    await asyncio.sleep(0.05)
    assert prewarms == 1

    # 2) Normal failover path: primary fails -> router pushes statistical_fallback with failover detail + clears preliminary
    payload = {
        "timer": {"phase": "BAN_PICK", "adjustedTimeLeftInPhase": 22000},
        "localPlayerCellId": 2,
        "myTeam": [
            {"cellId": i, "assignedPosition": r, "championId": 0, "championPickIntent": 0}
            for i, r in enumerate(["top", "jungle", "middle", "bottom", "utility"])
        ],
        "theirTeam": [
            {"cellId": 5 + i, "assignedPosition": "", "championId": 0, "championPickIntent": 0}
            for i in range(5)
        ],
        "actions": [[{"id": 5, "actorCellId": 2, "type": "ban", "championId": 0, "completed": False, "isInProgress": True}]],
        "bans": {"myTeamBans": [], "theirTeamBans": []},
    }
    my_ban = parse_champ_select_session(payload, ddragon=state.ddragon, source="lcu")
    await state._handle_lcu_update(my_ban, auto_push=True)
    if state._bg_llm_task:
        await asyncio.wait_for(state._bg_llm_task, timeout=2.0)

    assert state.latest_recommendation is not None
    assert state.latest_recommendation.is_preliminary is False
    assert state.latest_recommendation.provider_used == "statistical_fallback"
    assert state.latest_recommendation.failover_events
    assert "agy stream stalled" in state.latest_recommendation.failover_events[0].detail

    # 3) Unexpected exception inside background agent.recommend clears is_preliminary and broadcasts stop + provider_status
    broadcasts.clear()
    state.router.reset_exhaustion()

    async def _explode(*_a: Any, **_kw: Any) -> Any:
        raise RuntimeError("unexpected agent failure")

    monkeypatch.setattr(state.agent, "recommend_with_llm", _explode)
    my_pick = parse_champ_select_session(
        {
            **payload,
            "actions": [[{"id": 10, "actorCellId": 2, "type": "pick", "championId": 0, "completed": False, "isInProgress": True}]],
        },
        ddragon=state.ddragon,
        source="lcu",
    )
    await state._handle_lcu_update(my_pick, auto_push=True)
    if state._bg_llm_task:
        await asyncio.wait_for(state._bg_llm_task, timeout=2.0)

    assert state.latest_recommendation is not None
    assert state.latest_recommendation.is_preliminary is False
    stopped_events = [p for evt, p in broadcasts if evt == "ai_refinement_stopped"]
    assert stopped_events and "unexpected agent failure" in stopped_events[-1]["reason"]
    status_events = [p for evt, p in broadcasts if evt == "provider_status"]
    assert status_events

    # 4) Leaving ChampSelect triggers stop_warm_worker in background
    lobby_draft = state.current_draft.model_copy(deep=True)
    lobby_draft.source = "lcu"
    lobby_draft.gameflow_phase = "Lobby"
    lobby_draft.is_my_turn = False
    await state._handle_lcu_update(lobby_draft, auto_push=False)
    await asyncio.sleep(0.05)
    assert stops >= 1

    await state.shutdown()
    assert stops >= 2
