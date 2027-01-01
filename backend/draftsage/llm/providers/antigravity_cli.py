"""Google Antigravity CLI (`agy`) personal headless provider.

Invokes the official unmodified `agy` binary cleanly:
- Fast path: warm persistent headless stream worker (`--input-format stream-json --output-format stream-json`)
  pre-warmed during ReadyCheck / Champ Select with zero AI tokens spent until a Ban/Pick prompt arrives.
- Automatic fallback: one-shot headless mode (`agy -p ... --output-format json`) with `stdin=DEVNULL`
  when an older `agy` binary lacks stream-json flags.

Important Policy & Security Guarantees:
- NEVER reads, copies, or spoofs Antigravity OAuth tokens directly.
- Delegates cleanly to the user's own local `agy` binary for personal single-account use.
- Proactively checks `agy usage --json` (cached briefly to keep UI saves snappy) and detects
  quota exhaustion (`RESOURCE_EXHAUSTED`, quota errors, HTTP 429) so `LLMRouter` can immediately
  switch over to the Gemini API (`GEMINI_API_KEY`).
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from draftsage.config import ProviderConfig
from draftsage.llm.providers.base import (
    LLMCallResult,
    LLMProvider,
    ProviderUnavailableError,
    QuotaExhaustedError,
    looks_like_quota_error,
)
from draftsage.llm.schemas import (
    TokenUsage,
    compact_llm_json_schema,
    parse_llm_recommendation_payload,
)

_NO_TOOL_PREAMBLE = (
    "Direct compact JSON only. NO tools, search, shell, files, or MCP. Think briefly; reply immediately.\n"
)
_MAX_STREAM_TURNS = 4
_STREAM_IDLE_TTL = 420.0
_UNSUPPORTED_STREAM_TOKENS = (
    "input-format",
    "stream-json",
    "unknown flag",
    "unknown option",
    "flag provided but not defined",
    "unrecognized",
    "unexpected argument",
    "effort",
    "disable-slash-commands",
    "invalid model selection",
)


def _strip_json_fences(raw: str) -> str:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _parse_json_object(raw_response: str) -> Any:
    cleaned = _strip_json_fences(raw_response)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if 0 <= start < end:
            return json.loads(cleaned[start : end + 1])
        raise


class AntigravityCliProvider(LLMProvider):
    provider_id = "antigravity_cli"
    display_name = "Antigravity CLI (agy)"
    quota_note = (
        "Uses your local `agy` CLI account quota (personal single-account scripting). "
        "Automatically switches to Gemini API when Antigravity quota runs out."
    )

    def __init__(self, config: ProviderConfig) -> None:
        self.config = config
        self._quota_cache_pct: float | None = None
        self._quota_cache_ts: float = 0.0
        self._quota_refresh_task: asyncio.Task[float | None] | None = None
        self._schema_path: Path | None = None
        self._scratch_dir: Path | None = None
        self._supports_effort: bool = True
        self._supports_disable_slash: bool = True
        self._model_override: str | None = None
        self._supports_stream_json: bool = True
        self._stream_lock = asyncio.Lock()
        self._stream_gen: int = 0
        self._stream_proc: asyncio.subprocess.Process | None = None
        self._stream_stderr_task: asyncio.Task[None] | None = None
        self._stream_drain_task: asyncio.Task[None] | None = None
        self._idle_reap_task: asyncio.Task[None] | None = None
        self._stream_stderr_chunks: list[str] = []
        self._stream_turns: int = 0
        self._stream_last_used: float = 0.0
        self._stream_prev_usage: tuple[int, int, int, int] = (0, 0, 0, 0)

    @property
    def _supports_fast_flags(self) -> bool:
        return self._supports_effort and self._supports_disable_slash

    @_supports_fast_flags.setter
    def _supports_fast_flags(self, value: bool) -> None:
        flag = bool(value)
        self._supports_effort = flag
        self._supports_disable_slash = flag

    def _effective_model(self) -> str:
        return self._model_override or self.config.model

    def _fallback_helium_model(self) -> bool:
        cur = self._effective_model() or ""
        if cur.lower().startswith("gemini-helium-"):
            suffix = cur.split("-", 2)[2].lower()
            if suffix in {"low", "medium", "high", "xhigh"}:
                self._model_override = f"gemini-4-hydrogen-{suffix}"
                return True
        return False

    def _apply_flag_or_model_fallback(self, err_lower: str) -> bool:
        if "input-format" in err_lower or "stream-json" in err_lower:
            return False
        changed = False
        if "invalid model selection" in err_lower and self._fallback_helium_model():
            changed = True
        if "disable-slash-commands" in err_lower and self._supports_disable_slash:
            self._supports_disable_slash = False
            changed = True
        if "effort" in err_lower and self._supports_effort:
            self._supports_effort = False
            changed = True
        if not changed and "invalid model selection" in err_lower and self._supports_effort:
            self._supports_effort = False
            changed = True
        return changed

    def _get_scratch_dir(self) -> Path:
        """Isolated empty working directory so `agy` skips workspace indexing & file discovery."""
        if self._scratch_dir is not None and self._scratch_dir.is_dir():
            return self._scratch_dir
        self._scratch_dir = Path(tempfile.mkdtemp(prefix="draftsage_agy_"))
        return self._scratch_dir

    def _get_schema_path(self) -> Path:
        if self._schema_path is not None and self._schema_path.is_file():
            return self._schema_path
        schema_file = self._get_scratch_dir() / "schema.json"
        schema_file.write_text(
            json.dumps(compact_llm_json_schema(), separators=(",", ":")),
            encoding="utf-8",
        )
        self._schema_path = schema_file
        return self._schema_path

    @staticmethod
    def _subprocess_env() -> dict[str, str]:
        return {**os.environ, "AGY_CLI_DISABLE_AUTO_UPDATE": "true"}

    @staticmethod
    def _subprocess_kwargs() -> dict[str, Any]:
        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        return {"creationflags": creation_flags} if creation_flags else {}

    async def _terminate_process(self, proc: Any) -> None:
        if proc is None:
            return
        if getattr(proc, "returncode", None) is None:
            pid = getattr(proc, "pid", None)
            if sys.platform.startswith("win") and pid:
                try:
                    killer = await asyncio.create_subprocess_exec(
                        "taskkill",
                        "/F",
                        "/T",
                        "/PID",
                        str(pid),
                        stdin=asyncio.subprocess.DEVNULL,
                        stdout=asyncio.subprocess.DEVNULL,
                        stderr=asyncio.subprocess.DEVNULL,
                        **self._subprocess_kwargs(),
                    )
                    await asyncio.wait_for(killer.wait(), timeout=2.0)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
            else:
                try:
                    proc.kill()
                except Exception:
                    pass
            try:
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except Exception:
                pass

    def _cancel_idle_reaper(self) -> None:
        task = self._idle_reap_task
        self._idle_reap_task = None
        if task is not None and not task.done():
            task.cancel()

    def _schedule_idle_reaper(self) -> None:
        self._cancel_idle_reaper()
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return

        async def _reap() -> None:
            try:
                while self._stream_proc is not None and getattr(self._stream_proc, "returncode", None) is None:
                    elapsed = time.monotonic() - self._stream_last_used
                    wait_for = _STREAM_IDLE_TTL - elapsed
                    if wait_for > 0:
                        await asyncio.sleep(wait_for)
                        continue
                    if self._stream_lock.locked():
                        await asyncio.sleep(5.0)
                        continue
                    self._idle_reap_task = None
                    async with self._stream_lock:
                        if (
                            self._stream_proc is not None
                            and (time.monotonic() - self._stream_last_used) >= _STREAM_IDLE_TTL
                        ):
                            await self._stop_stream_worker_locked()
                    return
            except asyncio.CancelledError:
                return

        self._idle_reap_task = loop.create_task(_reap(), name="draftsage-agy-idle-reaper")

    async def _stop_proc_only(self, proc: Any) -> None:
        if self._stream_proc is not proc:
            return
        self._cancel_idle_reaper()
        stderr_task = self._stream_stderr_task
        self._stream_proc = None
        self._stream_stderr_task = None
        self._stream_turns = 0
        self._stream_last_used = 0.0
        self._stream_prev_usage = (0, 0, 0, 0)

        stdin = getattr(proc, "stdin", None)
        if stdin is not None:
            try:
                stdin.close()
            except Exception:
                pass
        await self._terminate_process(proc)

        if stderr_task is not None and not stderr_task.done():
            stderr_task.cancel()
            try:
                await stderr_task
            except BaseException:
                pass
        self._stream_stderr_chunks.clear()

    async def _stop_stream_worker_locked(self) -> None:
        self._cancel_idle_reaper()
        proc = self._stream_proc
        drain_task = self._stream_drain_task
        stderr_task = self._stream_stderr_task
        self._stream_proc = None
        self._stream_drain_task = None
        self._stream_stderr_task = None
        self._stream_turns = 0
        self._stream_last_used = 0.0
        self._stream_prev_usage = (0, 0, 0, 0)

        if drain_task is not None and drain_task is not asyncio.current_task() and not drain_task.done():
            drain_task.cancel()
            try:
                await drain_task
            except BaseException:
                pass

        if proc is not None:
            stdin = getattr(proc, "stdin", None)
            if stdin is not None:
                try:
                    stdin.close()
                except Exception:
                    pass
            await self._terminate_process(proc)

        if stderr_task is not None and not stderr_task.done():
            stderr_task.cancel()
            try:
                await stderr_task
            except BaseException:
                pass
        self._stream_stderr_chunks.clear()

    async def stop_warm_worker(self) -> None:
        """Stop any idle or in-flight persistent `agy` stream worker cleanly."""
        self._stream_gen += 1
        stop_gen = self._stream_gen
        self._cancel_idle_reaper()
        if self._stream_lock.locked():
            proc = self._stream_proc
            drain_task = self._stream_drain_task
            stderr_task = self._stream_stderr_task
            if drain_task is not None and drain_task is not asyncio.current_task() and not drain_task.done():
                drain_task.cancel()
            if stderr_task is not None and not stderr_task.done():
                stderr_task.cancel()
            if proc is not None:
                stdin = getattr(proc, "stdin", None)
                if stdin is not None:
                    try:
                        stdin.close()
                    except Exception:
                        pass
                await self._terminate_process(proc)
            async with self._stream_lock:
                if self._stream_proc is proc or self._stream_gen == stop_gen:
                    await self._stop_stream_worker_locked()
            return

        async with self._stream_lock:
            await self._stop_stream_worker_locked()

    async def aclose(self) -> None:
        q_task = self._quota_refresh_task
        self._quota_refresh_task = None
        if q_task is not None and not q_task.done():
            q_task.cancel()
            try:
                await q_task
            except BaseException:
                pass
        await self.stop_warm_worker()
        if self._schema_path is not None:
            try:
                self._schema_path.unlink(missing_ok=True)
            except OSError:
                pass
            self._schema_path = None
        if self._scratch_dir is not None:
            try:
                shutil.rmtree(self._scratch_dir, ignore_errors=True)
            except OSError:
                pass
            self._scratch_dir = None

    def _binary_path(self) -> str | None:
        name = self.config.cli_binary or "agy"
        found = shutil.which(name)
        if found:
            return found
        if name.lower() in {"agy", "agy.exe", "agy.cmd"}:
            candidates: list[Path] = []
            if sys.platform.startswith("win"):
                local_app = os.getenv("LOCALAPPDATA", "").strip()
                if local_app:
                    candidates.extend([
                        Path(local_app) / "agy" / "bin" / "agy.exe",
                        Path(local_app) / "agy" / "bin" / "agy.cmd",
                    ])
                home = Path.home()
                candidates.extend([
                    home / "AppData" / "Local" / "agy" / "bin" / "agy.exe",
                    home / "AppData" / "Local" / "agy" / "bin" / "agy.cmd",
                ])
            else:
                candidates.append(Path.home() / ".local" / "bin" / "agy")
            for cand in candidates:
                if cand.is_file():
                    return str(cand)
        return None

    def _resolve_effort_flag(self) -> str | None:
        """Map config/model into the lightest supported `--effort` level (None for Orchestrator)."""
        model_l = (self._effective_model() or "").lower()
        if "orchestrator" in model_l:
            return None
        if model_l.endswith("-xhigh"):
            return "xhigh"
        if model_l.endswith("-high"):
            return "high"
        if model_l.endswith("-medium"):
            return "medium"
        if model_l.endswith("-low"):
            return "low"
        level = (self.config.thinking_level or "minimal").lower()
        if level in {"medium", "high"}:
            return level
        return "low"

    async def _fetch_quota_pct(self, binary: str) -> float | None:
        """Execute `agy usage --json` and update cached remaining quota percentage."""
        now = time.monotonic()
        result_pct: float | None = None
        proc: Any | None = None
        try:
            proc = await asyncio.create_subprocess_exec(
                binary,
                "usage",
                "--json",
                cwd=str(self._get_scratch_dir()),
                env=self._subprocess_env(),
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                **self._subprocess_kwargs(),
            )
            try:
                stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=4.0)
            except asyncio.TimeoutError:
                await self._terminate_process(proc)
                self._quota_cache_ts = now
                self._quota_cache_pct = None
                return None
            except BaseException:
                await self._terminate_process(proc)
                raise

            if proc.returncode == 0:
                data = json.loads(stdout.decode("utf-8", errors="ignore"))
                if isinstance(data, dict):
                    for key in ("remaining_percent", "remainingPercent", "quota_remaining_pct"):
                        if key in data and isinstance(data[key], (int, float)):
                            result_pct = float(data[key])
                            break
                    if result_pct is None:
                        models = data.get("models") or data.get("quotas") or []
                        eff_model = self._effective_model()
                        if isinstance(models, list):
                            for item in models:
                                if not isinstance(item, dict):
                                    continue
                                slug = str(item.get("model", "") or item.get("slug", ""))
                                if eff_model and eff_model.startswith(slug) and slug:
                                    for key in ("remaining_percent", "remainingPercent"):
                                        if key in item and isinstance(item[key], (int, float)):
                                            result_pct = float(item[key])
                                            break
                                if result_pct is not None:
                                    break
        except asyncio.CancelledError:
            await self._terminate_process(proc)
            raise
        except Exception:
            await self._terminate_process(proc)
            result_pct = None

        self._quota_cache_pct = result_pct
        self._quota_cache_ts = now
        return result_pct

    async def _check_remaining_quota_pct(self, binary: str, force: bool = False) -> float | None:
        """Query `agy usage --json` (cached 120s) non-blockingly using stale-while-revalidate."""
        now = time.monotonic()
        if force:
            return await self._fetch_quota_pct(binary)
        if self._quota_cache_ts > 0.0 and (now - self._quota_cache_ts) < 120.0:
            return self._quota_cache_pct
        task = self._quota_refresh_task
        if task is None or task.done():
            try:
                loop = asyncio.get_running_loop()
                self._quota_refresh_task = loop.create_task(
                    self._fetch_quota_pct(binary),
                    name="draftsage-agy-quota-refresh",
                )
            except RuntimeError:
                pass
        return self._quota_cache_pct

    async def check_availability(self) -> tuple[bool, str]:
        binary = self._binary_path()
        if not binary:
            return (
                False,
                "`agy` CLI not found on PATH. Install Google Antigravity CLI and run `agy` to sign in.",
            )
        remaining = await self._check_remaining_quota_pct(binary)
        if remaining is not None and remaining <= 0.5:
            return (False, f"Antigravity quota exhausted ({remaining:.1f}% remaining).")
        if remaining is not None:
            return (True, f"Ready (`agy` found, ~{remaining:.0f}% quota remaining).")
        return (True, f"Ready (`agy` found at {binary}).")

    def _build_cmd(
        self,
        binary: str,
        combined_prompt: str,
        schema_path: Path,
        effective_timeout: float,
        use_fast_flags: bool,
    ) -> list[str]:
        prompt_arg = combined_prompt
        if sys.platform.startswith("win"):
            prompt_arg = re.sub(r"[\r\n]+", " ", prompt_arg).strip()
        cmd = [
            binary,
            "-p",
            prompt_arg,
            "--output-format",
            "json",
            "--json-schema",
            str(schema_path),
            "--print-timeout",
            f"{max(1, int(effective_timeout))}s",
        ]
        eff_model = self._effective_model()
        if eff_model:
            cmd.extend(["--model", eff_model])
        if use_fast_flags:
            if self._supports_effort:
                effort = self._resolve_effort_flag()
                if effort:
                    cmd.extend(["--effort", effort])
            if self._supports_disable_slash:
                cmd.append("--disable-slash-commands")
        return cmd

    def _build_stream_cmd(
        self,
        binary: str,
        schema_path: Path,
        use_fast_flags: bool,
    ) -> list[str]:
        cmd = [
            binary,
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--json-schema",
            str(schema_path),
        ]
        eff_model = self._effective_model()
        if eff_model:
            cmd.extend(["--model", eff_model])
        if use_fast_flags:
            if self._supports_effort:
                effort = self._resolve_effort_flag()
                if effort:
                    cmd.extend(["--effort", effort])
            if self._supports_disable_slash:
                cmd.append("--disable-slash-commands")
        return cmd

    async def _drain_stream_stderr(self, stderr: Any) -> None:
        try:
            while True:
                chunk = await stderr.read(2048)
                if not chunk:
                    break
                text = chunk.decode("utf-8", errors="ignore")
                if text:
                    self._stream_stderr_chunks.append(text)
                    joined = "".join(self._stream_stderr_chunks)
                    if len(joined) > 8192:
                        self._stream_stderr_chunks = [joined[-8192:]]
        except asyncio.CancelledError:
            raise
        except Exception:
            pass

    async def _drain_trailing_result(self, proc: Any, timeout: float) -> None:
        """Consume trailing checkpoint + result NDJSON lines after an early agent_response return."""
        drain_deadline = time.monotonic() + max(0.5, timeout)
        try:
            while True:
                remaining = drain_deadline - time.monotonic()
                if remaining <= 0.05:
                    raise asyncio.TimeoutError()
                raw_line = await asyncio.wait_for(proc.stdout.readline(), timeout=remaining)
                if not raw_line:
                    if self._stream_proc is proc:
                        await self._stop_proc_only(proc)
                    return
                line_str = raw_line.decode("utf-8", errors="ignore").strip()
                if not line_str:
                    continue
                try:
                    event_obj = json.loads(line_str)
                except json.JSONDecodeError:
                    continue
                if not isinstance(event_obj, dict):
                    continue
                if event_obj.get("event") == "result":
                    if self._stream_proc is not proc:
                        return
                    inner = event_obj.get("result")
                    res_env = inner if isinstance(inner, dict) else event_obj
                    raw_usage = res_env.get("usage")
                    if isinstance(raw_usage, dict):
                        cur_in = int(raw_usage.get("input_tokens", 0) or 0)
                        cur_out = int(raw_usage.get("output_tokens", 0) or 0)
                        cur_think = int(raw_usage.get("thinking_tokens", 0) or 0)
                        cur_tot = int(raw_usage.get("total_tokens", 0) or 0)
                        self._stream_prev_usage = (cur_in, cur_out, cur_think, cur_tot)
                    status = str(res_env.get("status", "")).upper()
                    if status and status != "SUCCESS":
                        await self._stop_proc_only(proc)
                    return
        except asyncio.CancelledError:
            return
        except Exception:
            if self._stream_proc is proc:
                try:
                    await self._stop_proc_only(proc)
                except Exception:
                    pass
        finally:
            if self._stream_drain_task is asyncio.current_task():
                self._stream_drain_task = None

    async def _start_stream_worker(
        self,
        binary: str,
        schema_path: Path,
        expected_gen: int | None = None,
    ) -> Any | None:
        gen = self._stream_gen if expected_gen is None else expected_gen
        use_fast = self._supports_effort or self._supports_disable_slash
        cmd = self._build_stream_cmd(binary, schema_path, use_fast)
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=str(self._get_scratch_dir()),
            env=self._subprocess_env(),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            limit=4 * 1024 * 1024,
            **self._subprocess_kwargs(),
        )
        if self._stream_gen != gen:
            await self._terminate_process(proc)
            return None
        if getattr(proc, "stdin", None) is None or getattr(proc, "stdout", None) is None:
            await self._terminate_process(proc)
            self._supports_stream_json = False
            return None

        self._stream_proc = proc
        self._stream_stderr_chunks = []
        stderr = getattr(proc, "stderr", None)
        self._stream_stderr_task = (
            asyncio.create_task(self._drain_stream_stderr(stderr))
            if stderr is not None
            else None
        )
        self._stream_turns = 0
        self._stream_last_used = time.monotonic()
        self._stream_prev_usage = (0, 0, 0, 0)
        self._schedule_idle_reaper()
        return proc

    async def prewarm(self) -> None:
        """Start the persistent stream-json worker ahead of turn start (0 AI tokens spent)."""
        if not self._supports_stream_json:
            return
        binary = self._binary_path()
        if not binary:
            return
        if (
            self._quota_cache_pct is not None
            and (time.monotonic() - self._quota_cache_ts) < 120.0
            and self._quota_cache_pct <= 0.5
        ):
            return

        async with self._stream_lock:
            gen = self._stream_gen
            now = time.monotonic()
            if (
                self._stream_proc is not None
                and getattr(self._stream_proc, "returncode", None) is None
                and self._stream_turns < _MAX_STREAM_TURNS
                and (now - self._stream_last_used) <= _STREAM_IDLE_TTL
            ):
                return
            await self._stop_stream_worker_locked()
            try:
                schema_path = self._get_schema_path()
                for attempt in range(2):
                    proc = await self._start_stream_worker(binary, schema_path, expected_gen=gen)
                    if proc is None or self._stream_gen != gen:
                        return
                    await asyncio.sleep(0.18)
                    if self._stream_gen != gen:
                        await self._stop_stream_worker_locked()
                        return
                    if getattr(proc, "returncode", None) is None:
                        return
                    if self._stream_stderr_task is not None and not self._stream_stderr_task.done():
                        try:
                            await asyncio.wait_for(self._stream_stderr_task, timeout=0.2)
                        except Exception:
                            pass
                    stderr_text = "".join(self._stream_stderr_chunks).strip().lower()
                    await self._stop_stream_worker_locked()
                    if any(tok in stderr_text for tok in _UNSUPPORTED_STREAM_TOKENS):
                        if "input-format" in stderr_text or "stream-json" in stderr_text:
                            self._supports_stream_json = False
                            return
                        if attempt == 0 and self._apply_flag_or_model_fallback(stderr_text):
                            continue
                        if "invalid model selection" not in stderr_text:
                            self._supports_stream_json = False
                    return
            except asyncio.CancelledError:
                await self._stop_stream_worker_locked()
                raise
            except Exception:
                await self._stop_stream_worker_locked()

    async def _run_stream_turn(
        self,
        binary: str,
        combined_prompt: str,
        schema_path: Path,
        effective_timeout: float,
        deadline: float,
        turn_type: str = "pick",
        allow_eof_retry: bool = False,
    ) -> tuple[int, dict[str, Any], str, tuple[int, int, int, int]] | None:
        async with self._stream_lock:
            gen = self._stream_gen
            need_restart = False
            drain_task = self._stream_drain_task
            if drain_task is not None:
                if not drain_task.done():
                    drain_wait = min(3.0, max(0.3, deadline - time.monotonic()))
                    try:
                        await asyncio.wait_for(drain_task, timeout=drain_wait)
                    except asyncio.CancelledError:
                        raise
                    except Exception:
                        if not drain_task.done():
                            drain_task.cancel()
                            try:
                                await drain_task
                            except BaseException:
                                pass
                        need_restart = True
                self._stream_drain_task = None

            if self._stream_gen != gen:
                await self._stop_stream_worker_locked()
                return None

            now = time.monotonic()
            need_restart = (
                need_restart
                or self._stream_proc is None
                or getattr(self._stream_proc, "returncode", None) is not None
                or self._stream_turns >= _MAX_STREAM_TURNS
                or (self._stream_last_used > 0.0 and (now - self._stream_last_used) > _STREAM_IDLE_TTL)
            )
            if need_restart:
                await self._stop_stream_worker_locked()
                proc = await self._start_stream_worker(binary, schema_path, expected_gen=gen)
                if proc is None:
                    return None
            else:
                proc = self._stream_proc

            content = (
                f"New independent draft turn; ignore previous turns.\n{combined_prompt}"
                if self._stream_turns > 0
                else combined_prompt
            )
            payload_line = json.dumps(
                {"event": "user", "message": {"content": content}},
                separators=(",", ":"),
            ) + "\n"

            try:
                result_env: dict[str, Any] | None = None
                early_return = False
                agent_text_parts: list[str] = []
                step_usage: dict[str, Any] | None = None
                wrote_prompt = False
                saw_eof_or_pipe = False
                try:
                    proc.stdin.write(payload_line.encode("utf-8"))
                    await asyncio.wait_for(proc.stdin.drain(), timeout=2.0)
                    wrote_prompt = True
                except (BrokenPipeError, ConnectionResetError):
                    saw_eof_or_pipe = True
                    result_env = None

                if wrote_prompt:
                    resolved_turn = "ban" if turn_type == "ban" else "pick"
                    while True:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0.05:
                            raise asyncio.TimeoutError()
                        raw_line = await asyncio.wait_for(proc.stdout.readline(), timeout=remaining)
                        if not raw_line:
                            saw_eof_or_pipe = True
                            break
                        line_str = raw_line.decode("utf-8", errors="ignore").strip()
                        if not line_str:
                            continue
                        try:
                            event_obj = json.loads(line_str)
                        except json.JSONDecodeError:
                            continue
                        if not isinstance(event_obj, dict):
                            continue
                        ev_name = event_obj.get("event")
                        if ev_name == "step_update":
                            step = event_obj.get("step_update") or {}
                            if isinstance(step, dict) and step.get("step_type") == "agent_response":
                                delta = step.get("text_delta")
                                if delta:
                                    agent_text_parts.append(str(delta))
                                u = step.get("usage")
                                if isinstance(u, dict):
                                    step_usage = u
                                if str(step.get("state", "")).upper() == "DONE":
                                    parsed_obj = step.get("structured_output")
                                    if parsed_obj is None and agent_text_parts:
                                        try:
                                            parsed_obj = _parse_json_object("".join(agent_text_parts))
                                        except Exception:
                                            parsed_obj = None
                                    if parsed_obj is not None:
                                        try:
                                            parse_llm_recommendation_payload(
                                                parsed_obj, turn_type=resolved_turn
                                            )
                                        except Exception:
                                            parsed_obj = None
                                    if parsed_obj is not None:
                                        result_env = {
                                            "status": "SUCCESS",
                                            "structured_output": parsed_obj,
                                            "response": "".join(agent_text_parts),
                                            "usage": step_usage or {},
                                        }
                                        early_return = True
                                        break
                        elif ev_name == "result":
                            inner = event_obj.get("result")
                            result_env = inner if isinstance(inner, dict) else event_obj
                            break

                if result_env is None:
                    stopped_by_caller = self._stream_gen != gen
                    if self._stream_stderr_task is not None and not self._stream_stderr_task.done():
                        try:
                            await asyncio.wait_for(self._stream_stderr_task, timeout=0.3)
                        except Exception:
                            pass
                    stderr_text = "".join(self._stream_stderr_chunks).strip()
                    try:
                        rc = await asyncio.wait_for(proc.wait(), timeout=0.5)
                    except Exception:
                        rc = proc.returncode
                    rc = int(rc or 0)
                    await self._stop_stream_worker_locked()

                    low_err = stderr_text.lower()
                    if any(tok in low_err for tok in _UNSUPPORTED_STREAM_TOKENS):
                        if "input-format" in low_err or "stream-json" in low_err:
                            self._supports_stream_json = False
                        elif not self._apply_flag_or_model_fallback(low_err):
                            self._supports_stream_json = False
                        return None
                    if looks_like_quota_error(stderr_text):
                        self._quota_cache_pct = 0.0
                        self._quota_cache_ts = time.monotonic()
                        raise QuotaExhaustedError(f"Antigravity CLI quota exhausted: {stderr_text}")
                    if allow_eof_retry and (saw_eof_or_pipe or stopped_by_caller):
                        return None
                    raise ProviderUnavailableError(
                        f"Antigravity CLI stream ended unexpectedly (exit={rc}): "
                        f"{stderr_text or 'no result event returned'}"
                    )

                raw_usage = result_env.get("usage") or {}
                cur_in = int(raw_usage.get("input_tokens", 0) or 0)
                cur_out = int(raw_usage.get("output_tokens", 0) or 0)
                cur_think = int(raw_usage.get("thinking_tokens", 0) or 0)
                cur_tot = int(raw_usage.get("total_tokens", 0) or 0)
                if early_return:
                    if cur_tot == 0:
                        cur_tot = cur_in + cur_out + cur_think
                    usage_delta = (cur_in, cur_out, cur_think, cur_tot)
                else:
                    prev_in, prev_out, prev_think, prev_tot = self._stream_prev_usage
                    usage_delta = (
                        cur_in - prev_in if cur_in >= prev_in else cur_in,
                        cur_out - prev_out if cur_out >= prev_out else cur_out,
                        cur_think - prev_think if cur_think >= prev_think else cur_think,
                        cur_tot - prev_tot if cur_tot >= prev_tot else cur_tot,
                    )
                    self._stream_prev_usage = (cur_in, cur_out, cur_think, cur_tot)
                self._stream_turns += 1
                self._stream_last_used = time.monotonic()

                stderr_tail = "".join(self._stream_stderr_chunks).strip()
                rc_val = int(getattr(proc, "returncode", 0) or 0)
                status = str(result_env.get("status", "")).upper()
                if status and status != "SUCCESS":
                    await self._stop_stream_worker_locked()
                elif self._stream_turns >= _MAX_STREAM_TURNS:
                    await self._stop_stream_worker_locked()
                else:
                    if early_return:
                        drain_timeout = max(2.0, min(8.0, deadline - time.monotonic()))
                        self._stream_drain_task = asyncio.create_task(
                            self._drain_trailing_result(proc, drain_timeout)
                        )
                    self._schedule_idle_reaper()
                return (rc_val, result_env, stderr_tail, usage_delta)

            except asyncio.TimeoutError as exc:
                await self._stop_stream_worker_locked()
                raise ProviderUnavailableError(
                    f"Antigravity CLI timed out after {int(effective_timeout)}s."
                ) from exc
            except BaseException:
                await self._stop_stream_worker_locked()
                raise

    async def _run_cli(
        self,
        cmd: list[str],
        effective_timeout: float,
        deadline: float | None = None,
    ) -> tuple[int, str, str]:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=str(self._get_scratch_dir()),
            env=self._subprocess_env(),
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            **self._subprocess_kwargs(),
        )
        wait_timeout = (
            max(0.2, deadline - time.monotonic())
            if deadline is not None
            else (effective_timeout + 3.0)
        )
        try:
            stdout_b, stderr_b = await asyncio.wait_for(
                proc.communicate(),
                timeout=wait_timeout,
            )
        except asyncio.TimeoutError as exc:
            await self._terminate_process(proc)
            raise ProviderUnavailableError(
                f"Antigravity CLI timed out after {int(effective_timeout)}s."
            ) from exc
        except BaseException:
            await self._terminate_process(proc)
            raise

        return (
            proc.returncode or 0,
            stdout_b.decode("utf-8", errors="ignore").strip(),
            stderr_b.decode("utf-8", errors="ignore").strip(),
        )

    async def generate_recommendations(
        self,
        system_instruction: str,
        user_prompt: str,
        context: dict[str, Any],
    ) -> LLMCallResult:
        binary = self._binary_path()
        if not binary:
            raise ProviderUnavailableError(
                "Antigravity CLI (`agy`) is not installed on this machine."
            )

        # Check cached quota without blocking on a separate `agy usage` subprocess;
        # reactive quota errors from `agy` still trigger immediate failover.
        if (
            self._quota_cache_pct is not None
            and (time.monotonic() - self._quota_cache_ts) < 120.0
            and self._quota_cache_pct <= 0.5
        ):
            raise QuotaExhaustedError(
                f"Antigravity CLI quota exhausted ({self._quota_cache_pct:.1f}% remaining); failing over."
            )

        effective_timeout = float(self.config.timeout_seconds)
        ctx_timeout = context.get("effective_timeout_seconds") if isinstance(context, dict) else None
        if (
            isinstance(ctx_timeout, (int, float))
            and not isinstance(ctx_timeout, bool)
            and 0 < float(ctx_timeout) < effective_timeout
        ):
            effective_timeout = float(ctx_timeout)
        deadline = time.monotonic() + effective_timeout + min(0.6, effective_timeout * 0.25)
        turn_type = "ban" if isinstance(context, dict) and context.get("turn_type") == "ban" else "pick"
        schema_path = self._get_schema_path()
        combined_prompt = f"{_NO_TOOL_PREAMBLE}{system_instruction}\nReturn JSON only.\n{user_prompt}"

        rc = 0
        stdout_text = ""
        stderr_text = ""
        envelope: dict[str, Any] = {}
        stream_usage_delta: tuple[int, int, int, int] | None = None
        used_stream = False

        if self._supports_stream_json:
            for stream_attempt in range(2):
                if not self._supports_stream_json:
                    break
                if stream_attempt > 0 and (deadline - time.monotonic()) <= 2.5:
                    break
                stream_res = await self._run_stream_turn(
                    binary,
                    combined_prompt,
                    schema_path,
                    effective_timeout,
                    deadline,
                    turn_type=turn_type,
                    allow_eof_retry=(stream_attempt == 0),
                )
                if stream_res is None:
                    if (
                        stream_attempt == 0
                        and self._supports_stream_json
                        and (deadline - time.monotonic()) > 2.5
                    ):
                        continue
                    break
                rc, envelope, stderr_text, stream_usage_delta = stream_res
                used_stream = True
                # If fast flags or helium model failed inside stream mode, retry in stream mode first
                if (
                    rc != 0
                    or (envelope.get("status") and str(envelope.get("status")).upper() != "SUCCESS")
                ):
                    err_low = str(envelope.get("error", "") or stderr_text).lower()
                    if "input-format" in err_low or "stream-json" in err_low:
                        self._supports_stream_json = False
                        used_stream = False
                        break
                    if self._apply_flag_or_model_fallback(err_low):
                        used_stream = False
                        if stream_attempt == 0 and (deadline - time.monotonic()) > 2.5:
                            continue
                break

        if not used_stream:
            if deadline - time.monotonic() <= 0.2:
                raise ProviderUnavailableError(
                    f"Antigravity CLI timed out after {int(effective_timeout)}s."
                )
            for cli_attempt in range(2):
                use_fast = self._supports_effort or self._supports_disable_slash
                cmd = self._build_cmd(binary, combined_prompt, schema_path, effective_timeout, use_fast)
                rc, stdout_text, stderr_text = await self._run_cli(cmd, effective_timeout, deadline)

                # Graceful fallback if an older local `agy` binary rejects --effort/--disable-slash-commands
                # or reports an invalid gemini-helium-* model selection.
                if cli_attempt == 0 and rc != 0 and (deadline - time.monotonic()) > 0.5:
                    err_low = stderr_text.lower()
                    if self._apply_flag_or_model_fallback(err_low):
                        continue
                    if use_fast and any(
                        tok in err_low
                        for tok in (
                            "unknown flag",
                            "unknown option",
                            "flag provided but not defined",
                            "unrecognized",
                            "unexpected argument",
                        )
                    ):
                        self._supports_effort = False
                        self._supports_disable_slash = False
                        continue
                break

            envelope = {}
            if stdout_text:
                try:
                    parsed = json.loads(stdout_text)
                    if isinstance(parsed, dict):
                        envelope = parsed
                except json.JSONDecodeError:
                    envelope = {}

        status = str(envelope.get("status", "")).upper()
        error_msg = str(envelope.get("error", "") or stderr_text)

        if rc != 0 or (status and status != "SUCCESS"):
            if looks_like_quota_error(error_msg):
                self._quota_cache_pct = 0.0
                self._quota_cache_ts = time.monotonic()
                raise QuotaExhaustedError(f"Antigravity CLI quota exhausted: {error_msg}")
            raise ProviderUnavailableError(
                f"Antigravity CLI failed (exit={rc}, status={status}): {error_msg}"
            )

        structured = envelope.get("structured_output")
        if structured is None:
            raw_response = str(envelope.get("response", "") or "")
            if raw_response.strip():
                try:
                    structured = _parse_json_object(raw_response)
                except json.JSONDecodeError as exc:
                    raise ProviderUnavailableError(
                        f"Antigravity CLI returned non-JSON response: {exc}"
                    ) from exc

        if not structured:
            raise ProviderUnavailableError("Antigravity CLI returned empty structured output.")

        try:
            payload = parse_llm_recommendation_payload(structured, turn_type=turn_type)
        except ValidationError as exc:
            raise ProviderUnavailableError(
                f"Antigravity CLI output failed schema validation: {exc}"
            ) from exc

        if stream_usage_delta is not None:
            in_tok, out_tok, think_tok, tot_tok = stream_usage_delta
        else:
            raw_usage = envelope.get("usage") or {}
            in_tok = int(raw_usage.get("input_tokens", 0) or 0)
            out_tok = int(raw_usage.get("output_tokens", 0) or 0)
            think_tok = int(raw_usage.get("thinking_tokens", 0) or 0)
            tot_tok = int(raw_usage.get("total_tokens", 0) or 0)

        usage = TokenUsage(
            input_tokens=in_tok,
            output_tokens=out_tok,
            thinking_tokens=think_tok,
            total_tokens=tot_tok,
        )
        if usage.total_tokens == 0:
            usage.total_tokens = usage.input_tokens + usage.output_tokens + usage.thinking_tokens

        return LLMCallResult(
            payload=payload,
            provider_id=self.provider_id,
            model_used=self._effective_model() or "antigravity-default",
            usage=usage,
        )

    async def generate_structured_json(
        self,
        system_instruction: str,
        user_prompt: str,
        json_schema: dict[str, Any],
    ) -> tuple[dict[str, Any], str, str, TokenUsage]:
        """Run a one-shot `agy -p` call with a separate temp schema file so `_stream_proc` is untouched."""
        binary = self._binary_path()
        if not binary:
            raise ProviderUnavailableError(
                "Antigravity CLI (`agy`) is not installed on this machine."
            )
        if (
            self._quota_cache_pct is not None
            and (time.monotonic() - self._quota_cache_ts) < 120.0
            and self._quota_cache_pct <= 0.5
        ):
            raise QuotaExhaustedError(
                f"Antigravity CLI quota exhausted ({self._quota_cache_pct:.1f}% remaining); failing over."
            )

        effective_timeout = max(8.0, float(self.config.timeout_seconds))
        deadline = time.monotonic() + effective_timeout + 1.0
        combined_prompt = f"{_NO_TOOL_PREAMBLE}{system_instruction}\nReturn JSON only.\n{user_prompt}"

        tmp_schema_path: Path | None = None
        try:
            scratch = self._get_scratch_dir()
            fd, raw_tmp = tempfile.mkstemp(prefix="draftsage_schema_", suffix=".json", dir=str(scratch))
            os.close(fd)
            tmp_schema_path = Path(raw_tmp)
            tmp_schema_path.write_text(
                json.dumps(json_schema, separators=(",", ":")),
                encoding="utf-8",
            )

            rc = 0
            stdout_text = ""
            stderr_text = ""
            for cli_attempt in range(2):
                use_fast = self._supports_effort or self._supports_disable_slash
                cmd = self._build_cmd(
                    binary, combined_prompt, tmp_schema_path, effective_timeout, use_fast
                )
                rc, stdout_text, stderr_text = await self._run_cli(cmd, effective_timeout, deadline)
                if cli_attempt == 0 and rc != 0 and (deadline - time.monotonic()) > 0.5:
                    err_low = stderr_text.lower()
                    if self._apply_flag_or_model_fallback(err_low):
                        continue
                    if use_fast and any(
                        tok in err_low
                        for tok in (
                            "unknown flag",
                            "unknown option",
                            "flag provided but not defined",
                            "unrecognized",
                            "unexpected argument",
                        )
                    ):
                        self._supports_effort = False
                        self._supports_disable_slash = False
                        continue
                break
        finally:
            if tmp_schema_path is not None:
                try:
                    tmp_schema_path.unlink(missing_ok=True)
                except OSError:
                    pass

        envelope: dict[str, Any] = {}
        if stdout_text:
            try:
                parsed = json.loads(stdout_text)
                if isinstance(parsed, dict):
                    envelope = parsed
            except json.JSONDecodeError:
                envelope = {}

        status = str(envelope.get("status", "")).upper()
        error_msg = str(envelope.get("error", "") or stderr_text)
        if rc != 0 or (status and status != "SUCCESS"):
            if looks_like_quota_error(error_msg):
                self._quota_cache_pct = 0.0
                self._quota_cache_ts = time.monotonic()
                raise QuotaExhaustedError(f"Antigravity CLI quota exhausted: {error_msg}")
            raise ProviderUnavailableError(
                f"Antigravity CLI failed (exit={rc}, status={status}): {error_msg}"
            )

        structured = envelope.get("structured_output")
        if structured is None:
            raw_response = str(envelope.get("response", "") or "")
            if raw_response.strip():
                try:
                    structured = _parse_json_object(raw_response)
                except json.JSONDecodeError as exc:
                    raise ProviderUnavailableError(
                        f"Antigravity CLI returned non-JSON response: {exc}"
                    ) from exc

        if not isinstance(structured, dict) or not structured:
            raise ProviderUnavailableError("Antigravity CLI returned empty structured JSON object.")

        raw_usage = envelope.get("usage") or {}
        in_tok = int(raw_usage.get("input_tokens", 0) or 0)
        out_tok = int(raw_usage.get("output_tokens", 0) or 0)
        think_tok = int(raw_usage.get("thinking_tokens", 0) or 0)
        tot_tok = int(raw_usage.get("total_tokens", 0) or 0)
        usage = TokenUsage(
            input_tokens=in_tok,
            output_tokens=out_tok,
            thinking_tokens=think_tok,
            total_tokens=tot_tok or (in_tok + out_tok + think_tok),
        )
        return (
            structured,
            self.provider_id,
            self._effective_model() or "antigravity-default",
            usage,
        )

