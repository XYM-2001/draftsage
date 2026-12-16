"""Google Antigravity CLI (`agy`) personal headless provider.

Invokes the official unmodified `agy` binary in headless JSON schema mode:
    agy -p "<prompt>" --output-format json --json-schema <schema_file> --model <slug>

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
import re
import shutil
import subprocess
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


def _strip_json_fences(raw: str) -> str:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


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
        self._schema_path: Path | None = None
        self._scratch_dir: Path | None = None
        self._supports_fast_flags: bool = True

    def _get_scratch_dir(self) -> Path:
        """Isolated empty working directory so `agy -p` skips workspace indexing & file discovery."""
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

    async def aclose(self) -> None:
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
        return shutil.which(self.config.cli_binary or "agy")

    @staticmethod
    def _subprocess_kwargs() -> dict[str, Any]:
        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        return {"creationflags": creation_flags} if creation_flags else {}

    def _resolve_effort_flag(self) -> str:
        """Map config/model into the lightest supported Antigravity CLI `--effort` level."""
        model_l = (self.config.model or "").lower()
        if model_l.endswith("-high"):
            return "high"
        if model_l.endswith("-medium"):
            return "medium"
        level = (self.config.thinking_level or "minimal").lower()
        if level in {"medium", "high"}:
            return level
        return "low"

    async def _check_remaining_quota_pct(self, binary: str, force: bool = False) -> float | None:
        """Query `agy usage --json` (cached 120s) to check remaining Antigravity quota."""
        now = time.monotonic()
        if not force and (now - self._quota_cache_ts) < 120.0:
            return self._quota_cache_pct

        result_pct: float | None = None
        try:
            proc = await asyncio.create_subprocess_exec(
                binary,
                "usage",
                "--json",
                cwd=str(self._get_scratch_dir()),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                **self._subprocess_kwargs(),
            )
            try:
                stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=4.0)
            except asyncio.TimeoutError:
                try:
                    proc.kill()
                    await asyncio.wait_for(proc.wait(), timeout=2.0)
                except Exception:
                    pass
                self._quota_cache_ts = now
                self._quota_cache_pct = None
                return None

            if proc.returncode == 0:
                data = json.loads(stdout.decode("utf-8", errors="ignore"))
                if isinstance(data, dict):
                    for key in ("remaining_percent", "remainingPercent", "quota_remaining_pct"):
                        if key in data and isinstance(data[key], (int, float)):
                            result_pct = float(data[key])
                            break
                    if result_pct is None:
                        models = data.get("models") or data.get("quotas") or []
                        if isinstance(models, list):
                            for item in models:
                                if not isinstance(item, dict):
                                    continue
                                slug = str(item.get("model", "") or item.get("slug", ""))
                                if self.config.model and self.config.model.startswith(slug) and slug:
                                    for key in ("remaining_percent", "remainingPercent"):
                                        if key in item and isinstance(item[key], (int, float)):
                                            result_pct = float(item[key])
                                            break
                                if result_pct is not None:
                                    break
        except Exception:
            result_pct = None

        self._quota_cache_pct = result_pct
        self._quota_cache_ts = now
        return result_pct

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
        cmd = [
            binary,
            "-p",
            combined_prompt,
            "--output-format",
            "json",
            "--json-schema",
            str(schema_path),
            "--print-timeout",
            f"{int(effective_timeout)}s",
        ]
        if self.config.model:
            cmd.extend(["--model", self.config.model])
        if use_fast_flags:
            cmd.extend(["--effort", self._resolve_effort_flag(), "--disable-slash-commands"])
        return cmd

    async def _run_cli(
        self,
        cmd: list[str],
        effective_timeout: float,
    ) -> tuple[int, str, str]:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=str(self._get_scratch_dir()),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            **self._subprocess_kwargs(),
        )
        try:
            stdout_b, stderr_b = await asyncio.wait_for(
                proc.communicate(),
                timeout=effective_timeout + 3.0,
            )
        except asyncio.TimeoutError as exc:
            try:
                proc.kill()
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except Exception:
                pass
            raise ProviderUnavailableError(
                f"Antigravity CLI timed out after {int(effective_timeout)}s."
            ) from exc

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
        # reactive quota errors from `agy -p` still trigger immediate failover.
        if (
            self._quota_cache_pct is not None
            and (time.monotonic() - self._quota_cache_ts) < 120.0
            and self._quota_cache_pct <= 0.5
        ):
            raise QuotaExhaustedError(
                f"Antigravity CLI quota exhausted ({self._quota_cache_pct:.1f}% remaining); failing over."
            )

        effective_timeout = float(self.config.timeout_seconds)
        schema_path = self._get_schema_path()
        combined_prompt = f"{system_instruction}\nReturn JSON only.\n{user_prompt}"

        use_fast = self._supports_fast_flags
        cmd = self._build_cmd(binary, combined_prompt, schema_path, effective_timeout, use_fast)
        rc, stdout_text, stderr_text = await self._run_cli(cmd, effective_timeout)

        # Graceful fallback if an older local `agy` binary does not recognize --effort or --disable-slash-commands
        if (
            use_fast
            and rc != 0
            and any(
                tok in stderr_text.lower()
                for tok in (
                    "unknown flag",
                    "unknown option",
                    "flag provided but not defined",
                    "unrecognized",
                    "unexpected argument",
                )
            )
        ):
            self._supports_fast_flags = False
            cmd = self._build_cmd(binary, combined_prompt, schema_path, effective_timeout, False)
            rc, stdout_text, stderr_text = await self._run_cli(cmd, effective_timeout)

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
            raw_response = _strip_json_fences(str(envelope.get("response", "")))
            if raw_response:
                try:
                    structured = json.loads(raw_response)
                except json.JSONDecodeError as exc:
                    raise ProviderUnavailableError(
                        f"Antigravity CLI returned non-JSON response: {exc}"
                    ) from exc

        if not structured:
            raise ProviderUnavailableError("Antigravity CLI returned empty structured output.")

        try:
            payload = parse_llm_recommendation_payload(structured)
        except ValidationError as exc:
            raise ProviderUnavailableError(
                f"Antigravity CLI output failed schema validation: {exc}"
            ) from exc

        raw_usage = envelope.get("usage") or {}
        usage = TokenUsage(
            input_tokens=int(raw_usage.get("input_tokens", 0) or 0),
            output_tokens=int(raw_usage.get("output_tokens", 0) or 0),
            thinking_tokens=int(raw_usage.get("thinking_tokens", 0) or 0),
            total_tokens=int(raw_usage.get("total_tokens", 0) or 0),
        )
        if usage.total_tokens == 0:
            usage.total_tokens = usage.input_tokens + usage.output_tokens + usage.thinking_tokens

        return LLMCallResult(
            payload=payload,
            provider_id=self.provider_id,
            model_used=self.config.model or "antigravity-default",
            usage=usage,
        )
