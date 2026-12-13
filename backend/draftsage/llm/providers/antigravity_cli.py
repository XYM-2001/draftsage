"""Google Antigravity CLI (`agy`) personal headless provider.

Invokes the official unmodified `agy` binary in headless JSON schema mode:
    agy -p "<prompt>" --output-format json --json-schema <schema_file> --model <slug>

Important Policy & Security Guarantees:
- NEVER reads, copies, or spoofs Antigravity OAuth tokens directly.
- Delegates cleanly to the user's own local `agy` binary for personal single-account use.
- Proactively checks `agy usage --json` when supported and detects quota exhaustion
  (`RESOURCE_EXHAUSTED`, quota errors, HTTP 429) so `LLMRouter` can immediately
  switch over to the Gemini API (`GEMINI_API_KEY`).
"""

from __future__ import annotations

import asyncio
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

from draftsage.config import ProviderConfig
from draftsage.llm.providers.base import (
    LLMCallResult,
    LLMProvider,
    ProviderUnavailableError,
    QuotaExhaustedError,
    looks_like_quota_error,
)
from draftsage.llm.schemas import DraftRecommendationPayload, TokenUsage


class AntigravityCliProvider(LLMProvider):
    provider_id = "antigravity_cli"
    display_name = "Antigravity CLI (agy)"
    quota_note = (
        "Uses your local `agy` CLI account quota (personal single-account scripting). "
        "Automatically switches to Gemini API when Antigravity quota runs out."
    )

    def __init__(self, config: ProviderConfig) -> None:
        self.config = config

    def _binary_path(self) -> str | None:
        return shutil.which(self.config.cli_binary or "agy")

    async def _check_remaining_quota_pct(self, binary: str) -> float | None:
        """Query `agy usage --json` to check remaining Antigravity quota before calling."""
        try:
            proc = await asyncio.create_subprocess_exec(
                binary,
                "usage",
                "--json",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=6.0)
            if proc.returncode != 0:
                return None
            data = json.loads(stdout.decode("utf-8", errors="ignore"))
            if isinstance(data, dict):
                for key in ("remaining_percent", "remainingPercent", "quota_remaining_pct"):
                    if key in data and isinstance(data[key], (int, float)):
                        return float(data[key])
                # Look inside model list if present
                models = data.get("models") or data.get("quotas") or []
                if isinstance(models, list):
                    for item in models:
                        if not isinstance(item, dict):
                            continue
                        slug = str(item.get("model", "") or item.get("slug", ""))
                        if self.config.model and self.config.model.startswith(slug) and slug:
                            for key in ("remaining_percent", "remainingPercent"):
                                if key in item and isinstance(item[key], (int, float)):
                                    return float(item[key])
            return None
        except Exception:
            return None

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

        remaining = await self._check_remaining_quota_pct(binary)
        if remaining is not None and remaining <= 0.5:
            raise QuotaExhaustedError(
                f"Antigravity CLI quota exhausted ({remaining:.1f}% remaining); failing over."
            )

        schema = DraftRecommendationPayload.model_json_schema()
        combined_prompt = (
            f"{system_instruction}\n\n"
            "Return ONLY valid JSON conforming strictly to the enforced schema.\n\n"
            f"{user_prompt}"
        )

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", encoding="utf-8", delete=False
        ) as tmp:
            json.dump(schema, tmp)
            schema_path = Path(tmp.name)

        try:
            cmd = [
                binary,
                "-p",
                combined_prompt,
                "--output-format",
                "json",
                "--json-schema",
                str(schema_path),
                "--mode",
                "plan",
                "--print-timeout",
                f"{int(self.config.timeout_seconds)}s",
            ]
            if self.config.model:
                cmd.extend(["--model", self.config.model])

            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                stdout_b, stderr_b = await asyncio.wait_for(
                    proc.communicate(),
                    timeout=self.config.timeout_seconds + 5.0,
                )
            except asyncio.TimeoutError as exc:
                proc.kill()
                raise ProviderUnavailableError("Antigravity CLI request timed out.") from exc

            stdout_text = stdout_b.decode("utf-8", errors="ignore").strip()
            stderr_text = stderr_b.decode("utf-8", errors="ignore").strip()

            envelope: dict[str, Any] = {}
            if stdout_text:
                try:
                    envelope = json.loads(stdout_text)
                except json.JSONDecodeError:
                    envelope = {}

            status = str(envelope.get("status", "")).upper()
            error_msg = str(envelope.get("error", "") or stderr_text)

            if proc.returncode != 0 or (status and status != "SUCCESS"):
                if looks_like_quota_error(error_msg):
                    raise QuotaExhaustedError(f"Antigravity CLI quota exhausted: {error_msg}")
                raise ProviderUnavailableError(
                    f"Antigravity CLI failed (exit={proc.returncode}, status={status}): {error_msg}"
                )

            structured = envelope.get("structured_output")
            if structured is None:
                raw_response = str(envelope.get("response", "")).strip()
                if raw_response:
                    structured = json.loads(raw_response)

            if not structured:
                raise ProviderUnavailableError("Antigravity CLI returned empty structured output.")

            payload = DraftRecommendationPayload.model_validate(structured)
            raw_usage = envelope.get("usage") or {}
            usage = TokenUsage(
                input_tokens=int(raw_usage.get("input_tokens", 0)),
                output_tokens=int(raw_usage.get("output_tokens", 0)),
                thinking_tokens=int(raw_usage.get("thinking_tokens", 0)),
                total_tokens=int(raw_usage.get("total_tokens", 0)),
            )
            return LLMCallResult(
                payload=payload,
                provider_id=self.provider_id,
                model_used=self.config.model or "antigravity-default",
                usage=usage,
            )
        finally:
            try:
                schema_path.unlink(missing_ok=True)
            except OSError:
                pass
