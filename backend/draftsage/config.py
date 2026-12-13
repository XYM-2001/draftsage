"""Typed configuration management for DraftSage.

Loads settings from `config.yaml` (if present) and environment variables (`.env`),
never persisting secrets into tracked repository files.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()

RoleName = Literal["TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"]

PLATFORM_TO_REGION: dict[str, str] = {
    "na1": "americas",
    "br1": "americas",
    "la1": "americas",
    "la2": "americas",
    "euw1": "europe",
    "eun1": "europe",
    "tr1": "europe",
    "ru": "europe",
    "kr": "asia",
    "jp1": "asia",
    "oc1": "sea",
    "sg2": "sea",
    "tw2": "sea",
    "vn2": "sea",
}


class RiotConfig(BaseModel):
    game_name: str = ""
    tag_line: str = ""
    platform: str = "na1"
    region: str = "americas"
    preferred_role: RoleName = "MIDDLE"
    match_history_count: int = Field(default=20, ge=5, le=50)

    def resolved_region(self) -> str:
        return PLATFORM_TO_REGION.get(self.platform.lower(), self.region.lower())


class OpggConfig(BaseModel):
    mcp_url: str = "https://mcp-api.op.gg/mcp"
    tier: str = "emerald_plus"
    ranking_priority: Literal["win_rate", "tier"] = "win_rate"
    min_pick_rate: float = Field(default=1.0, ge=0.0, le=10.0)
    cache_ttl_seconds: int = Field(default=21600, ge=300, le=86400)


class LcuConfig(BaseModel):
    enabled: bool = True
    lockfile_path: str = ""
    poll_interval_seconds: float = Field(default=1.5, ge=0.5, le=10.0)


class ProviderConfig(BaseModel):
    enabled: bool = True
    model: str = ""
    soft_token_budget: int = Field(default=0, ge=0)
    timeout_seconds: float = Field(default=35.0, ge=5.0, le=120.0)
    cli_binary: str = "agy"
    base_url: str = ""
    thinking_level: Literal["minimal", "low", "medium", "high"] = "low"
    use_opgg_mcp_directly: bool = False


def default_providers() -> dict[str, ProviderConfig]:
    return {
        "antigravity_cli": ProviderConfig(
            enabled=True,
            model=os.getenv("DRAFTSAGE_ANTIGRAVITY_MODEL", "gemini-4-hydrogen-medium"),
            soft_token_budget=int(os.getenv("DRAFTSAGE_ANTIGRAVITY_SOFT_TOKEN_BUDGET", "150000")),
            timeout_seconds=35.0,
            cli_binary="agy",
        ),
        "antigravity_sdk": ProviderConfig(
            enabled=False,
            model="gemini-3.8-flash",
            soft_token_budget=150000,
            timeout_seconds=40.0,
            use_opgg_mcp_directly=True,
        ),
        "gemini_api": ProviderConfig(
            enabled=True,
            model=os.getenv("DRAFTSAGE_GEMINI_MODEL", "gemini-4-hydrogen"),
            soft_token_budget=500000,
            timeout_seconds=30.0,
            thinking_level="low",
        ),
        "openai_compatible": ProviderConfig(
            enabled=False,
            model=os.getenv("DRAFTSAGE_OPENAI_MODEL", "qwen2.5:14b"),
            base_url=os.getenv("DRAFTSAGE_OPENAI_BASE_URL", "http://localhost:11434/v1"),
            soft_token_budget=0,
            timeout_seconds=35.0,
        ),
        "statistical_fallback": ProviderConfig(
            enabled=True,
            model="draftsage-heuristic-v1",
            soft_token_budget=0,
            timeout_seconds=5.0,
        ),
    }


class LlmConfig(BaseModel):
    provider_order: list[str] = Field(
        default_factory=lambda: [
            "antigravity_cli",
            "antigravity_sdk",
            "gemini_api",
            "openai_compatible",
            "statistical_fallback",
        ]
    )
    providers: dict[str, ProviderConfig] = Field(default_factory=default_providers)
    simulate_antigravity_exhausted: bool = False


class NotificationConfig(BaseModel):
    auto_push_on_turn: bool = True
    sound_alerts: bool = True
    browser_notifications: bool = False


class AppConfig(BaseModel):
    riot: RiotConfig = Field(default_factory=RiotConfig)
    opgg: OpggConfig = Field(default_factory=OpggConfig)
    lcu: LcuConfig = Field(default_factory=LcuConfig)
    llm: LlmConfig = Field(default_factory=LlmConfig)
    notifications: NotificationConfig = Field(default_factory=NotificationConfig)
    host: str = "127.0.0.1"
    port: int = 8765
    data_dir: str = "data"


class SecretStore:
    """In-memory + environment secret resolver. Never writes secrets to tracked files."""

    def __init__(self) -> None:
        self._overrides: dict[str, str] = {}

    def get(self, env_var: str) -> str:
        if env_var in self._overrides:
            return self._overrides[env_var]
        return os.getenv(env_var, "").strip()

    def set_runtime(self, env_var: str, value: str) -> None:
        cleaned = value.strip()
        if cleaned:
            self._overrides[env_var] = cleaned
        else:
            self._overrides.pop(env_var, None)

    def has_key(self, env_var: str) -> bool:
        return bool(self.get(env_var))

    def status_summary(self) -> dict[str, bool]:
        return {
            "riot_api_key_configured": self.has_key("RIOT_API_KEY"),
            "gemini_api_key_configured": self.has_key("GEMINI_API_KEY"),
            "openai_api_key_configured": self.has_key("OPENAI_API_KEY"),
        }


def load_config(config_path: Path | None = None) -> AppConfig:
    """Load AppConfig from YAML file overlaid with environment variables."""
    raw: dict[str, Any] = {}
    path = config_path or Path("config.yaml")
    if path.exists():
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            raw = loaded

    cfg = AppConfig.model_validate(raw)

    # Apply environment variable overrides
    if game_name := os.getenv("DRAFTSAGE_RIOT_GAME_NAME"):
        cfg.riot.game_name = game_name
    if tag_line := os.getenv("DRAFTSAGE_RIOT_TAG_LINE"):
        cfg.riot.tag_line = tag_line
    if platform := os.getenv("DRAFTSAGE_PLATFORM"):
        cfg.riot.platform = platform.lower()
        cfg.riot.region = cfg.riot.resolved_region()
    if region := os.getenv("DRAFTSAGE_REGION"):
        cfg.riot.region = region.lower()
    if role := os.getenv("DRAFTSAGE_PREFERRED_ROLE"):
        if role.upper() in {"TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"}:
            cfg.riot.preferred_role = role.upper()  # type: ignore[assignment]
    if order := os.getenv("DRAFTSAGE_PROVIDER_ORDER"):
        parsed = [p.strip() for p in order.split(",") if p.strip()]
        if parsed:
            cfg.llm.provider_order = parsed
    if mcp_url := os.getenv("DRAFTSAGE_OPGG_MCP_URL"):
        cfg.opgg.mcp_url = mcp_url
    if tier := os.getenv("DRAFTSAGE_OPGG_TIER"):
        cfg.opgg.tier = tier
    if priority := os.getenv("DRAFTSAGE_OPGG_RANKING_PRIORITY"):
        if priority.lower() in {"win_rate", "tier"}:
            cfg.opgg.ranking_priority = priority.lower()  # type: ignore[assignment]
    if min_pr := os.getenv("DRAFTSAGE_OPGG_MIN_PICK_RATE"):
        cfg.opgg.min_pick_rate = float(min_pr)
    if lockfile := os.getenv("DRAFTSAGE_LCU_LOCKFILE_PATH"):
        cfg.lcu.lockfile_path = lockfile
    if host := os.getenv("DRAFTSAGE_HOST"):
        cfg.host = host
    if port := os.getenv("DRAFTSAGE_PORT"):
        cfg.port = int(port)

    return cfg


def save_config(cfg: AppConfig, config_path: Path | None = None) -> None:
    """Persist non-secret configuration to local gitignored `config.yaml`."""
    path = config_path or Path("config.yaml")
    payload = cfg.model_dump(mode="json")
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
