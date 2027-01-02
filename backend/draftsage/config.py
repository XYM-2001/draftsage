"""Typed configuration management for DraftSage.

Loads settings from `config.yaml` (if present) and environment variables (`.env`),
never persisting secrets into tracked repository files.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Any, Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator

REPO_ROOT = Path(__file__).resolve().parents[2]
ALLOWED_SECRET_KEYS = frozenset(
    {"RIOT_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY", "GEMINI_RELAY_PASSCODE"}
)
_LOCAL_HTTP_BASE_URL_RE = re.compile(r"^http://(127\.0\.0\.1|localhost)(:\d+)?(/|$)", re.IGNORECASE)


def is_safe_provider_base_url(url: str) -> bool:
    """Return True when url is empty or uses https:// or localhost/127.0.0.1 http://."""
    cleaned = (url or "").strip()
    if not cleaned:
        return True
    if any(ch.isspace() for ch in cleaned):
        return False
    low = cleaned.lower()
    if low.startswith("https://") and len(cleaned) > len("https://") and not cleaned[8:].startswith("/"):
        return True
    return bool(_LOCAL_HTTP_BASE_URL_RE.match(cleaned))


def is_frozen() -> bool:
    """Return True when running as a standalone PyInstaller executable."""
    return bool(getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"))


def bundle_root() -> Path:
    """Return read-only bundled assets root (PyInstaller _MEIPASS or repo root)."""
    if is_frozen():
        return Path(getattr(sys, "_MEIPASS"))
    return REPO_ROOT


def _dir_is_writable(path: Path) -> bool:
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / ".draftsage_write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return True
    except OSError:
        return False


def app_storage_dir() -> Path:
    """Return writable local directory for `.env`, `config.yaml`, and `data/cache.db`.

    - Source mode: repository root (or current working directory).
    - Frozen desktop app mode: standard per-user OS app data folder (`%APPDATA%\\DraftSage`,
      `~/Library/Application Support/DraftSage`, `~/.config/draftsage`) so API keys survive
      app updates and signed/MSIX installs stay clean. Respects legacy portable `.env` /
      `config.yaml` if already present beside the executable.
    """
    if is_frozen():
        exe_dir = Path(sys.executable).resolve().parent
        # Preserve portable mode if user already placed .env or config.yaml beside the binary
        if (
            ".app/Contents/MacOS" not in str(exe_dir).replace("\\", "/")
            and ((exe_dir / ".env").is_file() or (exe_dir / "config.yaml").is_file())
            and _dir_is_writable(exe_dir)
        ):
            return exe_dir
        if os.name == "nt":
            base = Path(os.getenv("APPDATA") or Path.home() / "AppData" / "Roaming")
            target = base / "DraftSage"
        elif sys.platform == "darwin":
            target = Path.home() / "Library" / "Application Support" / "DraftSage"
        else:
            target = Path(os.getenv("XDG_CONFIG_HOME") or Path.home() / ".config") / "draftsage"
        if _dir_is_writable(target):
            return target
        if _dir_is_writable(exe_dir):
            return exe_dir
        target.mkdir(parents=True, exist_ok=True)
        return target

    if (REPO_ROOT / "pyproject.toml").exists():
        return REPO_ROOT
    return Path.cwd()


def default_env_path() -> Path:
    if not is_frozen():
        cwd_env = Path.cwd() / ".env"
        if cwd_env.exists():
            return cwd_env
    return app_storage_dir() / ".env"


def default_config_path() -> Path:
    if not is_frozen():
        cwd_cfg = Path.cwd() / "config.yaml"
        if cwd_cfg.exists():
            return cwd_cfg
    return app_storage_dir() / "config.yaml"


def default_data_dir(configured: str = "data") -> Path:
    p = Path(configured)
    if p.is_absolute():
        return p
    return app_storage_dir() / p


# Load local gitignored .env from app storage dir and/or working directory
load_dotenv(app_storage_dir() / ".env", override=False)
load_dotenv(Path.cwd() / ".env", override=False)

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
    "me1": "europe",
    "kr": "asia",
    "jp1": "asia",
    "oc1": "sea",
    "sg2": "sea",
    "tw2": "sea",
    "vn2": "sea",
    "ph2": "sea",
    "th2": "sea",
}


def account_region_for_platform(platform: str) -> str:
    """Resolve Riot ACCOUNT-V1 routing region (maps 'sea' -> 'asia')."""
    region = PLATFORM_TO_REGION.get((platform or "").strip().lower(), "americas")
    return "asia" if region == "sea" else region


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
    daily_request_cap: int = Field(default=0, ge=0)
    daily_token_cap: int = Field(default=0, ge=0)
    monthly_request_cap: int = Field(default=0, ge=0)
    monthly_token_cap: int = Field(default=0, ge=0)
    monthly_usd_cap: float = Field(default=0.0, ge=0.0)
    timeout_seconds: float = Field(default=35.0, ge=5.0, le=120.0)
    cli_binary: str = "agy"
    base_url: str = ""
    thinking_level: Literal["minimal", "low", "medium", "high"] = "minimal"
    service_tier: Literal["standard", "priority"] = "standard"
    use_opgg_mcp_directly: bool = False

    @field_validator("base_url")
    @classmethod
    def _validate_base_url(cls, value: str) -> str:
        cleaned = (value or "").strip()
        if not is_safe_provider_base_url(cleaned):
            raise ValueError(
                "base_url must start with https://, http://127.0.0.1, or http://localhost."
            )
        return cleaned


def default_providers() -> dict[str, ProviderConfig]:
    raw_agy_budget = os.getenv("DRAFTSAGE_ANTIGRAVITY_SOFT_TOKEN_BUDGET", "500000").strip()
    try:
        agy_budget = max(0, int(raw_agy_budget)) if raw_agy_budget else 500000
    except ValueError:
        agy_budget = 500000
    raw_gemini_base_url = os.getenv("DRAFTSAGE_GEMINI_BASE_URL", "").strip()
    gemini_base_url = raw_gemini_base_url if is_safe_provider_base_url(raw_gemini_base_url) else ""
    return {
        "antigravity_cli": ProviderConfig(
            enabled=True,
            model=os.getenv("DRAFTSAGE_ANTIGRAVITY_MODEL", "gemini-helium-low"),
            soft_token_budget=agy_budget,
            timeout_seconds=12.0,
            cli_binary="agy",
        ),
        "antigravity_sdk": ProviderConfig(
            enabled=False,
            model="gemini-helium",
            soft_token_budget=150000,
            timeout_seconds=12.0,
            use_opgg_mcp_directly=False,
        ),
        "gemini_api": ProviderConfig(
            enabled=True,
            model=os.getenv("DRAFTSAGE_GEMINI_MODEL", "gemini-helium"),
            base_url=gemini_base_url,
            soft_token_budget=max(0, _safe_env_int("DRAFTSAGE_GEMINI_SOFT_TOKEN_BUDGET", 500000)),
            daily_request_cap=max(0, _safe_env_int("DRAFTSAGE_GEMINI_DAILY_REQUEST_CAP", 0)),
            monthly_token_cap=max(0, _safe_env_int("DRAFTSAGE_GEMINI_MONTHLY_TOKEN_CAP", 0)),
            monthly_usd_cap=max(0.0, _safe_env_float("DRAFTSAGE_GEMINI_MONTHLY_USD_CAP", 0.0)),
            timeout_seconds=10.0,
            thinking_level="minimal",
            service_tier="standard",
        ),
        "openai_compatible": ProviderConfig(
            enabled=False,
            model=os.getenv("DRAFTSAGE_OPENAI_MODEL", "qwen2.5:14b"),
            base_url=os.getenv("DRAFTSAGE_OPENAI_BASE_URL", "http://localhost:11434/v1"),
            soft_token_budget=0,
            timeout_seconds=14.0,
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


class UpdateConfig(BaseModel):
    enabled: bool = True
    auto_install: bool = True
    check_interval_hours: int = Field(default=6, ge=1, le=168)
    github_repo: str = "XYM-2001/draftsage"


class OverlayConfig(BaseModel):
    enabled: bool = True
    auto_show_on_augment: bool = True
    auto_hide_after_pick: bool = True
    auto_scan_ocr: bool = True
    position: Literal["top", "bottom", "top_right"] = "top"
    opacity: float = Field(default=0.94, ge=0.65, le=1.0)
    compact_mode: bool = False


class AppConfig(BaseModel):
    riot: RiotConfig = Field(default_factory=RiotConfig)
    opgg: OpggConfig = Field(default_factory=OpggConfig)
    lcu: LcuConfig = Field(default_factory=LcuConfig)
    llm: LlmConfig = Field(default_factory=LlmConfig)
    notifications: NotificationConfig = Field(default_factory=NotificationConfig)
    updates: UpdateConfig = Field(default_factory=UpdateConfig)
    overlay: OverlayConfig = Field(default_factory=OverlayConfig)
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
        self._overrides[env_var] = (value or "").strip()

    def has_key(self, env_var: str) -> bool:
        return bool(self.get(env_var))

    def status_summary(self) -> dict[str, bool]:
        return {
            "riot_api_key_configured": self.has_key("RIOT_API_KEY"),
            "gemini_api_key_configured": self.has_key("GEMINI_API_KEY"),
            "openai_api_key_configured": self.has_key("OPENAI_API_KEY"),
            "gemini_relay_passcode_configured": self.has_key("GEMINI_RELAY_PASSCODE"),
        }


def _safe_env_int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _safe_env_float(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def load_config(config_path: Path | None = None) -> AppConfig:
    """Load AppConfig from YAML file overlaid with environment variables."""
    raw: dict[str, Any] = {}
    path = config_path or default_config_path()
    if path.exists():
        try:
            loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                raw = loaded
        except (OSError, yaml.YAMLError):
            raw = {}

    try:
        cfg = AppConfig.model_validate(raw)
    except Exception:
        cfg = AppConfig()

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
    agy_cfg = cfg.llm.providers.get("antigravity_cli")
    if agy_cfg is not None:
        if os.getenv("DRAFTSAGE_ANTIGRAVITY_SOFT_TOKEN_BUDGET"):
            agy_cfg.soft_token_budget = max(
                0,
                _safe_env_int(
                    "DRAFTSAGE_ANTIGRAVITY_SOFT_TOKEN_BUDGET", agy_cfg.soft_token_budget
                ),
            )
    gemini_cfg = cfg.llm.providers.get("gemini_api")
    if gemini_cfg is not None:
        if os.getenv("DRAFTSAGE_GEMINI_BASE_URL") is not None:
            raw_base = os.getenv("DRAFTSAGE_GEMINI_BASE_URL", "").strip()
            if is_safe_provider_base_url(raw_base):
                gemini_cfg.base_url = raw_base
        if os.getenv("DRAFTSAGE_GEMINI_DAILY_REQUEST_CAP"):
            gemini_cfg.daily_request_cap = max(
                0, _safe_env_int("DRAFTSAGE_GEMINI_DAILY_REQUEST_CAP", gemini_cfg.daily_request_cap)
            )
        if os.getenv("DRAFTSAGE_GEMINI_MONTHLY_TOKEN_CAP"):
            gemini_cfg.monthly_token_cap = max(
                0, _safe_env_int("DRAFTSAGE_GEMINI_MONTHLY_TOKEN_CAP", gemini_cfg.monthly_token_cap)
            )
        if os.getenv("DRAFTSAGE_GEMINI_MONTHLY_USD_CAP"):
            gemini_cfg.monthly_usd_cap = max(
                0.0, _safe_env_float("DRAFTSAGE_GEMINI_MONTHLY_USD_CAP", gemini_cfg.monthly_usd_cap)
            )
        if os.getenv("DRAFTSAGE_GEMINI_SOFT_TOKEN_BUDGET"):
            gemini_cfg.soft_token_budget = max(
                0, _safe_env_int("DRAFTSAGE_GEMINI_SOFT_TOKEN_BUDGET", gemini_cfg.soft_token_budget)
            )
    if mcp_url := os.getenv("DRAFTSAGE_OPGG_MCP_URL"):
        cfg.opgg.mcp_url = mcp_url
    if tier := os.getenv("DRAFTSAGE_OPGG_TIER"):
        cfg.opgg.tier = tier
    if priority := os.getenv("DRAFTSAGE_OPGG_RANKING_PRIORITY"):
        if priority.lower() in {"win_rate", "tier"}:
            cfg.opgg.ranking_priority = priority.lower()  # type: ignore[assignment]
    if os.getenv("DRAFTSAGE_OPGG_MIN_PICK_RATE"):
        min_pr = _safe_env_float("DRAFTSAGE_OPGG_MIN_PICK_RATE", cfg.opgg.min_pick_rate)
        cfg.opgg.min_pick_rate = max(0.0, min(10.0, min_pr))
    if lockfile := os.getenv("DRAFTSAGE_LCU_LOCKFILE_PATH"):
        cfg.lcu.lockfile_path = lockfile
    if host := os.getenv("DRAFTSAGE_HOST"):
        cfg.host = host
    if os.getenv("DRAFTSAGE_PORT"):
        port_val = _safe_env_int("DRAFTSAGE_PORT", cfg.port)
        if 1 <= port_val <= 65535:
            cfg.port = port_val

    return cfg


def save_config(cfg: AppConfig, config_path: Path | None = None) -> None:
    """Persist non-secret configuration to local gitignored `config.yaml`."""
    path = config_path or default_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = cfg.model_dump(mode="json")
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def save_secrets_to_env(
    secrets: dict[str, str],
    env_path: Path | None = None,
) -> Path:
    """Persist user-supplied API keys into local gitignored `.env` (never tracked files).

    Passing an empty string for an allowed key removes it from `.env` and `os.environ`.
    Preserves existing comments and unrelated environment variables in `.env`.
    """
    filtered = {
        k: v.strip()
        for k, v in secrets.items()
        if k in ALLOWED_SECRET_KEYS and v is not None and v.strip()
    }
    to_clear = {
        k
        for k, v in secrets.items()
        if k in ALLOWED_SECRET_KEYS and v is not None and not v.strip()
    }
    path = env_path or default_env_path()
    for key in to_clear:
        os.environ.pop(key, None)
    if not filtered and not to_clear:
        return path
    if not filtered and not path.exists():
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        lines = path.read_text(encoding="utf-8").splitlines()
    else:
        example = path.parent / ".env.example"
        lines = (
            example.read_text(encoding="utf-8").splitlines()
            if example.exists()
            else ["# DraftSage Local Secrets (gitignored — NEVER commit this file)"]
        )

    remaining = dict(filtered)
    updated_lines: list[str] = []
    for line in lines:
        if any(re.match(rf"^\s*{re.escape(key)}\s*=", line) for key in to_clear):
            continue
        matched_key = None
        for key in list(remaining):
            if re.match(rf"^\s*{re.escape(key)}\s*=", line):
                matched_key = key
                break
        if matched_key is not None:
            val = remaining.pop(matched_key).replace("\r", "").replace("\n", "")
            updated_lines.append(f"{matched_key}={val}")
        else:
            updated_lines.append(line)

    for key, val in remaining.items():
        clean_val = val.replace("\r", "").replace("\n", "")
        updated_lines.append(f"{key}={clean_val}")

    content = ("\n".join(updated_lines) + "\n") if updated_lines else ""
    path.write_text(content, encoding="utf-8")
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    return path
