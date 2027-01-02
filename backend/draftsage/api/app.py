"""FastAPI + WebSocket backend for DraftSage.

Provides:
- Real-time WebSocket push (`/ws/draft`) when it becomes the user's turn to Ban or Pick
- REST endpoints for Riot ID sync, configurable LLM provider chain, Antigravity->Gemini
  failover testing, interactive Draft Simulator, and live Riot Compliance audit reporting
- Serves compiled React/Vite frontend automatically when `frontend/dist` exists
"""

from __future__ import annotations

import asyncio
import gc
import hashlib
import json
import logging
import math
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError

from draftsage import APP_NAME, __version__
from draftsage.agent.draft_agent import DraftAdvisorAgent
from draftsage.compliance.audit import run_compliance_audit
from draftsage.compliance.policy import RIOT_LEGAL_DISCLAIMER
from draftsage.config import (
    ALLOWED_SECRET_KEYS,
    AppConfig,
    SecretStore,
    account_region_for_platform,
    bundle_root,
    default_data_dir,
    load_config,
    save_config,
    save_secrets_to_env,
)
from draftsage.llm.router import LLMRouter
from draftsage.llm.schemas import DraftRecommendationResponse, FailoverEvent
from draftsage.services.cache import SqliteCache
from draftsage.services.comp_scorer import score_team_comps, should_score_comp
from draftsage.services.ddragon import DataDragonService
from draftsage.services.draft_simulator import DraftSimulator
from draftsage.services.lcu_watcher import (
    BanEntry,
    BenchChampion,
    CompScorecard,
    DraftState,
    LcuWatcher,
    _compute_auto_push_turn_key,
    build_non_draft_state,
    compute_team_comp,
)
from draftsage.services.augment_screen_scanner import (
    AugmentScreenScanner,
    ScreenScanResult,
)
from draftsage.services.live_game import (
    LiveGameState,
    ReadOnlyLiveGameClient,
    count_enemy_comp_traits,
)
from draftsage.services.mayhem_advisor import MayhemAugmentEvaluation, evaluate_augment_offer
from draftsage.services.opgg_mcp import OpggMcpClient
from draftsage.services.riot_api import PlayerProfile, RiotApiClient, RiotApiError, normalize_riot_id
from draftsage.services.updater import AutoUpdater, UpdateStatus

logger = logging.getLogger(__name__)

_OVERLAY_WS_EVENTS = frozenset({"mayhem_overlay_state", "live_game_state"})


def _refresh_manual_fingerprint(draft: DraftState) -> None:
    """Recompute draft_fingerprint after manual board, ban, bench, or role edits."""
    raw = json.dumps(
        {
            "source": draft.source,
            "game_mode": draft.game_mode,
            "local_role": draft.local_role,
            "phase": draft.phase,
            "is_my_turn": draft.is_my_turn,
            "turn_action_type": draft.turn_action_type,
            "my_team": [(s.cell_id, s.champion_id, s.intent_champion_name, s.assigned_role) for s in draft.my_team],
            "their_team": [(s.cell_id, s.champion_id, s.intent_champion_name, s.assigned_role) for s in draft.their_team],
            "my_bans": [b.champion_id for b in draft.my_bans],
            "their_bans": [b.champion_id for b in draft.their_bans],
            "bench": [b.champion_id for b in draft.bench_champions],
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    draft.draft_fingerprint = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


class StaticCacheHeaderMiddleware:
    """Pure-ASGI middleware that attaches Cache-Control headers without BaseHTTPMiddleware overhead."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        path = scope.get("path", "")
        if path.startswith("/assets/"):
            header_val = b"public, max-age=31536000, immutable"
        elif path == "/" or path.endswith(".html"):
            header_val = b"no-cache"
        else:
            await self.app(scope, receive, send)
            return

        async def _send_with_cache(message: dict[str, Any]) -> None:
            if message.get("type") == "http.response.start":
                headers = list(message.get("headers") or [])
                if not any(k.lower() == b"cache-control" for k, _ in headers):
                    headers.append((b"cache-control", header_val))
                    message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, _send_with_cache)


class ConnectionManager:
    """Broadcasts live draft turns, AI recommendations, and LLM failover events over WebSocket."""

    def __init__(self) -> None:
        self._connections: dict[WebSocket, str] = {}

    async def connect(self, ws: WebSocket, channel: str = "all") -> None:
        await ws.accept()
        self._connections[ws] = "overlay" if channel == "overlay" else "all"

    def disconnect(self, ws: WebSocket) -> None:
        self._connections.pop(ws, None)

    def has_subscribers(self, event_type: str) -> bool:
        if not self._connections:
            return False
        if event_type in _OVERLAY_WS_EVENTS:
            return True
        return any(ch != "overlay" for ch in self._connections.values())

    async def broadcast_model(self, event_type: str, model: BaseModel) -> None:
        """Skip expensive Pydantic model_dump serialization when no matching client is connected."""
        if not self.has_subscribers(event_type) and "broadcast" not in self.__dict__:
            return
        await self.broadcast(event_type, model.model_dump(mode="json"))

    async def broadcast(self, event_type: str, payload: Any) -> None:
        if not self._connections:
            return
        targets = [
            ws
            for ws, ch in list(self._connections.items())
            if ch != "overlay" or event_type in _OVERLAY_WS_EVENTS
        ]
        if not targets:
            return
        raw = json.dumps({"type": event_type, "payload": payload}, separators=(",", ":"))

        async def _send_one(ws: WebSocket) -> WebSocket | None:
            try:
                await asyncio.wait_for(ws.send_text(raw), timeout=3.0)
                return None
            except Exception:
                return ws

        results = await asyncio.gather(*(_send_one(ws) for ws in targets))
        for ws in results:
            if ws is not None:
                self.disconnect(ws)

    async def close_all(self) -> None:
        for ws in list(self._connections.keys()):
            try:
                await ws.close(code=1001)
            except Exception:
                pass
            self.disconnect(ws)


class MayhemOverlayState(BaseModel):
    """Live runtime state for the embedded in-game ARAM: Mayhem augment HUD."""

    visible: bool = False
    native_overlay_supported: bool = False
    ocr_backend: str = "unavailable"
    ocr_scanning: bool = False
    source: str = "idle"
    champion_name: str = ""
    champion_icon_url: str = ""
    offered: list[str] = Field(default_factory=lambda: ["", "", ""])
    rarity: str = "auto"
    refreshes_available: list[bool] = Field(default_factory=lambda: [True, True, True])
    picked_augments: list[str] = Field(default_factory=list)
    already_seen: list[str] = Field(default_factory=list)
    command_line_headliner: bool = False
    detection_confidence: float = 0.0
    last_ocr_scan_at: float = 0.0
    last_scan_latency_ms: int = 0
    last_scan_error: str = ""
    evaluation: MayhemAugmentEvaluation | None = None
    auto_show_on_augment: bool = True
    auto_hide_after_pick: bool = True
    auto_scan_ocr: bool = True
    position: str = "top"
    opacity: float = 0.94
    compact_mode: bool = False


class MayhemOverlayActionRequest(BaseModel):
    """Interactive action from either the floating in-game HUD or main Mayhem view."""

    action: str = Field(
        ...,
        pattern="^(pick_slot|refresh_slot|set_slots|set_picked|clear_offer|reset_match|toggle_compact)$",
    )
    slot_index: int | None = Field(default=None, ge=0, le=2)
    augment_name: str = ""
    offered: list[str] | None = None
    rarity: str | None = Field(default=None, pattern="^(auto|silver|gold|prismatic)$")
    refreshes_available: list[bool] | None = Field(default=None, min_length=3, max_length=3)
    picked_augments: list[str] | None = None
    champion_name: str | None = None
    command_line_headliner: bool | None = None


class AppStateContainer:
    """Holds live services and runtime draft state."""

    def __init__(
        self,
        config: AppConfig | None = None,
        secrets: SecretStore | None = None,
        cache_path: Path | str | None = None,
        start_lcu: bool = True,
    ) -> None:
        self.config = config or load_config()
        self.secrets = secrets or SecretStore()
        self.ws_manager = ConnectionManager()
        self.cache = SqliteCache(cache_path or default_data_dir(self.config.data_dir) / "cache.db")
        self.ddragon = DataDragonService(cache=self.cache)
        self.opgg = OpggMcpClient(
            mcp_url=self.config.opgg.mcp_url,
            tier=self.config.opgg.tier,
            ranking_priority=self.config.opgg.ranking_priority,
            min_pick_rate=self.config.opgg.min_pick_rate,
            cache=self.cache,
            cache_ttl_seconds=self.config.opgg.cache_ttl_seconds,
        )
        self.riot = RiotApiClient(self.secrets, self.ddragon, cache=self.cache, opgg=self.opgg)
        self.router = LLMRouter(
            config=self.config,
            secrets=self.secrets,
            on_failover=self._handle_failover,
            enable_response_cache=True,
            cache=self.cache,
        )
        self.agent = DraftAdvisorAgent(self.ddragon, self.opgg, self.router)
        self.simulator = DraftSimulator(self.ddragon)
        self.lcu_watcher = LcuWatcher(
            ddragon=self.ddragon,
            on_draft_update=self._handle_lcu_update,
            lockfile_path=self.config.lcu.lockfile_path,
            poll_interval=self.config.lcu.poll_interval_seconds,
            default_role=self.config.riot.preferred_role,
        )
        self.live_game = ReadOnlyLiveGameClient(self.ddragon)
        self.start_lcu = start_lcu

        self.current_profile: PlayerProfile | None = None
        # Default to real live status (waiting for League Client / Lobby / ChampSelect) — never fake picks!
        self.current_draft: DraftState = build_non_draft_state(
            gameflow_phase="Offline",
            lcu_connected=False,
            default_role=self.config.riot.preferred_role,
        )
        self.current_live_game: LiveGameState = LiveGameState()
        self.updater = AutoUpdater(
            config=self.config.updates,
            current_version=__version__,
            on_status_change=self._handle_update_status,
            is_match_busy=self.is_match_busy,
        )
        self.last_locked_champion: str = ""
        self.last_locked_mode: str = ""
        self.last_locked_queue_id: int = 0
        self.last_locked_queue_name: str = ""
        self._comp_score_cache: tuple[str, CompScorecard] | None = None
        self.latest_recommendation: DraftRecommendationResponse | None = None
        self._recommend_lock = asyncio.Lock()
        self._sync_lock = asyncio.Lock()
        self._shutting_down: bool = False
        self._bg_llm_task: asyncio.Task[None] | None = None
        self._profile_rec_refresh_task: asyncio.Task[Any] | None = None
        self._mayhem_prewarm_task: asyncio.Task[None] | None = None
        self._matchup_prewarm_task: asyncio.Task[None] | None = None
        self._pending_matchup_prewarm_draft: DraftState | None = None
        self._ban_prefetch_task: asyncio.Task[None] | None = None
        self._ban_prefetch_session_key: str = ""
        self._llm_prewarm_task: asyncio.Task[None] | None = None
        self._llm_stop_task: asyncio.Task[None] | None = None
        self._scanner_close_task: asyncio.Task[None] | None = None
        self._reclaim_task: asyncio.Task[None] | None = None
        self._last_matchup_prewarm_key: str = ""
        self._live_sync_task: asyncio.Task[None] | None = None
        self._was_in_active_game: bool = False
        self._post_game_sync_task: asyncio.Task[Any] | None = None
        self._auto_profile_sync_task: asyncio.Task[Any] | None = None
        self._ai_playstyle_task: asyncio.Task[Any] | None = None
        self._last_lcu_summoner_key: str = ""
        self._rec_generation: int = 0
        self.augment_scanner = AugmentScreenScanner()
        self.overlay_controller: Any = None
        self._mayhem_ocr_task: asyncio.Task[None] | None = None
        self._ocr_candidate_slots: list[str] | None = None
        self._ocr_candidate_streak: int = 0
        self._ocr_miss_streak: int = 0
        self._overlay_dismissed_signature: tuple[str, ...] | None = None
        self._overlay_lock = asyncio.Lock()
        self.overlay_state = MayhemOverlayState(
            native_overlay_supported=False,
            ocr_backend=self.augment_scanner.backend_name,
            auto_show_on_augment=self.config.overlay.auto_show_on_augment,
            auto_hide_after_pick=self.config.overlay.auto_hide_after_pick,
            auto_scan_ocr=self.config.overlay.auto_scan_ocr,
            position=self.config.overlay.position,
            opacity=self.config.overlay.opacity,
            compact_mode=self.config.overlay.compact_mode,
        )

    def is_match_busy(self) -> bool:
        """Return True while the player is in Champ Select, Ready Check, or an active match."""
        if self.current_live_game.in_game:
            return True
        return self.current_draft.gameflow_phase in {
            "ChampSelect",
            "ReadyCheck",
            "InProgress",
            "Reconnect",
        }

    async def _handle_update_status(self, status: UpdateStatus) -> None:
        await self.ws_manager.broadcast_model("update_status", status)

    async def startup(self) -> None:
        self._main_loop = asyncio.get_running_loop()
        await self.ddragon.refresh()
        # Rebuild simulator now that Data Dragon catalog is refreshed
        self.simulator = DraftSimulator(self.ddragon)
        try:
            self.current_profile = await self.riot.get_player_profile(
                game_name=self.config.riot.game_name,
                tag_line=self.config.riot.tag_line,
                platform=self.config.riot.platform,
                preferred_role=self.config.riot.preferred_role,
                match_count=self.config.riot.match_history_count,
            )
        except Exception as exc:
            logger.warning(
                "Initial Riot API profile sync failed (%s); falling back to demo profile until re-synced.",
                exc,
            )
            from draftsage.services.riot_api import build_demo_player_profile

            self.current_profile = build_demo_player_profile(
                ddragon=self.ddragon,
                game_name=self.config.riot.game_name or "DraftTester",
                tag_line=self.config.riot.tag_line or "NA1",
                platform=self.config.riot.platform,
                preferred_role=self.config.riot.preferred_role,
            )
        if self.start_lcu and self.config.lcu.enabled:
            # Immediately probe actual League Client status before serving requests
            live = await self.lcu_watcher.poll_once(emit=False)
            self.current_draft = live
            self.lcu_watcher._last_fingerprint = live.draft_fingerprint
            ls = getattr(self.lcu_watcher, "local_summoner", None)
            if ls and getattr(ls, "game_name", "") and getattr(ls, "tag_line", ""):
                ls_plat = (getattr(ls, "platform", "") or self.config.riot.platform).lower()
                ls_key = f"{ls_plat}:{ls.game_name.lower()}#{ls.tag_line.lower()}"
                should_auto_sync = (
                    not self.config.riot.game_name
                    or self.current_profile is None
                    or getattr(self.current_profile, "auto_detected", False)
                    or self.current_profile.data_source == "demo_profile"
                )
                if should_auto_sync and (not self.config.riot.game_name or ls_key != self._last_lcu_summoner_key):
                    self._schedule_auto_profile_sync(ls)
                else:
                    self._last_lcu_summoner_key = ls_key
            self.lcu_watcher.start()
            if live.gameflow_phase in {"InProgress", "Reconnect"}:
                self._start_live_game_monitor()
            # Pre-warm all 5 OP.GG lanes in background so the first draft turn has 0ms OP.GG wait
            self._prewarm_task = asyncio.create_task(self._prewarm_opgg(), name="draftsage-opgg-prewarm")
        else:
            self._prewarm_task = None
        if not self.is_match_busy():
            self._schedule_ai_playstyle_refinement()
        if self.start_lcu and self.config.updates.enabled:
            self.updater.start_background_loop()
        gc.collect()

    @staticmethod
    def _profile_identity_fp(profile: PlayerProfile | None) -> tuple[bool, str, str]:
        if profile is None:
            return (False, "", "")
        is_real = profile.data_source != "demo_profile"
        pk = f"{profile.platform.lower()}:{profile.game_name.lower()}#{profile.tag_line.lower()}"
        ps = getattr(profile, "playstyle", None)
        fp = str(getattr(ps, "data_fingerprint", "") or "") if ps is not None else ""
        return (is_real, pk, fp)

    def _on_profile_changed(
        self,
        old_profile: PlayerProfile | None,
        new_profile: PlayerProfile | None,
    ) -> None:
        if self._shutting_down:
            return
        old_real, old_pk, old_fp = self._profile_identity_fp(old_profile)
        new_real, new_pk, new_fp = self._profile_identity_fp(new_profile)
        changed = (not old_real and new_real) or (old_pk != new_pk) or (old_fp != new_fp)
        if not changed:
            return
        self._cancel_ban_prefetch()
        if (
            self.current_draft.source == "lcu"
            and self.current_draft.gameflow_phase == "ChampSelect"
            and (self.current_draft.phase or "").upper() == "PLANNING"
        ):
            self._schedule_ban_prefetch(self.current_draft)
        if (
            self.current_draft
            and self.current_draft.is_my_turn
            and self.latest_recommendation is not None
        ):
            old_task = self._profile_rec_refresh_task
            if old_task and not old_task.done():
                old_task.cancel()
            auto_flag = self.latest_recommendation.auto_pushed

            async def _refresh() -> None:
                try:
                    await self.push_instant_then_background_llm(
                        auto_pushed=auto_flag,
                        run_llm=True,
                    )
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.debug("Profile-change recommendation refresh skipped: %s", exc)

            try:
                loop = asyncio.get_running_loop()
                self._profile_rec_refresh_task = loop.create_task(
                    _refresh(), name="draftsage-profile-rec-refresh"
                )
            except RuntimeError:
                pass

    def _schedule_auto_profile_sync(self, summoner: Any) -> None:
        game_name = str(getattr(summoner, "game_name", "") or "").strip() if summoner else ""
        tag_line = str(getattr(summoner, "tag_line", "") or "").strip() if summoner else ""
        if not game_name or not tag_line:
            return
        platform = (str(getattr(summoner, "platform", "") or "") or self.config.riot.platform).lower()
        summoner_key = f"{platform}:{game_name.lower()}#{tag_line.lower()}"
        self._last_lcu_summoner_key = summoner_key
        existing = getattr(self, "_auto_profile_sync_task", None)
        if existing and not existing.done():
            existing.cancel()

        async def _run() -> None:
            try:
                profile = await self.riot.get_player_profile(
                    game_name=game_name,
                    tag_line=tag_line,
                    platform=platform,
                    preferred_role=self.config.riot.preferred_role,
                    match_count=self.config.riot.match_history_count,
                    auto_detected=True,
                )
                if (
                    profile.data_source == "demo_profile"
                    and self.current_profile is not None
                    and self.current_profile.data_source != "demo_profile"
                ):
                    return
                if (
                    self.config.riot.game_name
                    and self.current_profile is not None
                    and self.current_profile.data_source != "demo_profile"
                    and not getattr(self.current_profile, "auto_detected", False)
                ):
                    return
                old_profile = self.current_profile
                self.current_profile = profile
                await self.ws_manager.broadcast_model("player_profile", profile)
                self._on_profile_changed(old_profile, profile)
                self._schedule_ai_playstyle_refinement()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.debug("Auto profile sync skipped for %s#%s: %s", game_name, tag_line, exc)

        self._auto_profile_sync_task = asyncio.create_task(_run(), name="draftsage-auto-profile-sync")

    def _schedule_post_game_sync(self) -> None:
        existing = getattr(self, "_post_game_sync_task", None)
        if existing and not existing.done():
            existing.cancel()

        async def _run() -> None:
            try:
                await asyncio.sleep(15.0)
                if self.is_match_busy():
                    return
                if self.config.riot.game_name and self.config.riot.tag_line:
                    game_name = self.config.riot.game_name
                    tag_line = self.config.riot.tag_line
                    platform = self.config.riot.platform
                    auto_detected = False
                elif (
                    self.current_profile is not None
                    and self.current_profile.data_source != "demo_profile"
                    and self.current_profile.game_name
                    and self.current_profile.tag_line
                ):
                    game_name = self.current_profile.game_name
                    tag_line = self.current_profile.tag_line
                    platform = self.current_profile.platform or self.config.riot.platform
                    auto_detected = bool(getattr(self.current_profile, "auto_detected", False))
                else:
                    ls = getattr(self.lcu_watcher, "local_summoner", None)
                    if not (ls and getattr(ls, "game_name", "") and getattr(ls, "tag_line", "")):
                        return
                    game_name = ls.game_name
                    tag_line = ls.tag_line
                    platform = (getattr(ls, "platform", "") or self.config.riot.platform).lower()
                    auto_detected = True

                profile = await self.riot.get_player_profile(
                    game_name=game_name,
                    tag_line=tag_line,
                    platform=platform,
                    preferred_role=self.config.riot.preferred_role,
                    match_count=self.config.riot.match_history_count,
                    force_refresh=True,
                    auto_detected=auto_detected,
                )
                old_profile = self.current_profile
                self.current_profile = profile
                await self.ws_manager.broadcast_model("player_profile", profile)
                self._on_profile_changed(old_profile, profile)
                self._schedule_ai_playstyle_refinement()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.debug("Post-game profile sync skipped: %s", exc)

        self._post_game_sync_task = asyncio.create_task(_run(), name="draftsage-post-game-sync")

    def _schedule_ai_playstyle_refinement(self) -> None:
        if self.is_match_busy():
            return
        profile = self.current_profile
        if profile is None or profile.data_source == "demo_profile":
            return
        playstyle = getattr(profile, "playstyle", None)
        if playstyle is None or playstyle.sample_games < 10:
            return
        if not self.router.has_eligible_remote_provider():
            return
        if not profile.game_name or not profile.tag_line:
            return
        existing = getattr(self, "_ai_playstyle_task", None)
        if existing and not existing.done():
            return
        player_key = f"{profile.platform.lower()}:{profile.game_name.lower()}#{profile.tag_line.lower()}"
        playstyle_snapshot = playstyle.model_copy(deep=True)

        async def _run() -> None:
            try:
                from draftsage.services.playstyle import refine_playstyle_with_ai

                refined = await refine_playstyle_with_ai(
                    playstyle_snapshot,
                    self.router,
                    cache=self.cache,
                    player_key=player_key,
                )
                cur = self.current_profile
                if cur is None:
                    return
                cur_key = f"{cur.platform.lower()}:{cur.game_name.lower()}#{cur.tag_line.lower()}"
                if cur_key != player_key:
                    return
                cur_ps = getattr(cur, "playstyle", None)
                if cur_ps is None or refined != cur_ps:
                    old_ps_fp = str(getattr(cur_ps, "data_fingerprint", "") or "") if cur_ps is not None else ""
                    new_ps_fp = str(getattr(refined, "data_fingerprint", "") or "")
                    cur.playstyle = refined
                    plat_l = cur.platform.lower()
                    riot_id_l = f"{cur.game_name}#{cur.tag_line}".lower()
                    for prefix in ("riot:profile", "opgg:profile"):
                        ck = f"{prefix}:{plat_l}:{riot_id_l}"
                        existing_cached = self.cache.get(ck)
                        if isinstance(existing_cached, dict):
                            existing_cached["playstyle"] = refined.model_dump(mode="json")
                            self.cache.set(ck, existing_cached, ttl_seconds=1800)
                    await self.ws_manager.broadcast_model("player_profile", cur)
                    if old_ps_fp != new_ps_fp:
                        self._cancel_ban_prefetch()
                        if (
                            self.current_draft.source == "lcu"
                            and self.current_draft.gameflow_phase == "ChampSelect"
                            and (self.current_draft.phase or "").upper() == "PLANNING"
                        ):
                            self._schedule_ban_prefetch(self.current_draft)
                        if (
                            self.current_draft
                            and self.current_draft.is_my_turn
                            and self.latest_recommendation is not None
                        ):
                            await self.push_instant_then_background_llm(
                                auto_pushed=self.latest_recommendation.auto_pushed,
                                run_llm=True,
                            )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.debug("AI playstyle refinement skipped: %s", exc)

        self._ai_playstyle_task = asyncio.create_task(_run(), name="draftsage-ai-playstyle")

    async def _prewarm_opgg(self) -> None:
        try:
            await self.opgg.get_all_roles_meta()
        except Exception as exc:
            logger.debug("Background OP.GG prewarm skipped: %s", exc)

    async def _prewarm_llm(self) -> None:
        try:
            await self.router.prewarm_primary_provider()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug("Background LLM prewarm skipped: %s", exc)

    def _schedule_llm_prewarm(self) -> None:
        task = getattr(self, "_llm_prewarm_task", None)
        if not task or task.done():
            self._llm_prewarm_task = asyncio.create_task(
                self._prewarm_llm(), name="draftsage-llm-prewarm"
            )

    def _schedule_matchup_prewarm(self, draft: DraftState) -> None:
        """Silently warm OP.GG counters/synergies for revealed picks & bans while waiting for your turn."""
        if draft.game_mode != "draft":
            return
        self_slot = next((s for s in draft.my_team if s.is_self), None)
        self_intent = (
            (self_slot.intent_champion_id, (self_slot.intent_champion_name or "").strip().lower())
            if self_slot and not self_slot.locked_in
            else (0, "")
        )
        prof_cur = getattr(self, "current_profile", None)
        prewarm_sig = json.dumps(
            {
                "role": draft.local_role,
                "profile_synced_at": int(getattr(prof_cur, "synced_at", 0) or 0),
                "self_intent_champion": self_intent,
                "their_picks": sorted(
                    (s.cell_id, s.champion_id, s.banned_champion_id)
                    for s in draft.their_team
                    if s.champion_id > 0 or s.banned_champion_id > 0
                ),
                "my_picks": sorted(
                    (s.cell_id, s.champion_id or s.intent_champion_id)
                    for s in draft.my_team
                    if not s.is_self and (s.champion_id > 0 or s.intent_champion_id > 0)
                ),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        if prewarm_sig == self._last_matchup_prewarm_key:
            return
        self._last_matchup_prewarm_key = prewarm_sig
        existing = getattr(self, "_matchup_prewarm_task", None)
        if existing and not existing.done():
            self._pending_matchup_prewarm_draft = draft.model_copy(deep=True)
            return
        snapshot = draft.model_copy(deep=True)

        async def _run(initial: DraftState) -> None:
            cur: DraftState | None = initial
            try:
                while cur is not None:
                    try:
                        fn = self.agent.prewarm_draft_matchups
                        if getattr(fn, "__func__", None) is DraftAdvisorAgent.prewarm_draft_matchups:
                            await fn(cur, profile=getattr(self, "current_profile", None))
                        else:
                            await fn(cur)
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        logger.debug("Background draft matchup prewarm skipped: %s", exc)
                    cur = getattr(self, "_pending_matchup_prewarm_draft", None)
                    self._pending_matchup_prewarm_draft = None
            finally:
                self._pending_matchup_prewarm_draft = None

        self._matchup_prewarm_task = asyncio.create_task(_run(snapshot), name="draftsage-matchup-prewarm")

    def _schedule_mayhem_prewarm(self, champion_name: str) -> None:
        if not champion_name:
            return
        info = self.ddragon.get_by_name(champion_name)
        if not info:
            return
        if self._mayhem_prewarm_task and not self._mayhem_prewarm_task.done():
            return

        async def _run() -> None:
            try:
                await self.opgg.get_champion_mayhem_augments(
                    champion_name=info.name,
                    champion_key=info.key,
                    champion_id=info.champion_id,
                    traits=list(info.traits),
                    damage_type=info.damage_type,
                )
            except Exception as exc:
                logger.debug("Background Mayhem augment prewarm skipped for %s: %s", info.name, exc)

        self._mayhem_prewarm_task = asyncio.create_task(_run(), name=f"draftsage-mayhem-prewarm-{info.key}")

    def _record_champ_select_context(self, draft: DraftState) -> None:
        self_slot = next((s for s in draft.my_team if s.is_self), None)
        champ = (self_slot.champion_name if self_slot else "") or ""
        if champ:
            self.last_locked_champion = champ
        if draft.game_mode:
            self.last_locked_mode = draft.game_mode
        if draft.queue_id:
            self.last_locked_queue_id = draft.queue_id
        q_name = str(getattr(draft, "queue_name", "") or "")
        if q_name:
            self.last_locked_queue_name = q_name
        if draft.game_mode == "aram_mayhem" and champ:
            self._schedule_mayhem_prewarm(champ)

    def _clear_last_locked_context(self) -> None:
        self.last_locked_champion = ""
        self.last_locked_mode = ""
        self.last_locked_queue_id = 0
        self.last_locked_queue_name = ""

    def suggested_mayhem_champion(self) -> str:
        """Best default champion for the In-Game Augment Advisor (live game > Champ Select > Jinx)."""
        if self.current_live_game.in_game and self.current_live_game.champion_name:
            return self.current_live_game.champion_name
        self_slot = next((s for s in self.current_draft.my_team if s.is_self and s.champion_name), None)
        if self_slot and self_slot.champion_name:
            return self_slot.champion_name
        if self.last_locked_champion:
            return self.last_locked_champion
        return "Jinx"

    @staticmethod
    def _live_game_signature(live: LiveGameState) -> tuple[Any, ...]:
        raw_time = live.game_time_seconds
        safe_time = (
            float(raw_time)
            if isinstance(raw_time, (int, float))
            and not isinstance(raw_time, bool)
            and math.isfinite(float(raw_time))
            else 0.0
        )
        safe_stats = tuple(
            sorted(
                (k, round(float(v), 2))
                for k, v in live.my_stats.items()
                if isinstance(v, (int, float))
                and not isinstance(v, bool)
                and math.isfinite(float(v))
            )
        )
        return (
            live.in_game,
            live.source,
            live.is_mayhem,
            live.champion_name,
            live.level,
            live.is_dead,
            live.unlocked_augment_slots,
            live.can_select_augment_now,
            live.build_archetype,
            tuple(live.items),
            safe_stats,
            int(safe_time // 5),
        )

    def _stop_live_game_monitor(self) -> None:
        task = getattr(self, "_live_sync_task", None)
        if task and not task.done():
            task.cancel()
        self._live_sync_task = None

    def _schedule_scanner_close(self) -> None:
        existing = getattr(self, "_scanner_close_task", None)
        if existing and not existing.done():
            return

        async def _close() -> None:
            try:
                await self.augment_scanner.aclose()
            except Exception:
                pass

        try:
            loop = asyncio.get_running_loop()
            self._scanner_close_task = loop.create_task(_close(), name="draftsage-ocr-close")
        except RuntimeError:
            pass

    async def _reclaim_idle_resources(
        self,
        *,
        release_overlay: bool = False,
        close_scanner: bool = False,
        close_live_http: bool = False,
    ) -> None:
        """Free warm workers, idle subprocesses/WebViews, idle HTTP pools, and expired caches."""
        try:
            await self.router.stop_warm_workers()
        except Exception:
            pass
        if close_scanner:
            try:
                await self.augment_scanner.aclose()
            except Exception:
                pass
        if release_overlay and self.overlay_controller is not None:
            rel_fn = getattr(self.overlay_controller, "release_idle", None)
            if callable(rel_fn):
                try:
                    rel_fn()
                except Exception:
                    pass
        if close_live_http:
            try:
                await self.live_game.aclose()
            except Exception:
                pass
        try:
            self.opgg.trim_expired_caches()
        except Exception:
            pass
        try:
            self.router.trim_expired_cache()
        except Exception:
            pass
        gc.collect()

    def _schedule_idle_reclaim(
        self,
        *,
        release_overlay: bool = False,
        close_scanner: bool = False,
        close_live_http: bool = False,
    ) -> None:
        existing = getattr(self, "_reclaim_task", None)
        if existing and not existing.done():
            return
        try:
            loop = asyncio.get_running_loop()
            self._reclaim_task = loop.create_task(
                self._reclaim_idle_resources(
                    release_overlay=release_overlay,
                    close_scanner=close_scanner,
                    close_live_http=close_live_http,
                ),
                name="draftsage-idle-reclaim",
            )
        except RuntimeError:
            pass

    def _start_live_game_monitor(self, poll_seconds: float = 4.0) -> None:
        """Poll official Riot Live Client Data API (127.0.0.1:2999) ONLY while InProgress.

        Uses 4s while connecting or in ARAM: Mayhem, and backs off to 15s once
        a non-Mayhem match (Summoner's Rift / standard ARAM) is confirmed.
        """
        existing = getattr(self, "_live_sync_task", None)
        if existing and not existing.done():
            return

        async def _loop() -> None:
            last_sig: tuple[Any, ...] | None = None
            try:
                while self.current_draft.gameflow_phase in {"InProgress", "Reconnect"}:
                    live = await self.sync_live_game(broadcast=False)
                    sig = self._live_game_signature(live)
                    if sig != last_sig:
                        last_sig = sig
                        await self.ws_manager.broadcast_model("live_game_state", live)
                    if (
                        live.source == "live_client_api"
                        and not live.is_mayhem
                        and live.normalized_mode != "aram_mayhem"
                    ):
                        delay = max(poll_seconds, 15.0)
                    else:
                        delay = poll_seconds
                    await asyncio.sleep(delay)
            except asyncio.CancelledError:
                return
            except Exception as exc:
                logger.debug("Live game monitor stopped cleanly: %s", exc)

        self._live_sync_task = asyncio.create_task(_loop(), name="draftsage-live-game-monitor")

    async def sync_live_game(self, broadcast: bool = False) -> LiveGameState:
        """Read-only probe of Riot's Live Client Data API (127.0.0.1:2999) with Champ Select carryover."""
        was_in_game = self.current_live_game.in_game
        live = await self.live_game.fetch_live_game(
            hint_mode=self.last_locked_mode or self.current_draft.game_mode,
            hint_queue_id=self.last_locked_queue_id or self.current_draft.queue_id,
            hint_queue_name=self.last_locked_queue_name or str(getattr(self.current_draft, "queue_name", "") or ""),
        )
        if not live.in_game and self.current_draft.gameflow_phase in {"InProgress", "Reconnect"} and self.last_locked_champion:
            info = self.ddragon.get_by_name(self.last_locked_champion)
            is_mayhem = self.last_locked_mode == "aram_mayhem"
            live = LiveGameState(
                in_game=True,
                source="champ_select_carryover",
                game_mode="KIWI" if is_mayhem else ("ARAM" if self.last_locked_mode == "aram" else ""),
                normalized_mode=self.last_locked_mode or "aram_mayhem",
                is_mayhem=is_mayhem,
                champion_name=info.name if info else self.last_locked_champion,
                champion_key=info.key if info else "",
                champion_id=info.champion_id if info else 0,
                icon_url=info.icon_url if info else "",
                level=3 if is_mayhem else 1,
                unlocked_augment_slots=1 if is_mayhem else 0,
                current_augment_milestone=3 if is_mayhem else 0,
                next_augment_level=7 if is_mayhem else 3,
                can_select_augment_now=is_mayhem,
            )

        self.current_live_game = live
        if live.in_game and live.champion_name and (live.is_mayhem or live.normalized_mode == "aram"):
            self._schedule_mayhem_prewarm(live.champion_name)
            async with self._overlay_lock:
                if live.champion_name.lower() != self.overlay_state.champion_name.lower():
                    if self.overlay_state.champion_name:
                        self._ocr_candidate_slots = None
                        self._ocr_candidate_streak = 0
                        self._ocr_miss_streak = 0
                        self._overlay_dismissed_signature = None
                        self.overlay_state.visible = False
                        self.overlay_state.source = "idle"
                        self.overlay_state.offered = ["", "", ""]
                        self.overlay_state.rarity = "auto"
                        self.overlay_state.refreshes_available = [True, True, True]
                        self.overlay_state.picked_augments = []
                        self.overlay_state.already_seen = []
                        self.overlay_state.command_line_headliner = False
                        self.overlay_state.detection_confidence = 0.0
                        self.overlay_state.evaluation = None
                        self._sync_overlay_window()
                    self.overlay_state.champion_name = live.champion_name
                    self.overlay_state.champion_icon_url = live.icon_url
                    await self._broadcast_overlay_state()
            if (live.is_mayhem or live.normalized_mode == "aram_mayhem") and self.config.overlay.enabled and self.config.overlay.auto_scan_ocr:
                self._start_mayhem_ocr_loop()
            elif not (live.is_mayhem or live.normalized_mode == "aram_mayhem"):
                self._stop_mayhem_ocr_loop()
        elif was_in_game and not live.in_game:
            self._stop_mayhem_ocr_loop()
            await self.reset_overlay_for_new_match()

        if broadcast:
            await self.ws_manager.broadcast_model("live_game_state", live)
        return live

    def attach_overlay_controller(self, controller: Any) -> None:
        self.overlay_controller = controller
        self.overlay_state.native_overlay_supported = bool(
            getattr(controller, "is_native_supported", False)
        )
        if controller is not None and hasattr(controller, "configure"):
            controller.configure(
                position=self.config.overlay.position,
                compact=self.config.overlay.compact_mode,
            )

    def notify_overlay_user_hidden(self) -> None:
        def _apply() -> None:
            self.overlay_state.visible = False
            sig = tuple(s.strip().lower() for s in self.overlay_state.offered if s.strip())
            if sig:
                self._overlay_dismissed_signature = sig
            asyncio.create_task(self._broadcast_overlay_state())

        loop = getattr(self, "_main_loop", None)
        if loop is not None and not loop.is_closed():
            loop.call_soon_threadsafe(_apply)
        else:
            self.overlay_state.visible = False
            sig = tuple(s.strip().lower() for s in self.overlay_state.offered if s.strip())
            if sig:
                self._overlay_dismissed_signature = sig

    def _sync_overlay_window(self) -> None:
        self.overlay_state.auto_show_on_augment = self.config.overlay.auto_show_on_augment
        self.overlay_state.auto_hide_after_pick = self.config.overlay.auto_hide_after_pick
        self.overlay_state.auto_scan_ocr = self.config.overlay.auto_scan_ocr
        self.overlay_state.position = self.config.overlay.position
        self.overlay_state.opacity = self.config.overlay.opacity
        self.overlay_state.compact_mode = self.config.overlay.compact_mode
        ctrl = self.overlay_controller
        if ctrl is None:
            return
        try:
            ctrl.configure(
                position=self.config.overlay.position,
                compact=self.config.overlay.compact_mode,
            )
            if self.overlay_state.visible and self.config.overlay.enabled:
                ctrl.show()
            else:
                ctrl.hide()
        except Exception:
            pass

    async def _broadcast_overlay_state(self) -> None:
        await self.ws_manager.broadcast_model("mayhem_overlay_state", self.overlay_state)

    def _resolve_overlay_champion(self, explicit_champion: str = "") -> str:
        if explicit_champion.strip():
            return explicit_champion.strip()
        if self.current_live_game.in_game and self.current_live_game.champion_name:
            return self.current_live_game.champion_name
        if self.overlay_state.champion_name:
            return self.overlay_state.champion_name
        return self.suggested_mayhem_champion()

    async def _recompute_overlay_evaluation(self, force_refresh: bool = False) -> None:
        champ_name = self._resolve_overlay_champion()
        info = self.ddragon.get_by_name(champ_name) if champ_name else None
        if not info:
            self.overlay_state.evaluation = None
            return
        self.overlay_state.champion_name = info.name
        self.overlay_state.champion_icon_url = info.icon_url

        has_offered = any(s.strip() for s in self.overlay_state.offered)
        if not has_offered:
            self.overlay_state.evaluation = None
            return

        catalog, data_source = await self.opgg.get_champion_mayhem_augments(
            champion_name=info.name,
            champion_key=info.key,
            champion_id=info.champion_id,
            traits=list(info.traits),
            damage_type=info.damage_type,
            force_refresh=force_refresh,
        )
        live = self.current_live_game
        same_live_champ = bool(
            live.in_game and live.champion_name and live.champion_name.lower() == info.name.lower()
        )
        evaluation = evaluate_augment_offer(
            champion_name=info.name,
            catalog=catalog,
            offered=self.overlay_state.offered,
            data_source=data_source,
            rarity=self.overlay_state.rarity,
            refreshes_available=self.overlay_state.refreshes_available,
            already_seen=self.overlay_state.already_seen,
            command_line_headliner=self.overlay_state.command_line_headliner,
            picked_augments=self.overlay_state.picked_augments,
            player_level=live.level if same_live_champ else None,
            game_time_seconds=live.game_time_seconds if same_live_champ else None,
            items=list(live.items) if same_live_champ else None,
            build_archetype=live.build_archetype if same_live_champ else "",
            enemy_champions=list(live.enemy_champions) if same_live_champ else None,
            enemy_tank_count=live.enemy_tank_count if same_live_champ else 0,
            enemy_ranged_count=live.enemy_ranged_count if same_live_champ else 0,
            enemy_assassin_dive_count=live.enemy_assassin_dive_count if same_live_champ else 0,
            enemy_healer_count=live.enemy_healer_count if same_live_champ else 0,
            champion_traits=list(info.traits),
        )
        self.overlay_state.evaluation = evaluation

    async def reset_overlay_for_new_match(self) -> None:
        self._ocr_candidate_slots = None
        self._ocr_candidate_streak = 0
        self._ocr_miss_streak = 0
        self._overlay_dismissed_signature = None
        self.overlay_state.visible = False
        self.overlay_state.source = "idle"
        self.overlay_state.offered = ["", "", ""]
        self.overlay_state.rarity = "auto"
        self.overlay_state.refreshes_available = [True, True, True]
        self.overlay_state.picked_augments = []
        self.overlay_state.already_seen = []
        self.overlay_state.command_line_headliner = False
        self.overlay_state.detection_confidence = 0.0
        self.overlay_state.evaluation = None
        self._sync_overlay_window()
        if self.overlay_controller is not None:
            rel_fn = getattr(self.overlay_controller, "release_idle", None)
            if callable(rel_fn):
                try:
                    rel_fn()
                except Exception:
                    pass
        await self._broadcast_overlay_state()

    async def _process_ocr_scan_result(
        self,
        scan: ScreenScanResult,
        *,
        manual_trigger: bool = False,
    ) -> MayhemOverlayState:
        self.overlay_state.ocr_backend = scan.backend
        self.overlay_state.last_ocr_scan_at = time.time()
        self.overlay_state.last_scan_latency_ms = scan.latency_ms
        self.overlay_state.last_scan_error = scan.error

        if scan.screen_detected and any(s.strip() for s in scan.slots):
            new_slots = [s.strip() for s in (scan.slots + ["", "", ""])[:3]]
            new_sig = tuple(s.lower() for s in new_slots if s)
            prev_slots = [s.strip() for s in (self.overlay_state.offered + ["", "", ""])[:3]]
            prev_sig = tuple(s.lower() for s in prev_slots if s)
            self._ocr_miss_streak = 0

            if not manual_trigger:
                cand_sig = tuple(s.lower() for s in (self._ocr_candidate_slots or []) if s)
                if cand_sig == new_sig:
                    self._ocr_candidate_streak += 1
                else:
                    self._ocr_candidate_slots = new_slots
                    self._ocr_candidate_streak = 1
                if self._ocr_candidate_streak < 2:
                    return self.overlay_state
            else:
                self._ocr_candidate_slots = new_slots
                self._ocr_candidate_streak = 2

            if (
                not manual_trigger
                and new_sig == self._overlay_dismissed_signature
                and self.overlay_state.source == "picked"
            ):
                return self.overlay_state

            if (
                not manual_trigger
                and new_sig == prev_sig
                and self.overlay_state.evaluation is not None
            ):
                would_show = bool(
                    self.config.overlay.enabled
                    and self.config.overlay.auto_show_on_augment
                    and new_sig != self._overlay_dismissed_signature
                )
                if self.overlay_state.visible or not would_show:
                    if scan.confidence > self.overlay_state.detection_confidence:
                        self.overlay_state.detection_confidence = scan.confidence
                    return self.overlay_state

            # Distinguish a single/double-slot reroll from a brand-new augment round
            same_indices = [
                i for i in range(3)
                if prev_slots[i] and new_slots[i] and prev_slots[i].lower() == new_slots[i].lower()
            ]
            changed_indices = [
                i for i in range(3)
                if prev_slots[i] and new_slots[i] and prev_slots[i].lower() != new_slots[i].lower()
            ]
            if new_sig != prev_sig:
                if same_indices and changed_indices and self.overlay_state.source in {"auto_ocr", "manual"}:
                    seen_lower = {x.lower() for x in self.overlay_state.already_seen}
                    for i in changed_indices:
                        old_name = prev_slots[i]
                        if old_name and old_name.lower() not in seen_lower:
                            self.overlay_state.already_seen.append(old_name)
                            seen_lower.add(old_name.lower())
                        self.overlay_state.refreshes_available[i] = False
                elif not same_indices:
                    self.overlay_state.refreshes_available = [True, True, True]
                    self.overlay_state.rarity = scan.detected_rarity or "auto"
                    self._overlay_dismissed_signature = None

            self.overlay_state.offered = new_slots
            if scan.detected_rarity in {"silver", "gold", "prismatic"}:
                self.overlay_state.rarity = scan.detected_rarity
            self.overlay_state.detection_confidence = scan.confidence
            self.overlay_state.source = "auto_ocr"

            if self.config.overlay.enabled:
                if manual_trigger or (
                    self.config.overlay.auto_show_on_augment
                    and new_sig != self._overlay_dismissed_signature
                ):
                    self.overlay_state.visible = True

            await self._recompute_overlay_evaluation()
            self._sync_overlay_window()
            await self._broadcast_overlay_state()
            return self.overlay_state

        self._ocr_candidate_slots = None
        self._ocr_candidate_streak = 0
        self._ocr_miss_streak += 1
        if (
            not manual_trigger
            and self.overlay_state.visible
            and self.overlay_state.source == "auto_ocr"
            and self.config.overlay.auto_hide_after_pick
            and self._ocr_miss_streak >= 2
        ):
            self.overlay_state.visible = False
            self.overlay_state.source = "idle"
            self._sync_overlay_window()
            await self._broadcast_overlay_state()
        return self.overlay_state

    async def scan_mayhem_screen_once(self, *, manual_trigger: bool = True) -> MayhemOverlayState:
        async with self._overlay_lock:
            self.overlay_state.ocr_scanning = True
            try:
                champ_name = self._resolve_overlay_champion() or "Ahri"
                info = self.ddragon.get_by_name(champ_name)
                if info:
                    catalog, _ = await self.opgg.get_champion_mayhem_augments(
                        champion_name=info.name,
                        champion_key=info.key,
                        champion_id=info.champion_id,
                        traits=list(info.traits),
                        damage_type=info.damage_type,
                    )
                else:
                    catalog, _ = await self.opgg.get_champion_mayhem_augments(
                        champion_name="Ahri",
                        champion_key="Ahri",
                        champion_id=103,
                        traits=["burst", "mage"],
                        damage_type="AP",
                    )
                if manual_trigger and hasattr(self.augment_scanner, "reset_frame_cache"):
                    self.augment_scanner.reset_frame_cache()
                scan = await self.augment_scanner.scan_once(catalog)
                return await self._process_ocr_scan_result(scan, manual_trigger=manual_trigger)
            finally:
                self.overlay_state.ocr_scanning = False

    def _start_mayhem_ocr_loop(self) -> None:
        if not self.augment_scanner.is_available:
            return
        if not (self.config.overlay.enabled and self.config.overlay.auto_scan_ocr):
            return
        if self._mayhem_ocr_task and not self._mayhem_ocr_task.done():
            return

        async def _ocr_loop() -> None:
            try:
                while (
                    self.config.overlay.enabled
                    and self.config.overlay.auto_scan_ocr
                    and (
                        self.current_live_game.in_game
                        or self.current_draft.gameflow_phase in {"InProgress", "Reconnect"}
                    )
                ):
                    if self.current_live_game.is_mayhem or self.current_live_game.normalized_mode == "aram_mayhem" or self.current_draft.game_mode == "aram_mayhem":
                        if (
                            len(self.overlay_state.picked_augments) >= 4
                            and not self.overlay_state.visible
                        ):
                            delay = 15.0
                        else:
                            await self.scan_mayhem_screen_once(manual_trigger=False)
                            if (
                                self.current_live_game.can_select_augment_now
                                or self.overlay_state.visible
                                or self._ocr_candidate_streak > 0
                            ):
                                delay = 1.1
                            elif self.current_live_game.in_game:
                                delay = 6.0
                            else:
                                delay = 3.5
                    else:
                        delay = 6.0
                    await asyncio.sleep(delay)
            except asyncio.CancelledError:
                return
            except Exception as exc:
                logger.debug("Mayhem OCR background loop stopped: %s", exc)

        self._mayhem_ocr_task = asyncio.create_task(_ocr_loop(), name="draftsage-mayhem-ocr")

    def _stop_mayhem_ocr_loop(self) -> None:
        if self._mayhem_ocr_task and not self._mayhem_ocr_task.done():
            self._mayhem_ocr_task.cancel()
        self._mayhem_ocr_task = None
        self._schedule_scanner_close()

    async def apply_overlay_action(self, req: MayhemOverlayActionRequest) -> MayhemOverlayState:
        async with self._overlay_lock:
            action = req.action
            if req.champion_name is not None:
                info = self.ddragon.get_by_name(req.champion_name)
                if info:
                    self.overlay_state.champion_name = info.name
                    self.overlay_state.champion_icon_url = info.icon_url

            if req.command_line_headliner is not None:
                self.overlay_state.command_line_headliner = req.command_line_headliner

            if action == "pick_slot":
                idx = req.slot_index if req.slot_index is not None else -1
                old_sig = tuple(s.strip().lower() for s in self.overlay_state.offered if s.strip())
                picked_name = req.augment_name.strip()
                if not picked_name and 0 <= idx < len(self.overlay_state.offered):
                    picked_name = self.overlay_state.offered[idx].strip()
                if picked_name:
                    picked_lower = {x.lower() for x in self.overlay_state.picked_augments}
                    if picked_name.lower() not in picked_lower:
                        self.overlay_state.picked_augments = [
                            *self.overlay_state.picked_augments,
                            picked_name,
                        ][:4]
                seen_lower = {x.lower() for x in self.overlay_state.already_seen}
                for s in self.overlay_state.offered:
                    if s.strip() and s.strip().lower() != picked_name.lower() and s.strip().lower() not in seen_lower:
                        self.overlay_state.already_seen.append(s.strip())
                        seen_lower.add(s.strip().lower())
                self.overlay_state.offered = ["", "", ""]
                self.overlay_state.rarity = "auto"
                self.overlay_state.refreshes_available = [True, True, True]
                self.overlay_state.evaluation = None
                self.overlay_state.source = "picked"
                self._overlay_dismissed_signature = old_sig if old_sig else None
                if self.config.overlay.auto_hide_after_pick:
                    self.overlay_state.visible = False
            elif action == "refresh_slot":
                idx = req.slot_index if req.slot_index is not None else -1
                if 0 <= idx <= 2:
                    old_name = self.overlay_state.offered[idx].strip()
                    if old_name and old_name.lower() not in {x.lower() for x in self.overlay_state.already_seen}:
                        self.overlay_state.already_seen.append(old_name)
                    if req.augment_name.strip():
                        self.overlay_state.offered[idx] = req.augment_name.strip()
                    else:
                        self.overlay_state.offered[idx] = ""
                    if req.refreshes_available is not None and len(req.refreshes_available) == 3:
                        self.overlay_state.refreshes_available = list(req.refreshes_available)
                    else:
                        self.overlay_state.refreshes_available[idx] = False
                    self.overlay_state.source = "manual"
                    await self._recompute_overlay_evaluation()
            elif action == "set_slots":
                if req.offered is not None:
                    self.overlay_state.offered = [s.strip() for s in (list(req.offered) + ["", "", ""])[:3]]
                    self._overlay_dismissed_signature = None
                if req.rarity is not None:
                    self.overlay_state.rarity = req.rarity
                if req.refreshes_available is not None and len(req.refreshes_available) == 3:
                    self.overlay_state.refreshes_available = list(req.refreshes_available)
                if req.picked_augments is not None:
                    self.overlay_state.picked_augments = [x.strip() for x in req.picked_augments if x.strip()][:4]
                self.overlay_state.source = "manual"
                await self._recompute_overlay_evaluation()
            elif action == "set_picked":
                if req.picked_augments is not None:
                    self.overlay_state.picked_augments = [x.strip() for x in req.picked_augments if x.strip()][:4]
                self.overlay_state.source = "manual"
                await self._recompute_overlay_evaluation()
            elif action == "clear_offer":
                self.overlay_state.offered = ["", "", ""]
                self.overlay_state.rarity = "auto"
                self.overlay_state.refreshes_available = [True, True, True]
                self.overlay_state.evaluation = None
                self.overlay_state.source = "manual"
            elif action == "reset_match":
                await self.reset_overlay_for_new_match()
                return self.overlay_state
            elif action == "toggle_compact":
                self.config.overlay.compact_mode = not self.config.overlay.compact_mode
                self.overlay_state.compact_mode = self.config.overlay.compact_mode
                try:
                    save_config(self.config)
                except OSError:
                    pass

            self._sync_overlay_window()
            await self._broadcast_overlay_state()
            return self.overlay_state

    async def shutdown(self) -> None:
        self._shutting_down = True
        bg_tasks_to_await: list[asyncio.Task[Any]] = []
        if self._bg_llm_task and not self._bg_llm_task.done():
            bg_tasks_to_await.append(self._bg_llm_task)
        self._cancel_background_llm()
        if self._ban_prefetch_task and not self._ban_prefetch_task.done():
            bg_tasks_to_await.append(self._ban_prefetch_task)
        self._cancel_ban_prefetch()
        if self._live_sync_task and not self._live_sync_task.done():
            bg_tasks_to_await.append(self._live_sync_task)
        self._stop_live_game_monitor()
        if self._mayhem_ocr_task and not self._mayhem_ocr_task.done():
            bg_tasks_to_await.append(self._mayhem_ocr_task)
        self._stop_mayhem_ocr_loop()
        if self.overlay_controller is not None:
            try:
                self.overlay_controller.destroy()
            except Exception:
                pass
        for task in (
            getattr(self, "_prewarm_task", None),
            getattr(self, "_mayhem_prewarm_task", None),
            getattr(self, "_matchup_prewarm_task", None),
            getattr(self, "_ban_prefetch_task", None),
            getattr(self, "_llm_prewarm_task", None),
            getattr(self, "_llm_stop_task", None),
            getattr(self, "_scanner_close_task", None),
            getattr(self, "_reclaim_task", None),
            getattr(self, "_mayhem_ocr_task", None),
            getattr(self, "_post_game_sync_task", None),
            getattr(self, "_auto_profile_sync_task", None),
            getattr(self, "_ai_playstyle_task", None),
            getattr(self, "_profile_rec_refresh_task", None),
            *list(getattr(self.agent, "_bg_warm_tasks", ())),
        ):
            if task is not None and not task.done():
                task.cancel()
                if task not in bg_tasks_to_await:
                    bg_tasks_to_await.append(task)
        if bg_tasks_to_await:
            try:
                await asyncio.wait_for(
                    asyncio.gather(*bg_tasks_to_await, return_exceptions=True),
                    timeout=2.0,
                )
            except asyncio.TimeoutError:
                pass
        try:
            await self.ws_manager.close_all()
        except Exception:
            pass
        try:
            await self.router.stop_warm_workers()
        except Exception:
            pass
        await self.augment_scanner.aclose()
        await self.lcu_watcher.stop()
        await self.updater.aclose()
        await self.live_game.aclose()
        await self.opgg.aclose()
        await self.riot.aclose()
        await self.router.aclose()
        self.cache.close()

    def _cancel_background_llm(self) -> None:
        self._rec_generation += 1
        if self._bg_llm_task and not self._bg_llm_task.done():
            self._bg_llm_task.cancel()
        self._bg_llm_task = None

    def _cancel_ban_prefetch(self) -> None:
        task = getattr(self, "_ban_prefetch_task", None)
        if task and not task.done():
            task.cancel()
        self._ban_prefetch_task = None
        self._ban_prefetch_session_key = ""

    def _schedule_ban_prefetch(self, draft: DraftState) -> None:
        """Silently prefetch Ban LLM recommendation late in PLANNING without touching UI state."""
        if (
            draft.source != "lcu"
            or draft.gameflow_phase != "ChampSelect"
            or (draft.phase or "").upper() != "PLANNING"
            or draft.game_mode != "draft"
            or draft.time_left_ms <= 0
            or not self.config.notifications.auto_push_on_turn
            or not self.router.has_eligible_remote_provider()
        ):
            return
        session_key = f"{draft.local_cell_id}:{draft.local_role}:{draft.my_side}"
        if session_key == self._ban_prefetch_session_key:
            return
        existing = getattr(self, "_ban_prefetch_task", None)
        if existing and not existing.done():
            existing.cancel()
        self._ban_prefetch_session_key = session_key
        delay = max(0.0, (draft.time_left_ms - 7500) / 1000.0)

        async def _run() -> None:
            try:
                if delay > 0:
                    await asyncio.sleep(delay)
                live = self.current_draft
                if (
                    live.source != "lcu"
                    or live.gameflow_phase != "ChampSelect"
                    or (live.phase or "").upper() != "PLANNING"
                    or live.game_mode != "draft"
                ):
                    return
                snapshot = live.model_copy(deep=True)
                profile = await self._ensure_profile()
                await self.agent.prefetch_ban_llm(snapshot, profile)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.debug("Silent ban LLM prefetch skipped: %s", exc)

        self._ban_prefetch_task = asyncio.create_task(_run(), name="draftsage-ban-prefetch")

    async def _ensure_profile(self) -> PlayerProfile:
        if not self.current_profile:
            try:
                self.current_profile = await self.riot.get_player_profile(
                    game_name=self.config.riot.game_name,
                    tag_line=self.config.riot.tag_line,
                    platform=self.config.riot.platform,
                    preferred_role=self.current_draft.local_role or self.config.riot.preferred_role,
                )
            except Exception as exc:
                logger.warning("Profile lookup failed during recommendation (%s); using demo profile.", exc)
                from draftsage.services.riot_api import build_demo_player_profile

                self.current_profile = build_demo_player_profile(
                    ddragon=self.ddragon,
                    game_name=self.config.riot.game_name or "DraftTester",
                    tag_line=self.config.riot.tag_line or "NA1",
                    platform=self.config.riot.platform,
                    preferred_role=self.current_draft.local_role or self.config.riot.preferred_role,
                )
        return self.current_profile

    async def _run_background_llm(
        self,
        gen: int,
        draft: DraftState,
        profile: PlayerProfile,
        turn_override: str | None,
        auto_pushed: bool,
        precomputed_prep: dict[str, Any] | None = None,
        precomputed_scored: list[dict[str, Any]] | None = None,
    ) -> None:
        """Run the configured LLM completely decoupled in the background and push when ready."""
        finished_cleanly = False
        failed_handled = False
        try:
            fn = self.agent.recommend_with_llm
            if getattr(fn, "__func__", None) is DraftAdvisorAgent.recommend_with_llm:
                ai_rec = await fn(
                    draft=draft,
                    profile=profile,
                    turn_override=turn_override,
                    auto_pushed=auto_pushed,
                    precomputed_prep=precomputed_prep,
                    precomputed_scored=precomputed_scored,
                )
            else:
                ai_rec = await fn(
                    draft=draft,
                    profile=profile,
                    turn_override=turn_override,
                    auto_pushed=auto_pushed,
                )
            # Drop stale AI answers if a newer draft turn, swap, or manual Analyze superseded this run
            if gen != self._rec_generation:
                finished_cleanly = True
                return
            # Strict turn-only guard: never broadcast an auto-pushed AI answer after your turn has ended
            if auto_pushed and (
                (self.current_draft.source == "lcu" and self.current_draft.gameflow_phase != "ChampSelect")
                or not self.current_draft.is_my_turn
            ):
                if gen == self._rec_generation and self.latest_recommendation is not None:
                    self.latest_recommendation.is_preliminary = False
                finished_cleanly = True
                return
            # Re-sanitize against any simultaneous teammate bans/picks that landed while LLM was running
            ai_rec = await self.agent.sanitize_live_unavailable(
                ai_rec, self.current_draft, profile
            )
            if gen != self._rec_generation:
                finished_cleanly = True
                return
            self.latest_recommendation = ai_rec
            finished_cleanly = True
            await self.ws_manager.broadcast_model("recommendation_pushed", ai_rec)
            statuses = await self.router.get_provider_statuses()
            await self.ws_manager.broadcast(
                "provider_status", [s.model_dump(mode="json") for s in statuses]
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            failed_handled = True
            logger.warning("Background LLM refinement failed (%s); keeping instant non-LLM recommendation.", exc)
            if gen == self._rec_generation:
                if self.latest_recommendation is not None:
                    self.latest_recommendation.is_preliminary = False
                await self.ws_manager.broadcast("ai_refinement_stopped", {"reason": str(exc)})
                try:
                    statuses = await self.router.get_provider_statuses()
                    await self.ws_manager.broadcast(
                        "provider_status", [s.model_dump(mode="json") for s in statuses]
                    )
                except Exception:
                    pass
        finally:
            if (
                not finished_cleanly
                and not failed_handled
                and not self._shutting_down
                and gen == self._rec_generation
            ):
                if self.latest_recommendation is not None:
                    self.latest_recommendation.is_preliminary = False
                try:
                    await asyncio.shield(
                        self.ws_manager.broadcast("ai_refinement_stopped", {"reason": "cancelled"})
                    )
                except Exception:
                    pass

    async def push_instant_then_background_llm(
        self,
        turn_override: str | None = None,
        auto_pushed: bool = False,
        run_llm: bool = True,
    ) -> DraftRecommendationResponse:
        """Immediately push a full-data non-LLM recommendation (<50ms), then let the LLM run
        in the background and push its AI answer as soon as it finishes.
        """
        async with self._recommend_lock:
            self._cancel_background_llm()
            gen = self._rec_generation
            draft = self.current_draft.model_copy(deep=True)
            profile = await self._ensure_profile()
            will_run_llm = bool(run_llm and self.router.has_eligible_remote_provider())

            instant_rec, precomputed_prep, precomputed_scored = await self.agent.recommend_non_llm_with_prep(
                draft=draft,
                profile=profile,
                turn_override=turn_override,
                auto_pushed=auto_pushed,
                refining_with_ai=will_run_llm,
            )
            # Guard in case another update preempted us during an OP.GG fetch
            if gen != self._rec_generation:
                return instant_rec

            self.latest_recommendation = instant_rec
            await self.ws_manager.broadcast_model("recommendation_pushed", instant_rec)

            if will_run_llm and gen == self._rec_generation:
                self._bg_llm_task = asyncio.create_task(
                    self._run_background_llm(
                        gen=gen,
                        draft=draft,
                        profile=profile,
                        turn_override=turn_override,
                        auto_pushed=auto_pushed,
                        precomputed_prep=precomputed_prep,
                        precomputed_scored=precomputed_scored,
                    ),
                    name=f"draftsage-bg-llm-{gen}",
                )

            return instant_rec

    async def _handle_failover(self, event: FailoverEvent) -> None:
        await self.ws_manager.broadcast_model("provider_failover", event)

    async def _attach_comp_scorecard(
        self,
        draft: DraftState,
        fetch_live_matchups: bool = True,
    ) -> None:
        """Compute and cache post-ban/pick team comp scorecard when ready."""
        if not should_score_comp(draft):
            draft.comp_scorecard = None
            return
        profile = self.current_profile
        key = (
            f"{draft.draft_fingerprint}|"
            f"{profile.riot_id if profile else ''}|"
            f"{profile.data_source if profile else ''}|"
            f"{profile.synced_at if profile else 0.0}|"
            f"{self.opgg.tier}"
        )
        cached = self._comp_score_cache
        if cached is not None and cached[0] == key:
            draft.comp_scorecard = cached[1]
            return
        try:
            scorecard = await score_team_comps(
                draft,
                self.ddragon,
                self.opgg,
                profile=profile,
                fetch_live_matchups=fetch_live_matchups,
            )
            self._comp_score_cache = (key, scorecard)
            draft.comp_scorecard = scorecard
        except Exception as exc:
            logger.debug("Comp scorecard calculation skipped: %s", exc)
            draft.comp_scorecard = None

    async def _handle_lcu_update(self, draft: DraftState, auto_push: bool) -> None:
        """Handle live updates from the League Client watcher without ever blocking future polls."""
        ls = getattr(self.lcu_watcher, "local_summoner", None)
        if ls and getattr(ls, "game_name", "") and getattr(ls, "tag_line", ""):
            ls_plat = (getattr(ls, "platform", "") or self.config.riot.platform).lower()
            ls_key = f"{ls_plat}:{ls.game_name.lower()}#{ls.tag_line.lower()}"
            if ls_key != self._last_lcu_summoner_key:
                if (
                    not self.config.riot.game_name
                    or (self.current_profile is not None and getattr(self.current_profile, "auto_detected", False))
                ):
                    self._schedule_auto_profile_sync(ls)
                else:
                    self._last_lcu_summoner_key = ls_key

        entering_champ_select = draft.gameflow_phase == "ChampSelect"
        # Respect manual Simulator practice mode unless a real live Champ Select just started
        if self.current_draft.source == "simulator" and not entering_champ_select:
            return

        if draft.gameflow_phase in {"InProgress", "Reconnect"}:
            self._was_in_active_game = True
        elif self._was_in_active_game and draft.gameflow_phase in {
            "WaitingForStats",
            "PreEndOfGame",
            "EndOfGame",
            "Lobby",
            "None",
        }:
            self._was_in_active_game = False
            self._schedule_post_game_sync()

        # Pre-warm OP.GG cache and primary LLM as soon as Matchmaking, ReadyCheck, or ChampSelect begins
        if draft.gameflow_phase in {"Matchmaking", "ReadyCheck", "ChampSelect"}:
            prewarm = getattr(self, "_prewarm_task", None)
            if not prewarm or prewarm.done():
                self._prewarm_task = asyncio.create_task(self._prewarm_opgg(), name="draftsage-opgg-prewarm")
            self._schedule_llm_prewarm()

        # Clear stale recommendations when exiting Champ Select (e.g., dodge -> Lobby or start -> InProgress)
        if not entering_champ_select and self.latest_recommendation is not None:
            self._cancel_background_llm()
            self.latest_recommendation = None
            await self.ws_manager.broadcast("recommendation_cleared", {"reason": draft.gameflow_phase})
        elif entering_champ_select and self.current_draft.source == "simulator":
            self._cancel_background_llm()
            self.latest_recommendation = None
            await self.ws_manager.broadcast("recommendation_cleared", {"reason": "LiveChampSelect"})

        if entering_champ_select:
            await self._attach_comp_scorecard(draft)
        else:
            draft.comp_scorecard = None
        self.current_draft = draft
        if entering_champ_select:
            self._record_champ_select_context(draft)
        await self.ws_manager.broadcast_model("draft_state", draft)

        if draft.gameflow_phase in {"InProgress", "Reconnect"}:
            self._start_live_game_monitor()
            in_mayhem_match = bool(
                draft.game_mode == "aram_mayhem" or self.last_locked_mode == "aram_mayhem"
            )
            if in_mayhem_match and self.config.overlay.enabled and self.config.overlay.auto_scan_ocr:
                self._start_mayhem_ocr_loop()
            elif not in_mayhem_match:
                self._schedule_idle_reclaim(
                    release_overlay=True,
                    close_scanner=True,
                    close_live_http=False,
                )
        else:
            self._stop_live_game_monitor()
            self._stop_mayhem_ocr_loop()
            if draft.gameflow_phase not in {"ChampSelect", "GameStart"}:
                self._clear_last_locked_context()
            if self.current_live_game.in_game:
                self.current_live_game = LiveGameState()
                await self.ws_manager.broadcast_model("live_game_state", self.current_live_game)
            if self.overlay_state.visible or self.overlay_state.picked_augments or any(self.overlay_state.offered):
                await self.reset_overlay_for_new_match()

        if not entering_champ_select:
            self._cancel_ban_prefetch()
            self._last_matchup_prewarm_key = ""
            self._pending_matchup_prewarm_draft = None
            if draft.gameflow_phase not in {"Matchmaking", "ReadyCheck", "ChampSelect"}:
                if draft.gameflow_phase in {"InProgress", "Reconnect"}:
                    in_mayhem_now = bool(
                        draft.game_mode == "aram_mayhem" or self.last_locked_mode == "aram_mayhem"
                    )
                    self._schedule_idle_reclaim(
                        release_overlay=not in_mayhem_now,
                        close_scanner=not in_mayhem_now,
                        close_live_http=False,
                    )
                else:
                    self._schedule_idle_reclaim(
                        release_overlay=True,
                        close_scanner=True,
                        close_live_http=True,
                    )
            if not self.is_match_busy():
                await self.updater.on_match_idle()
            return

        # Silently pre-warm OP.GG matchups/synergies for revealed picks & bans (0 recommendations pushed, 0 LLM tokens)
        self._schedule_matchup_prewarm(draft)
        self._schedule_ban_prefetch(draft)

        if (
            auto_push
            and draft.is_my_turn
            and draft.turn_action_type in {"ban", "pick"}
            and self.config.notifications.auto_push_on_turn
        ):
            # Active Ban/Pick turn (or pick-order swap into turn): push instant non-LLM now, run LLM in background!
            await self.push_instant_then_background_llm(auto_pushed=True, run_llm=True)
        elif draft.game_mode == "draft" and draft.is_my_turn and self.latest_recommendation is not None:
            # Simultaneous Ban or Double-Pick guard: if a teammate just banned/picked/hovered a champion shown
            # in our active recommendation card, swap it out in <5ms WITHOUT canceling any in-flight LLM!
            live_unavail = {
                b.champion_name.lower()
                for b in (*draft.my_bans, *draft.their_bans)
                if b.champion_name
            } | {
                s.champion_name.lower()
                for s in (*draft.my_team, *draft.their_team)
                if s.champion_name and not (s.is_self and not s.locked_in)
            }
            if self.latest_recommendation.turn_type == "ban":
                live_unavail |= {
                    s.intent_champion_name.lower()
                    for s in draft.my_team
                    if s.intent_champion_name
                }
            elif self.latest_recommendation.turn_type == "pick":
                self_slot_live = next((s for s in draft.my_team if s.is_self), None)
                self_intent_low = (
                    (self_slot_live.intent_champion_name if self_slot_live and not self_slot_live.locked_in else "") or ""
                ).lower()
                live_unavail |= {
                    s.intent_champion_name.lower()
                    for s in draft.my_team
                    if not s.is_self
                    and not s.champion_name
                    and s.intent_champion_name
                    and s.intent_champion_name.lower() != self_intent_low
                }
            if live_unavail and any(
                r.champion_name.lower() in live_unavail
                for r in self.latest_recommendation.recommendations
            ):
                profile = await self._ensure_profile()
                sanitized = await self.agent.sanitize_live_unavailable(
                    self.latest_recommendation, draft, profile
                )
                if sanitized is not self.latest_recommendation:
                    self.latest_recommendation = sanitized
                    await self.ws_manager.broadcast_model("recommendation_pushed", sanitized)
        elif not draft.is_my_turn:
            # Strictly only give recommendations when it is actually the user's turn to Ban or Pick
            self._cancel_background_llm()
            if self.latest_recommendation is not None:
                self.latest_recommendation = None
                await self.ws_manager.broadcast(
                    "recommendation_cleared",
                    {"reason": draft.phase or "waiting_for_turn"},
                )

    async def _handle_draft_update(
        self,
        draft: DraftState,
        auto_push: bool,
    ) -> None:
        had_bg = bool(self._bg_llm_task and not self._bg_llm_task.done())
        self._cancel_background_llm()
        await self._attach_comp_scorecard(draft)
        self.current_draft = draft
        if draft.game_mode == "aram_mayhem":
            self._record_champ_select_context(draft)
        await self.ws_manager.broadcast_model("draft_state", draft)

        if auto_push and draft.is_my_turn and self.config.notifications.auto_push_on_turn:
            try:
                # Always push instant non-LLM recommendation first (<30ms), then run LLM in background!
                await self.push_instant_then_background_llm(
                    auto_pushed=True,
                    run_llm=True,
                )
            except Exception as exc:
                logger.exception("Auto-pushed recommendation failed: %s", exc)
        elif not draft.is_my_turn and self.latest_recommendation is not None:
            self.latest_recommendation = None
            await self.ws_manager.broadcast("recommendation_cleared", {"reason": "waiting_for_turn"})
        elif had_bg:
            await self.ws_manager.broadcast("ai_refinement_stopped", {"reason": "superseded"})

    async def trigger_recommendation(
        self,
        turn_override: str | None = None,
        auto_pushed: bool = False,
    ) -> DraftRecommendationResponse:
        async with self._recommend_lock:
            profile = await self._ensure_profile()

            await self.ws_manager.broadcast(
                "recommendation_loading",
                {
                    "turn_type": turn_override or self.current_draft.turn_action_type or "pick",
                    "role": self.current_draft.local_role,
                    "auto_pushed": auto_pushed,
                },
            )

            async def _push_preliminary(prelim: DraftRecommendationResponse) -> None:
                self.latest_recommendation = prelim
                await self.ws_manager.broadcast_model("recommendation_pushed", prelim)

            try:
                rec = await self.agent.recommend(
                    draft=self.current_draft,
                    profile=profile,
                    turn_override=turn_override,
                    auto_pushed=auto_pushed,
                    on_preliminary=_push_preliminary,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                await self.ws_manager.broadcast("recommendation_error", {"detail": str(exc)})
                raise

            self.latest_recommendation = rec
            await self.ws_manager.broadcast_model("recommendation_pushed", rec)
            statuses = await self.router.get_provider_statuses()
            await self.ws_manager.broadcast(
                "provider_status", [s.model_dump(mode="json") for s in statuses]
            )
            return rec


# --- Request Models ---


class ConfigUpdateRequest(BaseModel):
    riot: dict[str, Any] | None = None
    opgg: dict[str, Any] | None = None
    lcu: dict[str, Any] | None = None
    llm: dict[str, Any] | None = None
    notifications: dict[str, Any] | None = None
    updates: dict[str, Any] | None = None
    overlay: dict[str, Any] | None = None
    secrets: dict[str, str] | None = None
    clear_secrets: list[str] | None = None
    persist: bool = True
    persist_secrets: bool = True


class UpdateCheckRequest(BaseModel):
    force: bool = True
    auto_download: bool = False


class RecommendRequest(BaseModel):
    turn_type: str | None = None


class SimulatorSelectRequest(BaseModel):
    scenario_id: str
    step_index: int = 0
    auto_recommend: bool = True


class SimulateExhaustionRequest(BaseModel):
    exhausted: bool


class RiotSyncRequest(BaseModel):
    game_name: str = ""
    tag_line: str = ""
    platform: str = "na1"
    preferred_role: str = "MIDDLE"
    force_refresh: bool = True
    persist: bool = False


class ProviderOrderRequest(BaseModel):
    provider_order: list[str] = Field(min_length=1)


class ProviderResetRequest(BaseModel):
    provider_id: str | None = None


class BoardSlotEditRequest(BaseModel):
    team: str = Field(pattern="^(my|their)$")
    cell_id: int
    champion_name: str = ""
    as_hover: bool = False
    auto_recommend: bool = True


class BoardBanEditRequest(BaseModel):
    team: str = Field(pattern="^(my|their)$")
    champion_name: str
    action: str = Field(default="add", pattern="^(add|remove)$")
    auto_recommend: bool = True


class BoardBenchEditRequest(BaseModel):
    champion_name: str
    action: str = Field(default="add", pattern="^(add|remove|swap_self)$")
    auto_recommend: bool = True


class RoleSwitchRequest(BaseModel):
    role: str
    auto_recommend: bool = True


class MayhemEvaluateRequest(BaseModel):
    champion_name: str
    offered: list[str] = Field(default_factory=list, max_length=3)
    rarity: str = Field(default="auto", pattern="^(auto|silver|gold|prismatic)$")
    refreshes_available: list[bool] | None = Field(default=None, min_length=3, max_length=3)
    already_seen: list[str] | None = None
    command_line_headliner: bool = False
    force_refresh: bool = False
    picked_augments: list[str] | None = None
    player_level: int | None = None
    game_time_seconds: float | None = None
    items: list[str] = Field(default_factory=list)
    build_archetype: str = ""
    enemy_champions: list[str] = Field(default_factory=list)
    enemy_tank_count: int | None = Field(default=None, ge=0, le=5)
    enemy_ranged_count: int | None = Field(default=None, ge=0, le=5)
    enemy_assassin_dive_count: int | None = Field(default=None, ge=0, le=5)
    enemy_healer_count: int | None = Field(default=None, ge=0, le=5)


def create_app(
    config: AppConfig | None = None,
    secrets: SecretStore | None = None,
    cache_path: Path | str | None = None,
    start_lcu: bool = True,
) -> FastAPI:
    state = AppStateContainer(
        config=config,
        secrets=secrets,
        cache_path=cache_path,
        start_lcu=start_lcu,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        def _invoke_desktop_shutdown() -> None:
            try:
                loop = asyncio.get_running_loop()
                loop.create_task(state.ws_manager.close_all())
            except RuntimeError:
                pass
            fn = getattr(_app.state, "request_shutdown", None)
            if callable(fn):
                try:
                    fn()
                except Exception as exc:
                    logger.warning("Desktop graceful shutdown callback failed: %s", exc)

        state.updater.set_shutdown_callback(_invoke_desktop_shutdown)
        await state.startup()
        try:
            yield
        finally:
            await state.shutdown()

    app = FastAPI(
        title=f"{APP_NAME} API",
        version=__version__,
        description="Riot-compliant AI League of Legends Draft Assistant",
        lifespan=lifespan,
    )

    app.add_middleware(StaticCacheHeaderMiddleware)
    app.add_middleware(GZipMiddleware, minimum_size=1024, compresslevel=4)
    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=r"^https?://(127\.0\.0\.1|localhost)(:\d+)?$",
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.state.container = state

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        return {
            "app": APP_NAME,
            "version": __version__,
            "status": "ok",
            "lcu_connected": state.lcu_watcher.connected,
            "gameflow_phase": state.lcu_watcher.gameflow_phase,
            "ddragon_patch": state.ddragon.patch,
            "legal_disclaimer": RIOT_LEGAL_DISCLAIMER,
        }

    @app.post("/api/desktop/focus")
    async def focus_desktop_window() -> dict[str, Any]:
        """Bring the native desktop window to front when a second launch detects DraftSage running."""
        fn = getattr(app.state, "focus_window", None)
        focused = False
        if callable(fn):
            try:
                focused = bool(fn())
            except Exception:
                focused = False
        return {"focused": focused}

    @app.get("/api/updates/status")
    async def get_update_status() -> dict[str, Any]:
        return state.updater.status.model_dump(mode="json")

    @app.post("/api/updates/check")
    async def check_for_updates(req: UpdateCheckRequest | None = None) -> dict[str, Any]:
        body = req or UpdateCheckRequest()
        status = await state.updater.check_for_updates(
            force=body.force,
            trigger_auto_download=body.auto_download,
        )
        return status.model_dump(mode="json")

    @app.post("/api/updates/install")
    async def install_update() -> dict[str, Any]:
        status = await state.updater.apply_update(wait_for_download=False)
        return status.model_dump(mode="json")

    @app.post("/api/updates/defer")
    async def defer_update() -> dict[str, Any]:
        status = await state.updater.defer_update()
        return status.model_dump(mode="json")

    @app.get("/api/bootstrap")
    async def bootstrap() -> dict[str, Any]:
        if should_score_comp(state.current_draft) and state.current_draft.comp_scorecard is None:
            await state._attach_comp_scorecard(state.current_draft)
        statuses = await state.router.get_provider_statuses()
        return {
            "app": APP_NAME,
            "version": __version__,
            "ddragon_patch": state.ddragon.patch,
            "config": state.config.model_dump(mode="json"),
            "secrets_status": state.secrets.status_summary(),
            "providers": [s.model_dump(mode="json") for s in statuses],
            "failover_history": [f.model_dump(mode="json") for f in state.router.recent_failovers],
            "player_profile": state.current_profile.model_dump(mode="json") if state.current_profile else None,
            "draft_state": state.current_draft.model_dump(mode="json"),
            "live_game": state.current_live_game.model_dump(mode="json"),
            "overlay_state": state.overlay_state.model_dump(mode="json"),
            "suggested_mayhem_champion": state.suggested_mayhem_champion(),
            "latest_recommendation": state.latest_recommendation.model_dump(mode="json")
            if state.latest_recommendation
            else None,
            "update_status": state.updater.status.model_dump(mode="json"),
            "simulator_scenarios": state.simulator.list_scenarios(),
            "legal_disclaimer": RIOT_LEGAL_DISCLAIMER,
        }

    @app.get("/api/config")
    async def get_config() -> dict[str, Any]:
        return {
            "config": state.config.model_dump(mode="json"),
            "secrets_status": state.secrets.status_summary(),
        }

    @app.put("/api/config")
    async def update_config(req: ConfigUpdateRequest) -> dict[str, Any]:
        prev_order = list(state.config.llm.provider_order)
        prev_openai = state.config.llm.providers.get("openai_compatible")
        prev_openai_sig = (prev_openai.base_url, prev_openai.model) if prev_openai else ("", "")
        prev_gemini = state.config.llm.providers.get("gemini_api")
        prev_gemini_sig = (
            (
                prev_gemini.base_url,
                prev_gemini.model,
                prev_gemini.daily_request_cap,
                prev_gemini.daily_token_cap,
                prev_gemini.monthly_request_cap,
                prev_gemini.monthly_token_cap,
                prev_gemini.monthly_usd_cap,
                prev_gemini.soft_token_budget,
            )
            if prev_gemini
            else None
        )
        prev_agy = state.config.llm.providers.get("antigravity_cli")
        prev_agy_sig = (
            (prev_agy.model, prev_agy.soft_token_budget, prev_agy.enabled)
            if prev_agy
            else None
        )

        merged = state.config.model_dump(mode="json")
        for section in ("riot", "opgg", "lcu", "llm", "notifications", "updates", "overlay"):
            patch = getattr(req, section)
            if isinstance(patch, dict):
                if section == "llm" and "providers" in patch and isinstance(patch["providers"], dict):
                    merged_providers = dict(merged["llm"]["providers"])
                    for pid, pval in patch["providers"].items():
                        if pid in merged_providers and isinstance(pval, dict):
                            merged_providers[pid] = {**merged_providers[pid], **pval}
                    patch = {**patch, "providers": merged_providers}
                merged[section] = {**merged[section], **patch}

        try:
            validated_config = AppConfig.model_validate(merged)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        state.config = validated_config
        state.config.riot.region = state.config.riot.resolved_region()
        state.updater.config = state.config.updates
        if not state.config.overlay.enabled:
            state.overlay_state.visible = False
        state._sync_overlay_window()
        if not state.config.overlay.enabled and state.overlay_controller is not None:
            rel_fn = getattr(state.overlay_controller, "release_idle", None)
            if callable(rel_fn):
                try:
                    rel_fn()
                except Exception:
                    pass
        if (
            state.config.overlay.enabled
            and state.config.overlay.auto_scan_ocr
            and (
                state.current_live_game.is_mayhem
                or state.current_live_game.normalized_mode == "aram_mayhem"
                or state.current_draft.game_mode == "aram_mayhem"
            )
            and (
                state.current_live_game.in_game
                or state.current_draft.gameflow_phase in {"InProgress", "Reconnect"}
            )
        ):
            state._start_mayhem_ocr_loop()
        else:
            state._stop_mayhem_ocr_loop()
        if state.start_lcu and state.config.updates.enabled:
            state.updater.start_background_loop(initial_delay_seconds=1.0)

        saved_secrets: dict[str, str] = {}
        if req.clear_secrets:
            for raw_key in req.clear_secrets:
                env_key = str(raw_key or "").strip().upper()
                if env_key in ALLOWED_SECRET_KEYS:
                    state.secrets.set_runtime(env_key, "")
                    saved_secrets[env_key] = ""
        if req.secrets:
            for env_key in ALLOWED_SECRET_KEYS:
                if env_key in req.secrets and req.secrets[env_key] is not None:
                    val = req.secrets[env_key].strip()
                    if val:
                        state.secrets.set_runtime(env_key, val)
                        saved_secrets[env_key] = val

        if (
            state.opgg.mcp_url != state.config.opgg.mcp_url
            or state.opgg.tier != state.config.opgg.tier
        ):
            state.opgg.mcp_url = state.config.opgg.mcp_url
            state.opgg.tier = state.config.opgg.tier
            state.opgg.invalidate_memory_cache()
        state.opgg.ranking_priority = state.config.opgg.ranking_priority
        state.opgg.min_pick_rate = state.config.opgg.min_pick_rate
        if state.lcu_watcher.lockfile_path != state.config.lcu.lockfile_path:
            state.lcu_watcher.lockfile_path = state.config.lcu.lockfile_path
            await state.lcu_watcher._reset_active_client()
        state.lcu_watcher.default_role = state.config.riot.preferred_role
        state.router.config = state.config
        await state.router.arebuild_providers()

        # Immediately clear prior cooldowns whenever the user enters a new API key or changes provider setup
        new_gemini = state.config.llm.providers.get("gemini_api")
        new_gemini_sig = (
            (
                new_gemini.base_url,
                new_gemini.model,
                new_gemini.daily_request_cap,
                new_gemini.daily_token_cap,
                new_gemini.monthly_request_cap,
                new_gemini.monthly_token_cap,
                new_gemini.monthly_usd_cap,
                new_gemini.soft_token_budget,
            )
            if new_gemini
            else None
        )
        if saved_secrets.get("GEMINI_API_KEY"):
            state.router.reset_exhaustion("gemini_api")
            state.router.reset_exhaustion("antigravity_sdk")
        elif "GEMINI_RELAY_PASSCODE" in saved_secrets or new_gemini_sig != prev_gemini_sig:
            state.router.reset_exhaustion("gemini_api")
        new_agy = state.config.llm.providers.get("antigravity_cli")
        new_agy_sig = (
            (new_agy.model, new_agy.soft_token_budget, new_agy.enabled)
            if new_agy
            else None
        )
        if new_agy_sig != prev_agy_sig:
            state.router.clear_provider_blocks("antigravity_cli")
        new_openai = state.config.llm.providers.get("openai_compatible")
        new_openai_sig = (new_openai.base_url, new_openai.model) if new_openai else ("", "")
        if saved_secrets.get("OPENAI_API_KEY") or new_openai_sig != prev_openai_sig:
            state.router.reset_exhaustion("openai_compatible")
        if state.config.llm.provider_order != prev_order:
            for pid in state.config.llm.provider_order:
                state.router._exhausted_until.pop(pid, None)
                state.router._exhausted_reason.pop(pid, None)
                state.router._unavailable_until.pop(pid, None)
                state.router._unavailable_reason.pop(pid, None)

        if req.persist:
            try:
                save_config(state.config)
            except OSError as exc:
                logger.warning("Could not persist config.yaml: %s", exc)
            if req.persist_secrets and saved_secrets:
                try:
                    save_secrets_to_env(saved_secrets)
                except OSError as exc:
                    logger.warning("Could not persist secrets to local .env: %s", exc)

        statuses = await state.router.get_provider_statuses()
        await state.ws_manager.broadcast(
            "provider_status", [s.model_dump(mode="json") for s in statuses]
        )
        await state._broadcast_overlay_state()
        return {
            "config": state.config.model_dump(mode="json"),
            "secrets_status": state.secrets.status_summary(),
            "providers": [s.model_dump(mode="json") for s in statuses],
        }

    @app.get("/api/providers")
    async def list_providers() -> dict[str, Any]:
        statuses = await state.router.get_provider_statuses()
        return {
            "provider_order": state.config.llm.provider_order,
            "simulate_antigravity_exhausted": state.config.llm.simulate_antigravity_exhausted,
            "providers": [s.model_dump(mode="json") for s in statuses],
            "failover_history": [f.model_dump(mode="json") for f in state.router.recent_failovers],
        }

    @app.post("/api/providers/order")
    async def set_provider_order(req: ProviderOrderRequest) -> dict[str, Any]:
        state.config.llm.provider_order = req.provider_order
        statuses = await state.router.get_provider_statuses()
        await state.ws_manager.broadcast(
            "provider_status", [s.model_dump(mode="json") for s in statuses]
        )
        return {"provider_order": state.config.llm.provider_order, "providers": [s.model_dump(mode="json") for s in statuses]}

    @app.post("/api/providers/simulate-exhaustion")
    async def simulate_exhaustion(req: SimulateExhaustionRequest) -> dict[str, Any]:
        state.config.llm.simulate_antigravity_exhausted = req.exhausted
        if not req.exhausted:
            state.router.reset_exhaustion("antigravity_cli")
            state.router.reset_exhaustion("antigravity_sdk")
        statuses = await state.router.get_provider_statuses()
        await state.ws_manager.broadcast(
            "provider_status", [s.model_dump(mode="json") for s in statuses]
        )
        return {
            "simulate_antigravity_exhausted": req.exhausted,
            "providers": [s.model_dump(mode="json") for s in statuses],
        }

    @app.post("/api/providers/reset")
    async def reset_providers(req: ProviderResetRequest | None = None) -> dict[str, Any]:
        target_id = req.provider_id.strip() if (req and req.provider_id and req.provider_id.strip()) else None
        state.router.reset_exhaustion(target_id)
        statuses = await state.router.get_provider_statuses()
        await state.ws_manager.broadcast(
            "provider_status", [s.model_dump(mode="json") for s in statuses]
        )
        return {"providers": [s.model_dump(mode="json") for s in statuses]}

    @app.post("/api/player/sync")
    async def sync_player(req: RiotSyncRequest) -> dict[str, Any]:
        req_name, req_tag = normalize_riot_id(req.game_name, req.tag_line)
        auto_detected = False
        if req_name or req_tag:
            # Never mix a newly typed game_name with an old config.riot.tag_line
            if not req_name or not req_tag:
                raise HTTPException(
                    status_code=400,
                    detail="Please provide both Riot Name and Tag (e.g. Name#TAG).",
                )
            game_name = req_name
            tag_line = req_tag
            platform_id = (req.platform or state.config.riot.platform).lower()
        elif state.config.riot.game_name and state.config.riot.tag_line:
            game_name = state.config.riot.game_name
            tag_line = state.config.riot.tag_line
            platform_id = (req.platform or state.config.riot.platform).lower()
        else:
            ls = getattr(state.lcu_watcher, "local_summoner", None)
            if ls and getattr(ls, "game_name", "") and getattr(ls, "tag_line", ""):
                game_name = ls.game_name
                tag_line = ls.tag_line
                platform_id = (getattr(ls, "platform", "") or req.platform or state.config.riot.platform).lower()
                auto_detected = True
            else:
                raise HTTPException(
                    status_code=400,
                    detail="No Riot ID configured or detected — enter Riot Name and Tag (e.g. Name#TAG).",
                )
        role = req.preferred_role or state.config.riot.preferred_role

        async with state._sync_lock:
            try:
                profile = await state.riot.get_player_profile(
                    game_name=game_name,
                    tag_line=tag_line,
                    platform=platform_id,
                    preferred_role=role,
                    match_count=state.config.riot.match_history_count,
                    force_refresh=req.force_refresh,
                    auto_detected=auto_detected,
                )
            except RiotApiError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

            if profile.data_source == "demo_profile":
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"Could not find {game_name}#{tag_line} on {platform_id.upper()} "
                        "— check Riot Name, Tag, and Region."
                    ),
                )

            canon_plat = (profile.platform or platform_id).lower()
            state.config.riot.game_name = profile.game_name or game_name
            state.config.riot.tag_line = profile.tag_line or tag_line
            state.config.riot.platform = canon_plat
            state.config.riot.region = profile.region or account_region_for_platform(canon_plat)
            if role.upper() in {"TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"}:
                state.config.riot.preferred_role = role.upper()  # type: ignore[assignment]
            if req.persist:
                try:
                    save_config(state.config)
                except OSError as exc:
                    logger.warning("Could not persist config.yaml after player sync: %s", exc)

            old_profile = state.current_profile
            state.current_profile = profile

        await state.ws_manager.broadcast_model("player_profile", profile)
        state._on_profile_changed(old_profile, profile)
        state._schedule_ai_playstyle_refinement()
        if should_score_comp(state.current_draft):
            await state._attach_comp_scorecard(state.current_draft)
            await state.ws_manager.broadcast_model("draft_state", state.current_draft)
        return profile.model_dump(mode="json")

    @app.get("/api/player/playstyle")
    async def get_player_playstyle() -> dict[str, Any]:
        ls = getattr(state.lcu_watcher, "local_summoner", None)
        stored_matches_count = 0
        if state.current_profile and state.current_profile.data_source != "demo_profile":
            pk = f"{state.current_profile.platform.lower()}:{state.current_profile.game_name.lower()}#{state.current_profile.tag_line.lower()}"
            if hasattr(state.cache, "count_player_matches"):
                stored_matches_count = state.cache.count_player_matches(pk)
        return {
            "playstyle": (
                state.current_profile.playstyle.model_dump(mode="json")
                if (state.current_profile and getattr(state.current_profile, "playstyle", None))
                else None
            ),
            "auto_detected_summoner": (
                {"game_name": ls.game_name, "tag_line": ls.tag_line, "platform": ls.platform}
                if ls
                else None
            ),
            "stored_matches_count": stored_matches_count,
            "data_source": state.current_profile.data_source if state.current_profile else "none",
        }

    @app.get("/api/draft/state")
    async def get_draft_state() -> dict[str, Any]:
        return state.current_draft.model_dump(mode="json")

    @app.get("/api/draft/comp-score")
    async def get_comp_score() -> dict[str, Any]:
        """Return post-ban/pick 5v5 Team Comp Scorecard (computes on demand when picks exist)."""
        draft = state.current_draft
        if draft.game_mode != "draft":
            return {"comp_scorecard": None}
        my_locked = sum(1 for s in draft.my_team if s.champion_name)
        enemy_locked = sum(1 for s in draft.their_team if s.champion_name)
        if my_locked < 1 or enemy_locked < 1:
            return {"comp_scorecard": None}
        if draft.comp_scorecard is not None and should_score_comp(draft):
            await state._attach_comp_scorecard(draft)
            return {
                "comp_scorecard": draft.comp_scorecard.model_dump(mode="json")
                if draft.comp_scorecard
                else None
            }
        scorecard = await score_team_comps(
            draft,
            state.ddragon,
            state.opgg,
            profile=state.current_profile,
            fetch_live_matchups=True,
        )
        return {"comp_scorecard": scorecard.model_dump(mode="json")}

    @app.post("/api/draft/live")
    async def return_to_live_sync() -> dict[str, Any]:
        """Exit Simulator practice mode and immediately resync with the actual League Client."""
        state._cancel_background_llm()
        live_state = await state.lcu_watcher.poll_once(emit=False)
        state.lcu_watcher._last_fingerprint = live_state.draft_fingerprint
        state.current_draft = live_state
        if live_state.gameflow_phase not in {"ChampSelect", "GameStart", "InProgress", "Reconnect"}:
            state._clear_last_locked_context()
        is_active_turn = (
            live_state.gameflow_phase == "ChampSelect"
            and live_state.is_my_turn
            and live_state.turn_action_type in {"ban", "pick"}
        )
        if not is_active_turn:
            state.latest_recommendation = None
            await state.ws_manager.broadcast(
                "recommendation_cleared",
                {
                    "reason": live_state.gameflow_phase
                    if live_state.gameflow_phase != "ChampSelect"
                    else (live_state.phase or "waiting_for_turn")
                },
            )
        await state.ws_manager.broadcast_model("draft_state", live_state)
        if live_state.gameflow_phase == "ChampSelect":
            state._schedule_matchup_prewarm(live_state)
            if is_active_turn:
                await state.push_instant_then_background_llm(
                    auto_pushed=True,
                    run_llm=True,
                )
        return {
            "draft_state": state.current_draft.model_dump(mode="json"),
            "latest_recommendation": state.latest_recommendation.model_dump(mode="json")
            if state.latest_recommendation
            else None,
        }

    @app.post("/api/draft/recommend")
    async def recommend_now(req: RecommendRequest | None = None) -> dict[str, Any]:
        """Return instant non-LLM recommendation immediately (<50ms) and push AI answer in background."""
        turn_override = req.turn_type if req else None
        if (
            state.current_draft.source == "simulator"
            and turn_override in {"ban", "pick"}
            and state.current_draft.turn_action_type != turn_override
        ):
            state.current_draft.turn_action_type = turn_override
            _refresh_manual_fingerprint(state.current_draft)
            await state.ws_manager.broadcast_model("draft_state", state.current_draft)
        rec = await state.push_instant_then_background_llm(
            turn_override=turn_override,
            auto_pushed=False,
            run_llm=True,
        )
        return rec.model_dump(mode="json")

    @app.post("/api/draft/role")
    async def switch_role(req: RoleSwitchRequest) -> dict[str, Any]:
        norm = req.role.strip().upper()
        if norm not in {"TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"}:
            raise HTTPException(status_code=400, detail=f"Invalid role: {req.role}")
        draft = state.current_draft.model_copy(deep=True)
        draft.local_role = norm
        if draft.source != "lcu" or draft.gameflow_phase != "ChampSelect":
            draft.game_mode = "draft"
            draft.bench_enabled = False
            draft.bench_champions = []
        elif draft.game_mode == "draft":
            state.lcu_watcher.set_manual_role_override(
                norm, base_lcu_role=state.current_draft.local_role
            )
        state.lcu_watcher.default_role = norm
        for slot in draft.my_team:
            if slot.is_self:
                slot.assigned_role = norm
        _refresh_manual_fingerprint(draft)
        if state.current_profile and state.current_profile.data_source == "demo_profile":
            state.current_profile = await state.riot.get_player_profile(
                game_name=state.current_profile.game_name,
                tag_line=state.current_profile.tag_line,
                platform=state.current_profile.platform,
                preferred_role=norm,
            )
            await state.ws_manager.broadcast_model("player_profile", state.current_profile)
        in_active_turn = (
            (draft.source == "simulator" and draft.is_my_turn)
            or (draft.gameflow_phase == "ChampSelect" and draft.is_my_turn)
        )
        if draft.source == "lcu" and req.auto_recommend and in_active_turn:
            state.lcu_watcher._last_turn_key = _compute_auto_push_turn_key(draft)
        await state._handle_draft_update(draft, auto_push=(req.auto_recommend and in_active_turn))
        return {
            "draft_state": state.current_draft.model_dump(mode="json"),
            "latest_recommendation": state.latest_recommendation.model_dump(mode="json")
            if state.latest_recommendation
            else None,
        }

    @app.post("/api/draft/board/slot")
    async def edit_board_slot(req: BoardSlotEditRequest) -> dict[str, Any]:
        """Interactive simulator/sandbox board editor: modify any of the 10 team picks and re-evaluate."""
        if state.current_draft.source == "lcu" and state.current_draft.gameflow_phase == "ChampSelect":
            raise HTTPException(
                status_code=400,
                detail="Cannot manually edit board slots while connected to a live read-only Champ Select session.",
            )
        draft = state.current_draft.model_copy(deep=True)
        if draft.source != "simulator":
            draft.source = "simulator"
            draft.phase = "BAN_PICK"
            draft.is_my_turn = True
            draft.turn_action_type = "pick"
            draft.scenario_name = "Custom Draft Sandbox"
        slots = draft.my_team if req.team == "my" else draft.their_team
        target = next((s for s in slots if s.cell_id == req.cell_id), None)
        if not target:
            raise HTTPException(status_code=404, detail=f"Slot cell_id={req.cell_id} not found.")

        cname = req.champion_name.strip()
        if not cname:
            target.champion_id = 0
            target.champion_name = ""
            target.champion_key = ""
            target.icon_url = ""
            target.intent_champion_name = ""
            target.locked_in = False
        else:
            info = state.ddragon.get_by_name(cname)
            if not info:
                raise HTTPException(status_code=404, detail=f"Unknown champion: {cname}")
            if req.as_hover:
                target.champion_id = 0
                target.champion_name = ""
                target.champion_key = info.key
                target.icon_url = info.icon_url
                target.intent_champion_name = info.name
                target.locked_in = False
            else:
                target.champion_id = info.champion_id
                target.champion_name = info.name
                target.champion_key = info.key
                target.icon_url = info.icon_url
                target.intent_champion_name = ""
                target.locked_in = True

        draft.team_comp = compute_team_comp(draft.my_team, state.ddragon, is_enemy=False)
        draft.enemy_comp = compute_team_comp(draft.their_team, state.ddragon, is_enemy=True)
        _refresh_manual_fingerprint(draft)
        await state._handle_draft_update(draft, auto_push=req.auto_recommend)
        return {
            "draft_state": state.current_draft.model_dump(mode="json"),
            "latest_recommendation": state.latest_recommendation.model_dump(mode="json")
            if state.latest_recommendation
            else None,
        }

    @app.post("/api/draft/board/ban")
    async def edit_board_ban(req: BoardBanEditRequest) -> dict[str, Any]:
        """Interactive simulator/sandbox ban editor: add or remove any champion ban and re-evaluate."""
        if state.current_draft.source == "lcu" and state.current_draft.gameflow_phase == "ChampSelect":
            raise HTTPException(
                status_code=400,
                detail="Cannot manually edit bans while connected to a live read-only Champ Select session.",
            )
        draft = state.current_draft.model_copy(deep=True)
        if draft.source != "simulator":
            draft.source = "simulator"
            draft.phase = "BAN_PICK"
            draft.is_my_turn = True
            draft.turn_action_type = "ban"
            draft.scenario_name = "Custom Draft Sandbox"
        ban_list = draft.my_bans if req.team == "my" else draft.their_bans
        info = state.ddragon.get_by_name(req.champion_name)
        if not info:
            raise HTTPException(status_code=404, detail=f"Unknown champion: {req.champion_name}")

        if req.action == "remove":
            ban_list[:] = [b for b in ban_list if b.champion_name.lower() != info.name.lower()]
        else:
            already = any(b.champion_name.lower() == info.name.lower() for b in (*draft.my_bans, *draft.their_bans))
            if not already:
                if len(ban_list) >= 5:
                    ban_list.pop(0)
                ban_list.append(
                    BanEntry(
                        champion_id=info.champion_id,
                        champion_name=info.name,
                        champion_key=info.key,
                        icon_url=info.icon_url,
                    )
                )

        _refresh_manual_fingerprint(draft)
        await state._handle_draft_update(draft, auto_push=req.auto_recommend)
        return {
            "draft_state": state.current_draft.model_dump(mode="json"),
            "latest_recommendation": state.latest_recommendation.model_dump(mode="json")
            if state.latest_recommendation
            else None,
        }

    @app.post("/api/draft/board/bench")
    async def edit_board_bench(req: BoardBenchEditRequest) -> dict[str, Any]:
        """Interactive ARAM / ARAM: Mayhem simulator bench editor: add, remove, or swap with your current roll."""
        if state.current_draft.source == "lcu" and state.current_draft.gameflow_phase == "ChampSelect":
            raise HTTPException(
                status_code=400,
                detail="Cannot manually edit bench champions while connected to a live read-only Champ Select session.",
            )
        draft = state.current_draft.model_copy(deep=True)
        info = state.ddragon.get_by_name(req.champion_name)
        if not info:
            raise HTTPException(status_code=404, detail=f"Unknown champion: {req.champion_name}")

        if draft.game_mode not in {"aram", "aram_mayhem"}:
            draft.game_mode = "aram"
            draft.local_role = "ARAM"
            draft.bench_enabled = True
        if draft.source != "simulator":
            draft.source = "simulator"
            draft.phase = "FINALIZATION"
            draft.is_my_turn = True
            draft.turn_action_type = "pick"
            draft.scenario_name = "Custom ARAM Sandbox"

        if req.action == "remove":
            draft.bench_champions = [
                b for b in draft.bench_champions if b.champion_name.lower() != info.name.lower()
            ]
        elif req.action == "swap_self":
            teammate_names = {
                s.champion_name.lower() for s in draft.my_team if not s.is_self and s.champion_name
            }
            if info.name.lower() in teammate_names:
                raise HTTPException(
                    status_code=400,
                    detail=f"Cannot swap to {info.name}: already held by an allied teammate.",
                )
            self_slot = next((s for s in draft.my_team if s.is_self), None)
            if self_slot:
                old_id = self_slot.champion_id
                old_name = self_slot.champion_name
                old_key = self_slot.champion_key
                old_icon = self_slot.icon_url
                draft.bench_champions = [
                    b
                    for b in draft.bench_champions
                    if b.champion_name.lower() not in {info.name.lower(), old_name.lower()}
                ]
                if old_name and old_name.lower() != info.name.lower():
                    draft.bench_champions.insert(
                        0,
                        BenchChampion(
                            champion_id=old_id,
                            champion_name=old_name,
                            champion_key=old_key,
                            icon_url=old_icon,
                        ),
                    )
                self_slot.champion_id = info.champion_id
                self_slot.champion_name = info.name
                self_slot.champion_key = info.key
                self_slot.icon_url = info.icon_url
                self_slot.locked_in = True
        else:
            team_names = {s.champion_name.lower() for s in draft.my_team if s.champion_name}
            bench_names = {b.champion_name.lower() for b in draft.bench_champions}
            if info.name.lower() not in team_names and info.name.lower() not in bench_names:
                if len(draft.bench_champions) >= 10:
                    draft.bench_champions.pop(0)
                draft.bench_champions.append(
                    BenchChampion(
                        champion_id=info.champion_id,
                        champion_name=info.name,
                        champion_key=info.key,
                        icon_url=info.icon_url,
                    )
                )

        draft.team_comp = compute_team_comp(draft.my_team, state.ddragon, is_enemy=False)
        _refresh_manual_fingerprint(draft)
        await state._handle_draft_update(draft, auto_push=req.auto_recommend)
        return {
            "draft_state": state.current_draft.model_dump(mode="json"),
            "latest_recommendation": state.latest_recommendation.model_dump(mode="json")
            if state.latest_recommendation
            else None,
        }

    @app.get("/api/opgg/meta")
    async def get_opgg_meta(
        role: str | None = None,
        force_refresh: bool = False,
        game_mode: str | None = None,
    ) -> dict[str, Any]:
        """Return OP.GG role or ARAM/Mayhem champion statistics sorted by win rate first (WR > Tier)."""
        eff_mode = (game_mode or state.current_draft.game_mode or "draft").strip().lower()
        target_role = (role or state.current_draft.local_role or state.config.riot.preferred_role).strip().upper()
        if eff_mode in {"aram", "aram_mayhem"} or target_role == "ARAM":
            is_mayhem = eff_mode == "aram_mayhem"
            target_role = "ARAM"
            extra_pool: list[tuple[str, int, list[str], str]] = []
            for s in state.current_draft.my_team:
                if s.champion_name:
                    ci = state.ddragon.get_by_name(s.champion_name)
                    extra_pool.append(
                        (
                            ci.name if ci else s.champion_name,
                            ci.champion_id if ci else s.champion_id,
                            list(ci.traits) if ci else [],
                            ci.damage_type if ci else "",
                        )
                    )
            for b in state.current_draft.bench_champions:
                if b.champion_name:
                    ci = state.ddragon.get_by_name(b.champion_name)
                    extra_pool.append(
                        (
                            ci.name if ci else b.champion_name,
                            ci.champion_id if ci else b.champion_id,
                            list(ci.traits) if ci else [],
                            ci.damage_type if ci else "",
                        )
                    )
            def _trait_lookup(cname: str) -> tuple[list[str], str]:
                ci = state.ddragon.get_by_name(cname)
                return (list(ci.traits), ci.damage_type) if ci else ([], "")

            stats = await state.opgg.get_aram_meta(
                mayhem=is_mayhem,
                extra_champions=extra_pool,
                force_refresh=force_refresh,
                trait_lookup=_trait_lookup,
            )
            eff_mode = "aram_mayhem" if is_mayhem else "aram"
        else:
            eff_mode = "draft"
            if target_role not in {"TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"}:
                target_role = "MIDDLE"
            stats = await state.opgg.get_lane_meta(target_role, force_refresh=force_refresh)

        recent_map = (
            {c.champion_name.lower(): c for c in state.current_profile.recent_champions}
            if state.current_profile
            else {}
        )
        mastery_map = (
            {m.champion_name.lower(): m for m in state.current_profile.masteries}
            if state.current_profile
            else {}
        )

        rows = []
        for s in stats:
            info = state.ddragon.get_by_name(s.champion_name)
            low = s.champion_name.lower()
            rc = recent_map.get(low)
            ms = mastery_map.get(low)
            rows.append(
                {
                    **s.model_dump(mode="json"),
                    "champion_key": info.key if info else "",
                    "icon_url": info.icon_url if info else "",
                    "damage_type": info.damage_type if info else "",
                    "personal_win_rate": rc.win_rate if rc else None,
                    "personal_games": rc.games if rc else 0,
                    "mastery_points": ms.mastery_points if ms else 0,
                }
            )
        return {
            "role": target_role,
            "game_mode": eff_mode,
            "ranking_priority": state.opgg.ranking_priority,
            "min_pick_rate": 0.0 if eff_mode in {"aram", "aram_mayhem"} else state.opgg.min_pick_rate,
            "tier_filter": "all" if eff_mode in {"aram", "aram_mayhem"} else state.opgg.tier,
            "data_source": stats[0].data_source if stats else "offline_meta_snapshot",
            "count": len(rows),
            "champions": rows,
        }

    @app.get("/api/simulator/scenarios")
    async def list_scenarios() -> dict[str, Any]:
        return {
            "active_scenario_id": state.simulator.active_scenario_id,
            "step_index": state.simulator.step_index,
            "scenarios": state.simulator.list_scenarios(),
        }

    @app.post("/api/simulator/select")
    async def select_scenario(req: SimulatorSelectRequest) -> dict[str, Any]:
        try:
            draft = state.simulator.select_scenario(req.scenario_id, req.step_index)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        # Keep demo profile aligned with scenario role when no real Riot ID is synced
        if state.current_profile and state.current_profile.data_source == "demo_profile":
            profile_role = (
                draft.local_role
                if draft.local_role in {"TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"}
                else state.config.riot.preferred_role
            )
            state.current_profile = await state.riot.get_player_profile(
                game_name=state.current_profile.game_name,
                tag_line=state.current_profile.tag_line,
                platform=state.current_profile.platform,
                preferred_role=profile_role,
            )
            await state.ws_manager.broadcast_model("player_profile", state.current_profile)

        state._schedule_llm_prewarm()
        await state._handle_draft_update(draft, auto_push=(req.auto_recommend and draft.is_my_turn))
        return {
            "draft_state": state.current_draft.model_dump(mode="json"),
            "latest_recommendation": state.latest_recommendation.model_dump(mode="json")
            if state.latest_recommendation
            else None,
        }

    @app.post("/api/simulator/step")
    async def step_simulator(direction: Literal["next", "prev"] = "next") -> dict[str, Any]:
        draft = (
            state.simulator.prev_step()
            if direction == "prev"
            else state.simulator.next_step()
        )
        await state._handle_draft_update(draft, auto_push=draft.is_my_turn)
        return {
            "step_index": state.simulator.step_index,
            "draft_state": state.current_draft.model_dump(mode="json"),
            "latest_recommendation": state.latest_recommendation.model_dump(mode="json")
            if state.latest_recommendation
            else None,
        }

    @app.get("/api/champions")
    async def list_champions(
        request: Request,
        response: Response,
        role: str | None = None,
    ) -> Any:
        etag = f'W/"{state.ddragon.patch}:{(role or "all").upper()}"'
        if request.headers.get("if-none-match") == etag:
            return Response(
                status_code=304,
                headers={"ETag": etag, "Cache-Control": "private, max-age=300"},
            )
        response.headers["ETag"] = etag
        response.headers["Cache-Control"] = "private, max-age=300"
        if role:
            champs = [
                state.ddragon.serialize_champion(c)
                for c in state.ddragon.list_by_role(role)
            ]
        else:
            champs = state.ddragon.serialize_all()
        return {
            "patch": state.ddragon.patch,
            "champions": champs,
        }

    @app.get("/api/mayhem/live-game")
    async def get_mayhem_live_game() -> dict[str, Any]:
        """Read-only probe of Riot's local Live Client Data API (127.0.0.1:2999)."""
        live = await state.sync_live_game(broadcast=True)
        return {
            "live_game": live.model_dump(mode="json"),
            "suggested_champion": state.suggested_mayhem_champion(),
        }

    @app.get("/api/mayhem/augments")
    async def get_mayhem_augments(
        champion: str,
        rarity: str = "all",
        force_refresh: bool = False,
    ) -> dict[str, Any]:
        """Return full live OP.GG ARAM: Mayhem augment strength catalog for a champion (0 LLM calls)."""
        info = state.ddragon.get_by_name(champion)
        if not info:
            raise HTTPException(status_code=404, detail=f"Unknown champion: {champion}")

        catalog, data_source = await state.opgg.get_champion_mayhem_augments(
            champion_name=info.name,
            champion_key=info.key,
            champion_id=info.champion_id,
            traits=list(info.traits),
            damage_type=info.damage_type,
            force_refresh=force_refresh,
        )

        norm_rarity = (rarity or "all").strip().lower()
        counts_by_rarity: dict[str, int] = {"silver": 0, "gold": 0, "prismatic": 0, "unknown": 0}
        counts_by_grade: dict[str, int] = {"S+": 0, "S": 0, "A": 0, "B": 0, "C": 0, "D": 0}
        for aug in catalog:
            r_key = aug.rarity if aug.rarity in counts_by_rarity else "unknown"
            counts_by_rarity[r_key] += 1
            if aug.grade in counts_by_grade:
                counts_by_grade[aug.grade] += 1

        filtered = (
            [a for a in catalog if a.rarity == norm_rarity]
            if norm_rarity in {"silver", "gold", "prismatic"}
            else catalog
        )
        serialized = [
            {
                **a.model_dump(mode="json"),
                "grade": a.grade,
            }
            for a in filtered
        ]
        return {
            "champion_name": info.name,
            "champion_key": info.key,
            "champion_id": info.champion_id,
            "icon_url": info.icon_url,
            "data_source": data_source,
            "uses_llm": False,
            "rarity_filter": norm_rarity,
            "total_count": len(catalog),
            "filtered_count": len(serialized),
            "counts_by_rarity": counts_by_rarity,
            "counts_by_grade": counts_by_grade,
            "augments": serialized,
        }

    @app.post("/api/mayhem/evaluate")
    async def evaluate_mayhem_augments(req: MayhemEvaluateRequest) -> dict[str, Any]:
        """Deterministic non-LLM ARAM: Mayhem augment pick & refresh recommendation (<5ms, 0 AI tokens)."""
        info = state.ddragon.get_by_name(req.champion_name)
        if not info:
            raise HTTPException(status_code=404, detail=f"Unknown champion: {req.champion_name}")

        catalog, data_source = await state.opgg.get_champion_mayhem_augments(
            champion_name=info.name,
            champion_key=info.key,
            champion_id=info.champion_id,
            traits=list(info.traits),
            damage_type=info.damage_type,
            force_refresh=req.force_refresh,
        )
        live = state.current_live_game
        same_live_champ = bool(
            live.in_game and live.champion_name and live.champion_name.lower() == info.name.lower()
        )
        eff_level = req.player_level if req.player_level is not None else (live.level if same_live_champ else None)
        eff_time = req.game_time_seconds if req.game_time_seconds is not None else (live.game_time_seconds if same_live_champ else None)
        eff_items = req.items if req.items else (list(live.items) if same_live_champ else [])
        eff_arch = req.build_archetype or (live.build_archetype if same_live_champ else "")
        eff_enemies = req.enemy_champions if req.enemy_champions else (list(live.enemy_champions) if same_live_champ else [])

        if same_live_champ and not req.enemy_champions:
            e_tanks = live.enemy_tank_count
            e_ranged = live.enemy_ranged_count
            e_dive = live.enemy_assassin_dive_count
            e_healers = live.enemy_healer_count
        else:
            enemy_counts = count_enemy_comp_traits(eff_enemies, state.ddragon)
            e_tanks = enemy_counts["tank"]
            e_ranged = enemy_counts["ranged"]
            e_dive = enemy_counts["assassin_dive"]
            e_healers = enemy_counts["healer"]

        if req.enemy_tank_count is not None:
            e_tanks = req.enemy_tank_count
        if req.enemy_ranged_count is not None:
            e_ranged = req.enemy_ranged_count
        if req.enemy_assassin_dive_count is not None:
            e_dive = req.enemy_assassin_dive_count
        if req.enemy_healer_count is not None:
            e_healers = req.enemy_healer_count

        evaluation = evaluate_augment_offer(
            champion_name=info.name,
            catalog=catalog,
            offered=req.offered,
            data_source=data_source,
            rarity=req.rarity,
            refreshes_available=req.refreshes_available,
            already_seen=req.already_seen or [],
            command_line_headliner=req.command_line_headliner,
            picked_augments=req.picked_augments or [],
            player_level=eff_level,
            game_time_seconds=eff_time,
            items=eff_items,
            build_archetype=eff_arch,
            enemy_champions=eff_enemies,
            enemy_tank_count=e_tanks,
            enemy_ranged_count=e_ranged,
            enemy_assassin_dive_count=e_dive,
            enemy_healer_count=e_healers,
            champion_traits=list(info.traits),
        )

        # Keep live overlay HUD in sync whenever user evaluates manually
        async with state._overlay_lock:
            state.overlay_state.champion_name = info.name
            state.overlay_state.champion_icon_url = info.icon_url
            state.overlay_state.offered = [s.strip() for s in (list(req.offered) + ["", "", ""])[:3]]
            state.overlay_state.rarity = req.rarity
            if req.refreshes_available is not None and len(req.refreshes_available) == 3:
                state.overlay_state.refreshes_available = list(req.refreshes_available)
            if req.picked_augments is not None:
                state.overlay_state.picked_augments = [x.strip() for x in req.picked_augments if x.strip()][:4]
            if req.already_seen is not None:
                state.overlay_state.already_seen = [x.strip() for x in req.already_seen if x.strip()]
            state.overlay_state.command_line_headliner = req.command_line_headliner
            state.overlay_state.source = "manual"
            state.overlay_state.evaluation = evaluation
            await state._broadcast_overlay_state()

        return evaluation.model_dump(mode="json")

    @app.get("/api/overlay/state")
    async def get_overlay_state() -> dict[str, Any]:
        return state.overlay_state.model_dump(mode="json")

    @app.post("/api/overlay/show")
    async def show_overlay() -> dict[str, Any]:
        async with state._overlay_lock:
            state.overlay_state.visible = True
            state._overlay_dismissed_signature = None
            if state.overlay_state.evaluation is None and any(s.strip() for s in state.overlay_state.offered):
                await state._recompute_overlay_evaluation()
            state._sync_overlay_window()
            await state._broadcast_overlay_state()
            return state.overlay_state.model_dump(mode="json")

    @app.post("/api/overlay/hide")
    async def hide_overlay() -> dict[str, Any]:
        async with state._overlay_lock:
            state.overlay_state.visible = False
            sig = tuple(s.strip().lower() for s in state.overlay_state.offered if s.strip())
            if sig:
                state._overlay_dismissed_signature = sig
            state._sync_overlay_window()
            await state._broadcast_overlay_state()
            return state.overlay_state.model_dump(mode="json")

    @app.post("/api/overlay/toggle")
    async def toggle_overlay() -> dict[str, Any]:
        async with state._overlay_lock:
            next_vis = not state.overlay_state.visible
            state.overlay_state.visible = next_vis
            if not next_vis:
                sig = tuple(s.strip().lower() for s in state.overlay_state.offered if s.strip())
                if sig:
                    state._overlay_dismissed_signature = sig
            else:
                state._overlay_dismissed_signature = None
                if state.overlay_state.evaluation is None and any(s.strip() for s in state.overlay_state.offered):
                    await state._recompute_overlay_evaluation()
            state._sync_overlay_window()
            await state._broadcast_overlay_state()
            return state.overlay_state.model_dump(mode="json")

    @app.post("/api/overlay/scan")
    async def scan_overlay_screen() -> dict[str, Any]:
        updated = await state.scan_mayhem_screen_once(manual_trigger=True)
        return updated.model_dump(mode="json")

    @app.post("/api/overlay/action")
    async def handle_overlay_action(req: MayhemOverlayActionRequest) -> dict[str, Any]:
        updated = await state.apply_overlay_action(req)
        return updated.model_dump(mode="json")

    @app.get("/api/compliance/report")
    async def compliance_report() -> dict[str, Any]:
        return run_compliance_audit().to_dict()

    @app.websocket("/ws/draft")
    async def draft_ws(websocket: WebSocket) -> None:
        channel = websocket.query_params.get("channel", "all")
        await state.ws_manager.connect(websocket, channel=channel)
        try:
            # Overlay HUD receives only live_game_state & mayhem_overlay_state
            if channel == "overlay":
                await websocket.send_json(
                    {"type": "live_game_state", "payload": state.current_live_game.model_dump(mode="json")}
                )
                await websocket.send_json(
                    {"type": "mayhem_overlay_state", "payload": state.overlay_state.model_dump(mode="json")}
                )
            else:
                # Push complete initial snapshot immediately upon connect / reconnect
                await websocket.send_json(
                    {"type": "draft_state", "payload": state.current_draft.model_dump(mode="json")}
                )
                statuses = await state.router.get_provider_statuses()
                await websocket.send_json(
                    {"type": "provider_status", "payload": [s.model_dump(mode="json") for s in statuses]}
                )
                if state.updater.status.state != "idle":
                    await websocket.send_json(
                        {"type": "update_status", "payload": state.updater.status.model_dump(mode="json")}
                    )
                await websocket.send_json(
                    {"type": "live_game_state", "payload": state.current_live_game.model_dump(mode="json")}
                )
                if (
                    state.overlay_state.visible
                    or state.overlay_state.evaluation is not None
                    or state.overlay_state.picked_augments
                    or any(s.strip() for s in state.overlay_state.offered)
                    or state.overlay_state.source != "idle"
                ):
                    await websocket.send_json(
                        {"type": "mayhem_overlay_state", "payload": state.overlay_state.model_dump(mode="json")}
                    )
                if state.latest_recommendation:
                    await websocket.send_json(
                        {
                            "type": "recommendation_pushed",
                            "payload": state.latest_recommendation.model_dump(mode="json"),
                        }
                    )
                else:
                    await websocket.send_json(
                        {
                            "type": "recommendation_cleared",
                            "payload": {"reason": "initial_snapshot"},
                        }
                    )
            while True:
                # Keep-alive / client ping listener
                msg = await websocket.receive_text()
                if msg == "ping":
                    await websocket.send_json({"type": "pong"})
        except (WebSocketDisconnect, Exception):
            pass
        finally:
            state.ws_manager.disconnect(websocket)

    # Serve compiled React/Vite frontend if present (works in both source & frozen .exe mode)
    dist_dir = bundle_root() / "frontend" / "dist"
    if not dist_dir.is_dir():
        dist_dir = Path(__file__).resolve().parents[3] / "frontend" / "dist"
    if dist_dir.is_dir():
        dist_resolved = dist_dir.resolve()
        assets_dir = dist_dir / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/{full_path:path}")
        async def serve_spa(full_path: str):
            if full_path:
                try:
                    candidate = (dist_resolved / full_path).resolve()
                    if candidate.is_relative_to(dist_resolved) and candidate.is_file():
                        return FileResponse(str(candidate))
                except (OSError, ValueError):
                    pass
            return FileResponse(str(dist_resolved / "index.html"))

    return app


_default_app: FastAPI | None = None


def __getattr__(name: str) -> Any:
    global _default_app
    if name == "app":
        if _default_app is None:
            _default_app = create_app()
        return _default_app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
