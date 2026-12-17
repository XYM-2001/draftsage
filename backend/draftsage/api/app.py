"""FastAPI + WebSocket backend for DraftSage.

Provides:
- Real-time WebSocket push (`/ws/draft`) when it becomes the user's turn to Ban or Pick
- REST endpoints for Riot ID sync, configurable LLM provider chain, Antigravity->Gemini
  failover testing, interactive Draft Simulator, and live Riot Compliance audit reporting
- Serves compiled React/Vite frontend automatically when `frontend/dist` exists
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from draftsage import APP_NAME, __version__
from draftsage.agent.draft_agent import DraftAdvisorAgent
from draftsage.compliance.audit import run_compliance_audit
from draftsage.compliance.policy import RIOT_LEGAL_DISCLAIMER
from draftsage.config import (
    AppConfig,
    SecretStore,
    bundle_root,
    default_data_dir,
    load_config,
    save_config,
    save_secrets_to_env,
)
from draftsage.llm.router import LLMRouter
from draftsage.llm.schemas import DraftRecommendationResponse, FailoverEvent
from draftsage.services.cache import SqliteCache
from draftsage.services.ddragon import DataDragonService
from draftsage.services.draft_simulator import DraftSimulator
from draftsage.services.lcu_watcher import (
    BanEntry,
    BenchChampion,
    DraftState,
    LcuWatcher,
    build_non_draft_state,
    compute_team_comp,
)
from draftsage.services.live_game import LiveGameState, ReadOnlyLiveGameClient
from draftsage.services.mayhem_advisor import evaluate_augment_offer
from draftsage.services.opgg_mcp import OpggMcpClient
from draftsage.services.riot_api import PlayerProfile, RiotApiClient, RiotApiError
from draftsage.services.updater import AutoUpdater, UpdateStatus

logger = logging.getLogger(__name__)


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


class ConnectionManager:
    """Broadcasts live draft turns, AI recommendations, and LLM failover events over WebSocket."""

    def __init__(self) -> None:
        self._connections: set[WebSocket] = set()

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self._connections.add(ws)

    def disconnect(self, ws: WebSocket) -> None:
        self._connections.discard(ws)

    async def broadcast(self, event_type: str, payload: Any) -> None:
        if not self._connections:
            return
        raw = json.dumps({"type": event_type, "payload": payload}, separators=(",", ":"))
        stale: list[WebSocket] = []
        for ws in list(self._connections):
            try:
                await ws.send_text(raw)
            except Exception:
                stale.append(ws)
        for ws in stale:
            self.disconnect(ws)

    async def close_all(self) -> None:
        for ws in list(self._connections):
            try:
                await ws.close(code=1001)
            except Exception:
                pass
            self.disconnect(ws)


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
        self.riot = RiotApiClient(self.secrets, self.ddragon, cache=self.cache)
        self.opgg = OpggMcpClient(
            mcp_url=self.config.opgg.mcp_url,
            tier=self.config.opgg.tier,
            ranking_priority=self.config.opgg.ranking_priority,
            min_pick_rate=self.config.opgg.min_pick_rate,
            cache=self.cache,
            cache_ttl_seconds=self.config.opgg.cache_ttl_seconds,
        )
        self.router = LLMRouter(
            config=self.config,
            secrets=self.secrets,
            on_failover=self._handle_failover,
            enable_response_cache=True,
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
        self.latest_recommendation: DraftRecommendationResponse | None = None
        self._recommend_lock = asyncio.Lock()
        self._bg_llm_task: asyncio.Task[None] | None = None
        self._mayhem_prewarm_task: asyncio.Task[None] | None = None
        self._matchup_prewarm_task: asyncio.Task[None] | None = None
        self._last_matchup_prewarm_key: str = ""
        self._live_sync_task: asyncio.Task[None] | None = None
        self._rec_generation: int = 0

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
        await self.ws_manager.broadcast("update_status", status.model_dump(mode="json"))

    async def startup(self) -> None:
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
            self.lcu_watcher.start()
            if live.gameflow_phase in {"InProgress", "Reconnect"}:
                self._start_live_game_monitor()
            # Pre-warm all 5 OP.GG lanes in background so the first draft turn has 0ms OP.GG wait
            self._prewarm_task = asyncio.create_task(self._prewarm_opgg(), name="draftsage-opgg-prewarm")
        else:
            self._prewarm_task = None
        if self.start_lcu and self.config.updates.enabled:
            self.updater.start_background_loop()

    async def _prewarm_opgg(self) -> None:
        try:
            await self.opgg.get_all_roles_meta()
        except Exception as exc:
            logger.debug("Background OP.GG prewarm skipped: %s", exc)

    def _schedule_matchup_prewarm(self, draft: DraftState) -> None:
        """Silently warm OP.GG counters/synergies for revealed picks & bans while waiting for your turn."""
        if draft.game_mode != "draft":
            return
        prewarm_sig = json.dumps(
            {
                "role": draft.local_role,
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
            return
        snapshot = draft.model_copy(deep=True)

        async def _run() -> None:
            try:
                await self.agent.prewarm_draft_matchups(snapshot)
            except Exception as exc:
                logger.debug("Background draft matchup prewarm skipped: %s", exc)

        self._matchup_prewarm_task = asyncio.create_task(_run(), name="draftsage-matchup-prewarm")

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
        return (
            live.in_game,
            live.source,
            live.is_mayhem,
            live.champion_name,
            live.level,
            live.is_dead,
            live.unlocked_augment_slots,
            live.can_select_augment_now,
        )

    def _stop_live_game_monitor(self) -> None:
        task = getattr(self, "_live_sync_task", None)
        if task and not task.done():
            task.cancel()
        self._live_sync_task = None

    def _start_live_game_monitor(self, poll_seconds: float = 4.0) -> None:
        """Poll official Riot Live Client Data API (127.0.0.1:2999) every 4s ONLY while InProgress.

        Handles loading-screen delay before port 2999 opens and automatically pushes
        Level 3/7/11/15 augment milestones & dead/fountain selection windows with <0.05% CPU.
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
                        await self.ws_manager.broadcast("live_game_state", live.model_dump(mode="json"))
                    await asyncio.sleep(poll_seconds)
            except asyncio.CancelledError:
                return
            except Exception as exc:
                logger.debug("Live game monitor stopped cleanly: %s", exc)

        self._live_sync_task = asyncio.create_task(_loop(), name="draftsage-live-game-monitor")

    async def sync_live_game(self, broadcast: bool = False) -> LiveGameState:
        """Read-only probe of Riot's Live Client Data API (127.0.0.1:2999) with Champ Select carryover."""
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
        if broadcast:
            await self.ws_manager.broadcast("live_game_state", live.model_dump(mode="json"))
        return live

    async def shutdown(self) -> None:
        self._cancel_background_llm()
        self._stop_live_game_monitor()
        for task in (
            getattr(self, "_prewarm_task", None),
            getattr(self, "_mayhem_prewarm_task", None),
            getattr(self, "_matchup_prewarm_task", None),
        ):
            if task and not task.done():
                task.cancel()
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
    ) -> None:
        """Run the configured LLM completely decoupled in the background and push when ready."""
        try:
            ai_rec = await self.agent.recommend_with_llm(
                draft=draft,
                profile=profile,
                turn_override=turn_override,
                auto_pushed=auto_pushed,
            )
            # Drop stale AI answers if a newer draft turn, swap, or manual Analyze superseded this run
            if gen != self._rec_generation:
                return
            # Strict turn-only guard: never broadcast an auto-pushed AI answer after your turn has ended
            if auto_pushed and (
                (self.current_draft.source == "lcu" and self.current_draft.gameflow_phase != "ChampSelect")
                or not self.current_draft.is_my_turn
            ):
                return
            # Re-sanitize against any simultaneous teammate bans/picks that landed while LLM was running
            ai_rec = await self.agent.sanitize_live_unavailable(
                ai_rec, self.current_draft, profile
            )
            if gen != self._rec_generation:
                return
            self.latest_recommendation = ai_rec
            await self.ws_manager.broadcast("recommendation_pushed", ai_rec.model_dump(mode="json"))
            statuses = await self.router.get_provider_statuses()
            await self.ws_manager.broadcast(
                "provider_status", [s.model_dump(mode="json") for s in statuses]
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("Background LLM refinement failed (%s); keeping instant non-LLM recommendation.", exc)
            if gen == self._rec_generation:
                await self.ws_manager.broadcast("ai_refinement_stopped", {"reason": str(exc)})

    async def push_instant_then_background_llm(
        self,
        turn_override: str | None = None,
        auto_pushed: bool = False,
        run_llm: bool = True,
    ) -> DraftRecommendationResponse:
        """Immediately push a full-data non-LLM recommendation (<50ms), then let the LLM run
        in the background and push its AI answer as soon as it finishes.
        """
        self._cancel_background_llm()
        gen = self._rec_generation
        draft = self.current_draft.model_copy(deep=True)
        profile = await self._ensure_profile()
        will_run_llm = bool(run_llm and self.agent.has_remote_llm_enabled())

        instant_rec = await self.agent.recommend_non_llm(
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
        await self.ws_manager.broadcast("recommendation_pushed", instant_rec.model_dump(mode="json"))

        if will_run_llm:
            self._bg_llm_task = asyncio.create_task(
                self._run_background_llm(
                    gen=gen,
                    draft=draft,
                    profile=profile,
                    turn_override=turn_override,
                    auto_pushed=auto_pushed,
                ),
                name=f"draftsage-bg-llm-{gen}",
            )

        return instant_rec

    async def _handle_failover(self, event: FailoverEvent) -> None:
        await self.ws_manager.broadcast("provider_failover", event.model_dump(mode="json"))

    async def _handle_lcu_update(self, draft: DraftState, auto_push: bool) -> None:
        """Handle live updates from the League Client watcher without ever blocking future polls."""
        entering_champ_select = draft.gameflow_phase == "ChampSelect"
        # Respect manual Simulator practice mode unless a real live Champ Select just started
        if self.current_draft.source == "simulator" and not entering_champ_select:
            return

        # Pre-warm OP.GG cache as soon as ReadyCheck or ChampSelect begins
        if draft.gameflow_phase in {"ReadyCheck", "ChampSelect"}:
            prewarm = getattr(self, "_prewarm_task", None)
            if not prewarm or prewarm.done():
                self._prewarm_task = asyncio.create_task(self._prewarm_opgg(), name="draftsage-opgg-prewarm")

        # Clear stale recommendations when exiting Champ Select (e.g., dodge -> Lobby or start -> InProgress)
        if not entering_champ_select and self.latest_recommendation is not None:
            self._cancel_background_llm()
            self.latest_recommendation = None
            await self.ws_manager.broadcast("recommendation_cleared", {"reason": draft.gameflow_phase})
        elif entering_champ_select and self.current_draft.source == "simulator":
            self._cancel_background_llm()
            self.latest_recommendation = None
            await self.ws_manager.broadcast("recommendation_cleared", {"reason": "LiveChampSelect"})

        self.current_draft = draft
        if entering_champ_select:
            self._record_champ_select_context(draft)
        await self.ws_manager.broadcast("draft_state", draft.model_dump(mode="json"))

        if draft.gameflow_phase in {"InProgress", "Reconnect"}:
            self._start_live_game_monitor()
        else:
            self._stop_live_game_monitor()
            if self.current_live_game.in_game:
                self.current_live_game = LiveGameState()
                await self.ws_manager.broadcast("live_game_state", self.current_live_game.model_dump(mode="json"))

        if not entering_champ_select:
            self._last_matchup_prewarm_key = ""
            if not self.is_match_busy():
                await self.updater.on_match_idle()
            return

        # Silently pre-warm OP.GG matchups/synergies for revealed picks & bans (0 recommendations pushed, 0 LLM tokens)
        self._schedule_matchup_prewarm(draft)

        if (
            auto_push
            and draft.is_my_turn
            and draft.turn_action_type in {"ban", "pick"}
            and self.config.notifications.auto_push_on_turn
        ):
            # Active Ban/Pick turn (or pick-order swap into turn): push instant non-LLM now, run LLM in background!
            await self.push_instant_then_background_llm(auto_pushed=True, run_llm=True)
        elif draft.game_mode == "draft" and draft.is_my_turn and self.latest_recommendation is not None:
            # Simultaneous Ban or Double-Pick guard: if a teammate just banned/picked a champion shown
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
            if live_unavail and any(
                r.champion_name.lower() in live_unavail
                for r in self.latest_recommendation.recommendations
            ):
                profile = await self._ensure_profile()
                sanitized = await self.agent.sanitize_live_unavailable(
                    self.latest_recommendation, draft, profile
                )
                self.latest_recommendation = sanitized
                await self.ws_manager.broadcast(
                    "recommendation_pushed", sanitized.model_dump(mode="json")
                )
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
        self.current_draft = draft
        if draft.game_mode == "aram_mayhem":
            self._record_champ_select_context(draft)
        await self.ws_manager.broadcast("draft_state", draft.model_dump(mode="json"))

        if auto_push and draft.is_my_turn and self.config.notifications.auto_push_on_turn:
            try:
                # Always push instant non-LLM recommendation first (<30ms), then run LLM in background!
                await self.push_instant_then_background_llm(
                    auto_pushed=True,
                    run_llm=True,
                )
            except Exception as exc:
                logger.exception("Auto-pushed recommendation failed: %s", exc)
        elif draft.source == "lcu" and not draft.is_my_turn and self.latest_recommendation is not None:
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
                await self.ws_manager.broadcast(
                    "recommendation_pushed", prelim.model_dump(mode="json")
                )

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
            await self.ws_manager.broadcast("recommendation_pushed", rec.model_dump(mode="json"))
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
    secrets: dict[str, str] | None = None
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


class ProviderOrderRequest(BaseModel):
    provider_order: list[str] = Field(min_length=1)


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
    refreshes_available: list[bool] | None = None
    already_seen: list[str] = Field(default_factory=list)
    command_line_headliner: bool = False
    force_refresh: bool = False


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

    app.add_middleware(GZipMiddleware, minimum_size=1024)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def static_cache_headers(request, call_next):
        response = await call_next(request)
        path = request.url.path
        if path.startswith("/assets/"):
            response.headers.setdefault("Cache-Control", "public, max-age=31536000, immutable")
        elif path == "/" or path.endswith(".html"):
            response.headers.setdefault("Cache-Control", "no-cache")
        return response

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
        statuses = await state.router.get_provider_statuses()
        return {
            "app": APP_NAME,
            "version": __version__,
            "config": state.config.model_dump(mode="json"),
            "secrets_status": state.secrets.status_summary(),
            "providers": [s.model_dump(mode="json") for s in statuses],
            "failover_history": [f.model_dump(mode="json") for f in state.router.recent_failovers],
            "player_profile": state.current_profile.model_dump(mode="json") if state.current_profile else None,
            "draft_state": state.current_draft.model_dump(mode="json"),
            "live_game": state.current_live_game.model_dump(mode="json"),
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

        merged = state.config.model_dump(mode="json")
        for section in ("riot", "opgg", "lcu", "llm", "notifications", "updates"):
            patch = getattr(req, section)
            if isinstance(patch, dict):
                if section == "llm" and "providers" in patch and isinstance(patch["providers"], dict):
                    merged_providers = dict(merged["llm"]["providers"])
                    for pid, pval in patch["providers"].items():
                        if pid in merged_providers and isinstance(pval, dict):
                            merged_providers[pid] = {**merged_providers[pid], **pval}
                    patch = {**patch, "providers": merged_providers}
                merged[section] = {**merged[section], **patch}

        state.config = AppConfig.model_validate(merged)
        state.config.riot.region = state.config.riot.resolved_region()
        state.updater.config = state.config.updates
        if state.start_lcu and state.config.updates.enabled:
            state.updater.start_background_loop(initial_delay_seconds=1.0)

        saved_secrets: dict[str, str] = {}
        if req.secrets:
            for env_key in ("RIOT_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY"):
                if env_key in req.secrets and req.secrets[env_key] is not None:
                    val = req.secrets[env_key].strip()
                    state.secrets.set_runtime(env_key, val)
                    if val:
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
        if "GEMINI_API_KEY" in saved_secrets:
            state.router.reset_exhaustion("gemini_api")
            state.router.reset_exhaustion("antigravity_sdk")
        new_openai = state.config.llm.providers.get("openai_compatible")
        new_openai_sig = (new_openai.base_url, new_openai.model) if new_openai else ("", "")
        if "OPENAI_API_KEY" in saved_secrets or new_openai_sig != prev_openai_sig:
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
    async def reset_providers() -> dict[str, Any]:
        state.router.reset_exhaustion()
        statuses = await state.router.get_provider_statuses()
        await state.ws_manager.broadcast(
            "provider_status", [s.model_dump(mode="json") for s in statuses]
        )
        return {"providers": [s.model_dump(mode="json") for s in statuses]}

    @app.post("/api/player/sync")
    async def sync_player(req: RiotSyncRequest) -> dict[str, Any]:
        game_name = req.game_name or state.config.riot.game_name
        tag_line = req.tag_line or state.config.riot.tag_line
        platform_id = req.platform or state.config.riot.platform
        role = req.preferred_role or state.config.riot.preferred_role

        state.config.riot.game_name = game_name
        state.config.riot.tag_line = tag_line
        state.config.riot.platform = platform_id.lower()
        state.config.riot.region = state.config.riot.resolved_region()
        if role.upper() in {"TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"}:
            state.config.riot.preferred_role = role.upper()  # type: ignore[assignment]

        try:
            profile = await state.riot.get_player_profile(
                game_name=game_name,
                tag_line=tag_line,
                platform=platform_id,
                preferred_role=role,
                match_count=state.config.riot.match_history_count,
                force_refresh=req.force_refresh,
            )
        except RiotApiError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        state.current_profile = profile
        await state.ws_manager.broadcast("player_profile", profile.model_dump(mode="json"))
        return profile.model_dump(mode="json")

    @app.get("/api/draft/state")
    async def get_draft_state() -> dict[str, Any]:
        return state.current_draft.model_dump(mode="json")

    @app.post("/api/draft/live")
    async def return_to_live_sync() -> dict[str, Any]:
        """Exit Simulator practice mode and immediately resync with the actual League Client."""
        state._cancel_background_llm()
        live_state = await state.lcu_watcher.poll_once(emit=False)
        state.lcu_watcher._last_fingerprint = live_state.draft_fingerprint
        state.current_draft = live_state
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
        await state.ws_manager.broadcast("draft_state", live_state.model_dump(mode="json"))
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
        rec = await state.push_instant_then_background_llm(
            turn_override=req.turn_type if req else None,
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
            await state.ws_manager.broadcast(
                "player_profile", state.current_profile.model_dump(mode="json")
            )
        in_active_turn = (
            (draft.source == "simulator" and draft.is_my_turn)
            or (draft.gameflow_phase == "ChampSelect" and draft.is_my_turn)
        )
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
            stats = await state.opgg.get_aram_meta(
                mayhem=is_mayhem,
                extra_champions=extra_pool,
                force_refresh=force_refresh,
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
            await state.ws_manager.broadcast(
                "player_profile", state.current_profile.model_dump(mode="json")
            )

        await state._handle_draft_update(draft, auto_push=(req.auto_recommend and draft.is_my_turn))
        return {
            "draft_state": state.current_draft.model_dump(mode="json"),
            "latest_recommendation": state.latest_recommendation.model_dump(mode="json")
            if state.latest_recommendation
            else None,
        }

    @app.post("/api/simulator/step")
    async def step_simulator(direction: str = "next") -> dict[str, Any]:
        draft = (
            state.simulator.prev_step()
            if direction == "prev"
            else state.simulator.next_step()
        )
        await state._handle_draft_update(draft, auto_push=draft.is_my_turn)
        return {
            "draft_state": state.current_draft.model_dump(mode="json"),
            "latest_recommendation": state.latest_recommendation.model_dump(mode="json")
            if state.latest_recommendation
            else None,
        }

    @app.get("/api/champions")
    async def list_champions(role: str | None = None) -> dict[str, Any]:
        champs = (
            state.ddragon.list_by_role(role)
            if role
            else state.ddragon.list_all()
        )
        return {
            "patch": state.ddragon.patch,
            "champions": [state.ddragon.serialize_champion(c) for c in champs],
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
        evaluation = evaluate_augment_offer(
            champion_name=info.name,
            catalog=catalog,
            offered=req.offered,
            data_source=data_source,
            rarity=req.rarity,
            refreshes_available=req.refreshes_available,
            already_seen=req.already_seen,
            command_line_headliner=req.command_line_headliner,
        )
        return evaluation.model_dump(mode="json")

    @app.get("/api/compliance/report")
    async def compliance_report() -> dict[str, Any]:
        return run_compliance_audit().to_dict()

    @app.websocket("/ws/draft")
    async def draft_ws(websocket: WebSocket) -> None:
        await state.ws_manager.connect(websocket)
        try:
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
            if state.current_live_game.in_game:
                await websocket.send_json(
                    {"type": "live_game_state", "payload": state.current_live_game.model_dump(mode="json")}
                )
            if state.latest_recommendation:
                await websocket.send_json(
                    {
                        "type": "recommendation_pushed",
                        "payload": state.latest_recommendation.model_dump(mode="json"),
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


app = create_app()
