"""FastAPI + WebSocket backend for DraftSage.

Provides:
- Real-time WebSocket push (`/ws/draft`) when it becomes the user's turn to Ban or Pick
- REST endpoints for Riot ID sync, configurable LLM provider chain, Antigravity->Gemini
  failover testing, interactive Draft Simulator, and live Riot Compliance audit reporting
- Serves compiled React/Vite frontend automatically when `frontend/dist` exists
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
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
    load_config,
    save_config,
)
from draftsage.llm.router import LLMRouter
from draftsage.llm.schemas import DraftRecommendationResponse, FailoverEvent
from draftsage.services.cache import SqliteCache
from draftsage.services.ddragon import DataDragonService
from draftsage.services.draft_simulator import DraftSimulator
from draftsage.services.lcu_watcher import DraftState, LcuWatcher
from draftsage.services.opgg_mcp import OpggMcpClient
from draftsage.services.riot_api import PlayerProfile, RiotApiClient, RiotApiError

logger = logging.getLogger(__name__)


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
        message = {"type": event_type, "payload": payload}
        stale: list[WebSocket] = []
        for ws in list(self._connections):
            try:
                await ws.send_json(message)
            except Exception:
                stale.append(ws)
        for ws in stale:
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
        self.cache = SqliteCache(cache_path or Path(self.config.data_dir) / "cache.db")
        self.ddragon = DataDragonService(cache=self.cache)
        self.riot = RiotApiClient(self.secrets, self.ddragon, cache=self.cache)
        self.opgg = OpggMcpClient(
            mcp_url=self.config.opgg.mcp_url,
            tier=self.config.opgg.tier,
            cache=self.cache,
            cache_ttl_seconds=self.config.opgg.cache_ttl_seconds,
        )
        self.router = LLMRouter(
            config=self.config,
            secrets=self.secrets,
            on_failover=self._handle_failover,
        )
        self.agent = DraftAdvisorAgent(self.ddragon, self.opgg, self.router)
        self.simulator = DraftSimulator(self.ddragon)
        self.lcu_watcher = LcuWatcher(
            ddragon=self.ddragon,
            on_draft_update=self._handle_draft_update,
            lockfile_path=self.config.lcu.lockfile_path,
            poll_interval=self.config.lcu.poll_interval_seconds,
            default_role=self.config.riot.preferred_role,
        )
        self.start_lcu = start_lcu

        self.current_profile: PlayerProfile | None = None
        self.current_draft: DraftState = self.simulator.current_state()
        self.latest_recommendation: DraftRecommendationResponse | None = None
        self._recommend_lock = asyncio.Lock()

    async def startup(self) -> None:
        await self.ddragon.refresh()
        # Rebuild simulator now that Data Dragon catalog is refreshed
        self.simulator = DraftSimulator(self.ddragon)
        self.current_draft = self.simulator.current_state()
        self.current_profile = await self.riot.get_player_profile(
            game_name=self.config.riot.game_name,
            tag_line=self.config.riot.tag_line,
            platform=self.config.riot.platform,
            preferred_role=self.config.riot.preferred_role,
            match_count=self.config.riot.match_history_count,
        )
        if self.start_lcu and self.config.lcu.enabled:
            self.lcu_watcher.start()

    async def shutdown(self) -> None:
        await self.lcu_watcher.stop()

    async def _handle_failover(self, event: FailoverEvent) -> None:
        await self.ws_manager.broadcast("provider_failover", event.model_dump(mode="json"))

    async def _handle_draft_update(self, draft: DraftState, auto_push: bool) -> None:
        self.current_draft = draft
        await self.ws_manager.broadcast("draft_state", draft.model_dump(mode="json"))

        if auto_push and self.config.notifications.auto_push_on_turn:
            await self.trigger_recommendation(auto_pushed=True)

    async def trigger_recommendation(
        self,
        turn_override: str | None = None,
        auto_pushed: bool = False,
    ) -> DraftRecommendationResponse:
        async with self._recommend_lock:
            if not self.current_profile:
                self.current_profile = await self.riot.get_player_profile(
                    game_name=self.config.riot.game_name,
                    tag_line=self.config.riot.tag_line,
                    platform=self.config.riot.platform,
                    preferred_role=self.current_draft.local_role or self.config.riot.preferred_role,
                )

            await self.ws_manager.broadcast(
                "recommendation_loading",
                {
                    "turn_type": turn_override or self.current_draft.turn_action_type or "pick",
                    "role": self.current_draft.local_role,
                    "auto_pushed": auto_pushed,
                },
            )

            rec = await self.agent.recommend(
                draft=self.current_draft,
                profile=self.current_profile,
                turn_override=turn_override,
                auto_pushed=auto_pushed,
            )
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
    secrets: dict[str, str] | None = None
    persist: bool = True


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

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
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
            "ddragon_patch": state.ddragon.patch,
            "legal_disclaimer": RIOT_LEGAL_DISCLAIMER,
        }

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
            "latest_recommendation": state.latest_recommendation.model_dump(mode="json")
            if state.latest_recommendation
            else None,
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
        merged = state.config.model_dump(mode="json")
        for section in ("riot", "opgg", "lcu", "llm", "notifications"):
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

        if req.secrets:
            for env_key in ("RIOT_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY"):
                if env_key in req.secrets and req.secrets[env_key] is not None:
                    state.secrets.set_runtime(env_key, req.secrets[env_key])

        state.opgg.mcp_url = state.config.opgg.mcp_url
        state.opgg.tier = state.config.opgg.tier
        state.router.config = state.config
        state.router.rebuild_providers()

        if req.persist:
            try:
                save_config(state.config)
            except OSError as exc:
                logger.warning("Could not persist config.yaml: %s", exc)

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

    @app.post("/api/draft/recommend")
    async def recommend_now(req: RecommendRequest | None = None) -> dict[str, Any]:
        rec = await state.trigger_recommendation(
            turn_override=req.turn_type if req else None,
            auto_pushed=False,
        )
        return rec.model_dump(mode="json")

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
            state.current_profile = await state.riot.get_player_profile(
                game_name=state.current_profile.game_name,
                tag_line=state.current_profile.tag_line,
                platform=state.current_profile.platform,
                preferred_role=draft.local_role,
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

    @app.get("/api/compliance/report")
    async def compliance_report() -> dict[str, Any]:
        return run_compliance_audit().to_dict()

    @app.websocket("/ws/draft")
    async def draft_ws(websocket: WebSocket) -> None:
        await state.ws_manager.connect(websocket)
        try:
            # Push initial snapshot immediately upon connect
            await websocket.send_json(
                {"type": "draft_state", "payload": state.current_draft.model_dump(mode="json")}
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
        except WebSocketDisconnect:
            state.ws_manager.disconnect(websocket)

    # Serve compiled React/Vite frontend if present (single-command production mode)
    dist_dir = Path(__file__).resolve().parents[3] / "frontend" / "dist"
    if dist_dir.is_dir():
        assets_dir = dist_dir / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/{full_path:path}")
        async def serve_spa(full_path: str):
            candidate = dist_dir / full_path
            if full_path and candidate.is_file():
                return FileResponse(str(candidate))
            return FileResponse(str(dist_dir / "index.html"))

    return app


app = create_app()
