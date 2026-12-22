import type {
  AppConfig,
  BootstrapPayload,
  ChampionCatalogItem,
  ComplianceAuditReport,
  DraftRecommendationResponse,
  DraftState,
  LiveGameState,
  MayhemAugmentEvaluation,
  MayhemAugmentsCatalogResponse,
  MayhemOverlayActionPayload,
  MayhemOverlayState,
  OpggMetaResponse,
  PlayerProfile,
  ProviderHealth,
  RoleName,
  SimulatorScenariosResponse,
  UpdateStatus,
} from "../types/draft";

async function request<T>(
  path: string,
  init?: RequestInit & { timeoutMs?: number }
): Promise<T> {
  const { timeoutMs = 20_000, ...fetchInit } = init || {};
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);

  let res: Response;
  try {
    res = await fetch(path, {
      headers: { "Content-Type": "application/json", ...(fetchInit.headers || {}) },
      ...fetchInit,
      signal: controller.signal,
    });
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") {
      throw new Error(`Request to ${path} timed out after ${Math.round(timeoutMs / 1000)}s.`);
    }
    throw err;
  } finally {
    window.clearTimeout(timer);
  }

  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const body = await res.json();
      if (typeof body?.detail === "string" && body.detail.trim()) {
        detail = body.detail;
      } else if (Array.isArray(body?.detail)) {
        const joined = body.detail
          .map((d: unknown) => {
            if (typeof d === "string") return d;
            if (
              d &&
              typeof d === "object" &&
              "msg" in d &&
              typeof (d as { msg?: unknown }).msg === "string"
            ) {
              return (d as { msg: string }).msg;
            }
            return JSON.stringify(d);
          })
          .filter(Boolean)
          .join("; ");
        if (joined) detail = joined;
      } else if (body?.detail && typeof body.detail === "object") {
        detail = JSON.stringify(body.detail);
      }
    } catch {
      // ignore non-json error body
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export const api = {
  bootstrap: () => request<BootstrapPayload>("/api/bootstrap", { timeoutMs: 25_000 }),

  returnToLive: () =>
    request<{ draft_state: DraftState; latest_recommendation: DraftRecommendationResponse | null }>(
      "/api/draft/live",
      { method: "POST", timeoutMs: 90_000 }
    ),

  recommend: (turn_type?: "ban" | "pick") =>
    request<DraftRecommendationResponse>("/api/draft/recommend", {
      method: "POST",
      body: JSON.stringify(turn_type ? { turn_type } : {}),
      timeoutMs: 90_000,
    }),

  switchRole: (role: RoleName, auto_recommend = true) =>
    request<{ draft_state: DraftState; latest_recommendation: DraftRecommendationResponse | null }>(
      "/api/draft/role",
      {
        method: "POST",
        body: JSON.stringify({ role, auto_recommend }),
        timeoutMs: 30_000,
      }
    ),

  getOpggMeta: (role?: string, force_refresh = false, gameMode?: string) => {
    const params = new URLSearchParams();
    if (role) params.set("role", role);
    if (force_refresh) params.set("force_refresh", "true");
    if (gameMode) params.set("game_mode", gameMode);
    const qs = params.toString();
    return request<OpggMetaResponse>(`/api/opgg/meta${qs ? `?${qs}` : ""}`, { timeoutMs: 25_000 });
  },

  getChampions: () => request<{ patch: string; champions: ChampionCatalogItem[] }>("/api/champions"),

  listSimulatorScenarios: () =>
    request<SimulatorScenariosResponse>("/api/simulator/scenarios", { timeoutMs: 10_000 }),

  selectSimulatorScenario: (scenario_id: string, step_index = 0, auto_recommend = true) =>
    request<{ draft_state: DraftState; latest_recommendation: DraftRecommendationResponse | null }>(
      "/api/simulator/select",
      {
        method: "POST",
        body: JSON.stringify({ scenario_id, step_index, auto_recommend }),
        timeoutMs: 30_000,
      }
    ),

  stepSimulator: (direction: "prev" | "next") =>
    request<{ draft_state: DraftState; latest_recommendation: DraftRecommendationResponse | null }>(
      `/api/simulator/step?direction=${encodeURIComponent(direction)}`,
      { method: "POST", timeoutMs: 30_000 }
    ),

  editBoardSlot: (payload: {
    team: "my" | "their";
    cell_id: number;
    champion_name: string;
    as_hover?: boolean;
    auto_recommend?: boolean;
  }) =>
    request<{ draft_state: DraftState; latest_recommendation: DraftRecommendationResponse | null }>(
      "/api/draft/board/slot",
      { method: "POST", body: JSON.stringify(payload), timeoutMs: 30_000 }
    ),

  editBoardBan: (payload: {
    team: "my" | "their";
    champion_name: string;
    action: "add" | "remove";
    auto_recommend?: boolean;
  }) =>
    request<{ draft_state: DraftState; latest_recommendation: DraftRecommendationResponse | null }>(
      "/api/draft/board/ban",
      { method: "POST", body: JSON.stringify(payload), timeoutMs: 30_000 }
    ),

  editBoardBench: (payload: {
    champion_name: string;
    action: "add" | "remove" | "swap_self";
    auto_recommend?: boolean;
  }) =>
    request<{ draft_state: DraftState; latest_recommendation: DraftRecommendationResponse | null }>(
      "/api/draft/board/bench",
      { method: "POST", body: JSON.stringify(payload), timeoutMs: 30_000 }
    ),

  resetProviders: () =>
    request<{ providers: ProviderHealth[] }>("/api/providers/reset", { method: "POST" }),

  updateConfig: (payload: {
    riot?: Partial<AppConfig["riot"]>;
    opgg?: Partial<AppConfig["opgg"]>;
    lcu?: Partial<AppConfig["lcu"]>;
    llm?: Partial<AppConfig["llm"]>;
    notifications?: Partial<AppConfig["notifications"]>;
    updates?: Partial<NonNullable<AppConfig["updates"]>>;
    overlay?: Partial<NonNullable<AppConfig["overlay"]>>;
    secrets?: Record<string, string>;
    persist?: boolean;
    persist_secrets?: boolean;
  }) =>
    request<{
      config: AppConfig;
      secrets_status: BootstrapPayload["secrets_status"];
      providers: ProviderHealth[];
    }>("/api/config", {
      method: "PUT",
      body: JSON.stringify(payload),
      timeoutMs: 25_000,
    }),

  syncPlayer: (payload: {
    game_name: string;
    tag_line: string;
    platform: string;
    preferred_role: string;
    force_refresh?: boolean;
  }) =>
    request<PlayerProfile>("/api/player/sync", {
      method: "POST",
      body: JSON.stringify(payload),
      timeoutMs: 35_000,
    }),

  getMayhemLiveGame: () =>
    request<{ live_game: LiveGameState; suggested_champion: string }>("/api/mayhem/live-game", {
      timeoutMs: 8_000,
    }),

  getMayhemAugments: (champion: string, rarity = "all", force_refresh = false) => {
    const params = new URLSearchParams({ champion, rarity });
    if (force_refresh) params.set("force_refresh", "true");
    return request<MayhemAugmentsCatalogResponse>(`/api/mayhem/augments?${params.toString()}`, {
      timeoutMs: 15_000,
    });
  },

  evaluateMayhemAugments: (payload: {
    champion_name: string;
    offered: string[];
    rarity?: "auto" | "silver" | "gold" | "prismatic";
    refreshes_available?: boolean[];
    already_seen?: string[];
    command_line_headliner?: boolean;
    force_refresh?: boolean;
    picked_augments?: string[];
    player_level?: number | null;
    game_time_seconds?: number | null;
    items?: string[];
    build_archetype?: string;
    enemy_champions?: string[];
    enemy_tank_count?: number | null;
    enemy_ranged_count?: number | null;
    enemy_assassin_dive_count?: number | null;
    enemy_healer_count?: number | null;
  }) =>
    request<MayhemAugmentEvaluation>("/api/mayhem/evaluate", {
      method: "POST",
      body: JSON.stringify(payload),
      timeoutMs: 10_000,
    }),

  getOverlayState: () => request<MayhemOverlayState>("/api/overlay/state", { timeoutMs: 8_000 }),

  showOverlay: () =>
    request<MayhemOverlayState>("/api/overlay/show", { method: "POST", timeoutMs: 8_000 }),

  hideOverlay: () =>
    request<MayhemOverlayState>("/api/overlay/hide", { method: "POST", timeoutMs: 8_000 }),

  toggleOverlay: () =>
    request<MayhemOverlayState>("/api/overlay/toggle", { method: "POST", timeoutMs: 8_000 }),

  scanOverlayScreen: () =>
    request<MayhemOverlayState>("/api/overlay/scan", { method: "POST", timeoutMs: 12_000 }),

  overlayAction: (payload: MayhemOverlayActionPayload) =>
    request<MayhemOverlayState>("/api/overlay/action", {
      method: "POST",
      body: JSON.stringify(payload),
      timeoutMs: 10_000,
    }),

  getUpdateStatus: () => request<UpdateStatus>("/api/updates/status", { timeoutMs: 10_000 }),

  checkForUpdates: (force = true, auto_download = false) =>
    request<UpdateStatus>("/api/updates/check", {
      method: "POST",
      body: JSON.stringify({ force, auto_download }),
      timeoutMs: 20_000,
    }),

  installUpdate: () =>
    request<UpdateStatus>("/api/updates/install", {
      method: "POST",
      timeoutMs: 120_000,
    }),

  deferUpdate: () =>
    request<UpdateStatus>("/api/updates/defer", {
      method: "POST",
      timeoutMs: 10_000,
    }),

  getComplianceReport: () => request<ComplianceAuditReport>("/api/compliance/report"),
};

export function playTurnChime(kind: "ban" | "pick") {
  try {
    const AudioCtx =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    if (!AudioCtx) return;
    const ctx = new AudioCtx();
    const now = ctx.currentTime;
    const freqs = kind === "ban" ? [440, 587.33] : [523.25, 659.25, 783.99];

    freqs.forEach((f, idx) => {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = "triangle";
      osc.frequency.setValueAtTime(f, now + idx * 0.09);
      gain.gain.setValueAtTime(0.0001, now + idx * 0.09);
      gain.gain.exponentialRampToValueAtTime(0.08, now + idx * 0.09 + 0.02);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + idx * 0.09 + 0.24);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start(now + idx * 0.09);
      osc.stop(now + idx * 0.09 + 0.25);
    });
    window.setTimeout(() => {
      void ctx.close().catch(() => {});
    }, 650);
  } catch {
    // Audio playback blocked before user gesture
  }
}

export function playAiReadyChime() {
  try {
    const AudioCtx =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    if (!AudioCtx) return;
    const ctx = new AudioCtx();
    const now = ctx.currentTime;
    // Distinct crystalline ascending E5 -> B5 -> E6 bell chime so AI push is unmistakable by ear
    const freqs = [659.25, 987.77, 1318.51];

    freqs.forEach((f, idx) => {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = "sine";
      osc.frequency.setValueAtTime(f, now + idx * 0.08);
      gain.gain.setValueAtTime(0.0001, now + idx * 0.08);
      gain.gain.exponentialRampToValueAtTime(0.09, now + idx * 0.08 + 0.015);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + idx * 0.08 + 0.3);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start(now + idx * 0.08);
      osc.stop(now + idx * 0.08 + 0.32);
    });
    window.setTimeout(() => {
      void ctx.close().catch(() => {});
    }, 750);
  } catch {
    // Audio playback blocked before user gesture
  }
}

export function sendDesktopTurnNotification(rec: DraftRecommendationResponse) {
  try {
    if (typeof Notification === "undefined" || Notification.permission !== "granted") return;
    const topNames = rec.recommendations
      .slice(0, 3)
      .map((r) => `${r.champion_name} (${r.meta_win_rate.toFixed(1)}%)`)
      .join(" · ");
    const prefix = rec.is_preliminary ? "DraftSage Instant" : "DraftSage";
    const isAram = rec.game_mode === "aram" || rec.game_mode === "aram_mayhem";
    const modeLabel = rec.game_mode === "aram_mayhem" ? "ARAM: Mayhem" : "ARAM";
    const title = isAram
      ? `${prefix} — ${modeLabel} Pool Ready`
      : rec.turn_type === "ban"
      ? `${prefix} — Your Turn to Ban (${rec.role})`
      : `${prefix} — Your Turn to Pick (${rec.role})`;
    new Notification(title, {
      body: topNames || rec.strategic_summary,
      tag: "draftsage-turn",
      silent: false,
    });
  } catch {
    // Desktop notifications unsupported in this context
  }
}

export function formatProviderLabel(providerId: string): string {
  switch (providerId) {
    case "antigravity_cli":
      return "Antigravity CLI";
    case "antigravity_sdk":
      return "Antigravity SDK";
    case "gemini_api":
      return "Gemini API";
    case "openai_compatible":
      return "OpenAI-Compatible";
    case "instant_opgg_engine":
      return "Instant OP.GG Engine";
    case "statistical_fallback":
      return "Statistical Engine";
    default:
      return providerId;
  }
}

export function sendDesktopAiReadyNotification(rec: DraftRecommendationResponse) {
  try {
    if (typeof Notification === "undefined" || Notification.permission !== "granted") return;
    const topNames = rec.recommendations
      .slice(0, 3)
      .map((r) => `${r.champion_name} (${r.meta_win_rate.toFixed(1)}%)`)
      .join(" · ");
    const providerLabel = formatProviderLabel(rec.provider_used);
    const isAram = rec.game_mode === "aram" || rec.game_mode === "aram_mayhem";
    const modeLabel = rec.game_mode === "aram_mayhem" ? "ARAM: Mayhem" : "ARAM";
    const actionLabel = rec.turn_type === "ban" ? "Bans" : "Picks";
    const title = isAram
      ? `DraftSage AI Agent Ready — ${modeLabel}`
      : `DraftSage AI Agent Ready — ${actionLabel} (${rec.role})`;
    new Notification(title, {
      body: `${topNames || rec.strategic_summary} · via ${providerLabel}`,
      tag: "draftsage-ai-ready",
      silent: false,
    });
  } catch {
    // Desktop notifications unsupported in this context
  }
}

export function buildWsUrl(channel?: "all" | "overlay"): string {
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  const qs = channel === "overlay" ? "?channel=overlay" : "";
  return `${proto}//${window.location.host}/ws/draft${qs}`;
}
