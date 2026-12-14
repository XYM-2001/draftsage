import type {
  AppConfig,
  BootstrapPayload,
  ChampionCatalogItem,
  ComplianceAuditReport,
  DraftRecommendationResponse,
  DraftState,
  OpggMetaResponse,
  PlayerProfile,
  ProviderHealth,
  RoleName,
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
      if (body?.detail) detail = body.detail;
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
        timeoutMs: 90_000,
      }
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
      {
        method: "POST",
        body: JSON.stringify(payload),
        timeoutMs: 90_000,
      }
    ),

  editBoardBan: (payload: {
    team: "my" | "their";
    champion_name: string;
    action?: "add" | "remove";
    auto_recommend?: boolean;
  }) =>
    request<{ draft_state: DraftState; latest_recommendation: DraftRecommendationResponse | null }>(
      "/api/draft/board/ban",
      {
        method: "POST",
        body: JSON.stringify(payload),
        timeoutMs: 90_000,
      }
    ),

  getOpggMeta: (role?: string, force_refresh = false) => {
    const params = new URLSearchParams();
    if (role) params.set("role", role);
    if (force_refresh) params.set("force_refresh", "true");
    const qs = params.toString();
    return request<OpggMetaResponse>(`/api/opgg/meta${qs ? `?${qs}` : ""}`, { timeoutMs: 25_000 });
  },

  getChampions: () => request<{ patch: string; champions: ChampionCatalogItem[] }>("/api/champions"),

  selectScenario: (scenario_id: string, step_index = 0, auto_recommend = true) =>
    request<{ draft_state: DraftState; latest_recommendation: DraftRecommendationResponse | null }>(
      "/api/simulator/select",
      {
        method: "POST",
        body: JSON.stringify({ scenario_id, step_index, auto_recommend }),
        timeoutMs: 90_000,
      }
    ),

  stepSimulator: (direction: "next" | "prev" = "next") =>
    request<{ draft_state: DraftState; latest_recommendation: DraftRecommendationResponse | null }>(
      `/api/simulator/step?direction=${direction}`,
      { method: "POST", timeoutMs: 90_000 }
    ),

  simulateExhaustion: (exhausted: boolean) =>
    request<{ simulate_antigravity_exhausted: boolean; providers: ProviderHealth[] }>(
      "/api/providers/simulate-exhaustion",
      {
        method: "POST",
        body: JSON.stringify({ exhausted }),
      }
    ),

  resetProviders: () =>
    request<{ providers: ProviderHealth[] }>("/api/providers/reset", { method: "POST" }),

  updateConfig: (payload: {
    riot?: Partial<AppConfig["riot"]>;
    opgg?: Partial<AppConfig["opgg"]>;
    lcu?: Partial<AppConfig["lcu"]>;
    llm?: Partial<AppConfig["llm"]>;
    notifications?: Partial<AppConfig["notifications"]>;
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

export function sendDesktopTurnNotification(rec: DraftRecommendationResponse) {
  try {
    if (typeof Notification === "undefined" || Notification.permission !== "granted") return;
    const topNames = rec.recommendations
      .slice(0, 3)
      .map((r) => `${r.champion_name} (${r.meta_win_rate.toFixed(1)}%)`)
      .join(" · ");
    const title =
      rec.turn_type === "ban"
        ? `DraftSage — Your Turn to Ban (${rec.role})`
        : `DraftSage — Your Turn to Pick (${rec.role})`;
    new Notification(title, {
      body: topNames || rec.strategic_summary,
      silent: false,
    });
  } catch {
    // Desktop notifications unsupported in this context
  }
}

export function buildWsUrl(): string {
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${window.location.host}/ws/draft`;
}
