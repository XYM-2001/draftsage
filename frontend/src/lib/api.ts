import type {
  AppConfig,
  BootstrapPayload,
  ComplianceAuditReport,
  DraftRecommendationResponse,
  DraftState,
  PlayerProfile,
  ProviderHealth,
} from "../types/draft";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json", ...(init?.headers || {}) },
    ...init,
  });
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
  bootstrap: () => request<BootstrapPayload>("/api/bootstrap"),

  recommend: (turn_type?: "ban" | "pick") =>
    request<DraftRecommendationResponse>("/api/draft/recommend", {
      method: "POST",
      body: JSON.stringify(turn_type ? { turn_type } : {}),
    }),

  selectScenario: (scenario_id: string, step_index = 0, auto_recommend = true) =>
    request<{ draft_state: DraftState; latest_recommendation: DraftRecommendationResponse | null }>(
      "/api/simulator/select",
      {
        method: "POST",
        body: JSON.stringify({ scenario_id, step_index, auto_recommend }),
      }
    ),

  stepSimulator: (direction: "next" | "prev" = "next") =>
    request<{ draft_state: DraftState; latest_recommendation: DraftRecommendationResponse | null }>(
      `/api/simulator/step?direction=${direction}`,
      { method: "POST" }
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
  }) =>
    request<{
      config: AppConfig;
      secrets_status: BootstrapPayload["secrets_status"];
      providers: ProviderHealth[];
    }>("/api/config", {
      method: "PUT",
      body: JSON.stringify(payload),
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
    }),

  getComplianceReport: () => request<ComplianceAuditReport>("/api/compliance/report"),
};

export function playTurnChime(kind: "ban" | "pick") {
  try {
    const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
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
  } catch {
    // Audio playback blocked before user gesture; fail silently
  }
}

export function buildWsUrl(): string {
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${window.location.host}/ws/draft`;
}
