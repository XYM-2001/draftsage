import {
  AlertTriangle,
  ChevronRight,
  Cpu,
  RefreshCw,
  Settings,
  ShieldCheck,
  Sparkles,
  Volume2,
  VolumeX,
  Zap,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ChampionPortrait } from "./components/ChampionPortrait";
import { ComplianceModal } from "./components/ComplianceModal";
import { SettingsDrawer } from "./components/SettingsDrawer";
import { TeamRail } from "./components/TeamRail";
import { api, buildWsUrl, playTurnChime } from "./lib/api";
import type {
  AppConfig,
  BootstrapPayload,
  ComplianceAuditReport,
  DraftRecommendationResponse,
  DraftState,
  FailoverEvent,
  PlayerProfile,
  ProviderHealth,
  RoleName,
  SimulatorScenario,
} from "./types/draft";

const RIOT_FALLBACK_DISCLAIMER =
  "DraftSage isn't endorsed by Riot Games and doesn't reflect the views or opinions of Riot Games or anyone officially involved in producing or managing Riot Games properties. Riot Games, and all associated properties are trademarks or registered trademarks of Riot Games, Inc.";

function formatMastery(points: number): string {
  if (points >= 1_000_000) return `${(points / 1_000_000).toFixed(1)}M`;
  if (points >= 1_000) return `${Math.round(points / 1_000)}k`;
  return String(points);
}

function formatTokens(tokens: number): string {
  if (tokens >= 1_000_000) return `${(tokens / 1_000_000).toFixed(1)}M`;
  if (tokens >= 1_000) return `${Math.round(tokens / 1_000)}k`;
  return String(tokens);
}

export default function App() {
  const [config, setConfig] = useState<AppConfig | null>(null);
  const [secretsStatus, setSecretsStatus] = useState<BootstrapPayload["secrets_status"]>({
    riot_api_key_configured: false,
    gemini_api_key_configured: false,
    openai_api_key_configured: false,
  });
  const [providers, setProviders] = useState<ProviderHealth[]>([]);
  const [profile, setProfile] = useState<PlayerProfile | null>(null);
  const [draft, setDraft] = useState<DraftState | null>(null);
  const [recommendation, setRecommendation] = useState<DraftRecommendationResponse | null>(null);
  const [scenarios, setScenarios] = useState<SimulatorScenario[]>([]);
  const [activeScenario, setActiveScenario] = useState("mid_ranked_draft");
  const [legalDisclaimer, setLegalDisclaimer] = useState(RIOT_FALLBACK_DISCLAIMER);

  const [wsConnected, setWsConnected] = useState(false);
  const [loadingRec, setLoadingRec] = useState(false);
  const [failoverAlert, setFailoverAlert] = useState<FailoverEvent | null>(null);
  const [soundEnabled, setSoundEnabled] = useState(true);
  const [errorMsg, setErrorMsg] = useState<string>("");

  const [settingsOpen, setSettingsOpen] = useState(false);
  const [complianceOpen, setComplianceOpen] = useState(false);
  const [complianceReport, setComplianceReport] = useState<ComplianceAuditReport | null>(null);
  const [loadingCompliance, setLoadingCompliance] = useState(false);

  const soundRef = useRef(soundEnabled);
  soundRef.current = soundEnabled;

  // Bootstrap initial state & trigger first recommendation automatically if it's our turn
  useEffect(() => {
    let mounted = true;
    (async () => {
      try {
        const data = await api.bootstrap();
        if (!mounted) return;
        setConfig(data.config);
        setSecretsStatus(data.secrets_status);
        setProviders(data.providers);
        setProfile(data.player_profile);
        setDraft(data.draft_state);
        setScenarios(data.simulator_scenarios);
        setSoundEnabled(data.config.notifications.sound_alerts);
        if (data.legal_disclaimer) setLegalDisclaimer(data.legal_disclaimer);

        if (data.latest_recommendation) {
          setRecommendation(data.latest_recommendation);
        } else if (data.draft_state.is_my_turn) {
          setLoadingRec(true);
          try {
            const rec = await api.recommend();
            if (mounted) setRecommendation(rec);
          } finally {
            if (mounted) setLoadingRec(false);
          }
        }
      } catch (err) {
        if (mounted) setErrorMsg(err instanceof Error ? err.message : "Unable to connect to DraftSage backend.");
      }
    })();
    return () => {
      mounted = false;
    };
  }, []);

  // Live WebSocket subscription for instant auto-push recommendations & failover banners
  useEffect(() => {
    let ws: WebSocket | null = null;
    let reconnectTimer: number | null = null;
    let disposed = false;

    const connect = () => {
      if (disposed) return;
      ws = new WebSocket(buildWsUrl());
      ws.onopen = () => setWsConnected(true);
      ws.onclose = () => {
        setWsConnected(false);
        if (!disposed) {
          reconnectTimer = window.setTimeout(connect, 2000);
        }
      };
      ws.onmessage = (event) => {
        try {
          const msg = JSON.parse(event.data);
          switch (msg.type) {
            case "draft_state":
              setDraft(msg.payload as DraftState);
              break;
            case "recommendation_loading":
              setLoadingRec(true);
              break;
            case "recommendation_pushed": {
              const rec = msg.payload as DraftRecommendationResponse;
              setRecommendation(rec);
              setLoadingRec(false);
              if (rec.auto_pushed && soundRef.current) {
                playTurnChime(rec.turn_type);
              }
              break;
            }
            case "provider_failover": {
              const evt = msg.payload as FailoverEvent;
              if (
                evt.reason === "quota_exhausted" ||
                evt.reason === "soft_budget_exceeded" ||
                evt.reason === "simulated_quota_exhausted"
              ) {
                setFailoverAlert(evt);
              }
              break;
            }
            case "provider_status":
              setProviders(msg.payload as ProviderHealth[]);
              break;
            case "player_profile":
              setProfile(msg.payload as PlayerProfile);
              break;
          }
        } catch {
          // ignore malformed event
        }
      };
    };

    connect();
    return () => {
      disposed = true;
      if (reconnectTimer) window.clearTimeout(reconnectTimer);
      ws?.close();
    };
  }, []);

  const handleRefreshAdvice = useCallback(async (turnOverride?: "ban" | "pick") => {
    setLoadingRec(true);
    setErrorMsg("");
    try {
      const rec = await api.recommend(turnOverride);
      setRecommendation(rec);
      const boot = await api.bootstrap();
      setProviders(boot.providers);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to generate recommendations.");
    } finally {
      setLoadingRec(false);
    }
  }, []);

  const handleScenarioChange = async (scenarioId: string) => {
    setActiveScenario(scenarioId);
    setLoadingRec(true);
    try {
      const res = await api.selectScenario(scenarioId, 0, true);
      setDraft(res.draft_state);
      if (res.latest_recommendation) setRecommendation(res.latest_recommendation);
    } finally {
      setLoadingRec(false);
    }
  };

  const handleNextTurn = async () => {
    setLoadingRec(true);
    try {
      const res = await api.stepSimulator("next");
      setDraft(res.draft_state);
      if (res.latest_recommendation) setRecommendation(res.latest_recommendation);
    } finally {
      setLoadingRec(false);
    }
  };

  const handleToggleSimulatedFailover = async () => {
    if (!config) return;
    const nextVal = !config.llm.simulate_antigravity_exhausted;
    const res = await api.simulateExhaustion(nextVal);
    setConfig((prev) =>
      prev ? { ...prev, llm: { ...prev.llm, simulate_antigravity_exhausted: res.simulate_antigravity_exhausted } } : prev
    );
    setProviders(res.providers);
    if (nextVal) {
      await handleRefreshAdvice();
    } else {
      setFailoverAlert(null);
    }
  };

  const openCompliance = async () => {
    setComplianceOpen(true);
    setLoadingCompliance(true);
    try {
      const report = await api.getComplianceReport();
      setComplianceReport(report);
    } finally {
      setLoadingCompliance(false);
    }
  };

  const handleSaveConfig = async (patch: Parameters<typeof api.updateConfig>[0]) => {
    const res = await api.updateConfig(patch);
    setConfig(res.config);
    setSecretsStatus(res.secrets_status);
    setProviders(res.providers);
    setSoundEnabled(res.config.notifications.sound_alerts);
  };

  const handleSyncRiot = async (gameName: string, tagLine: string, platform: string, role: RoleName) => {
    const synced = await api.syncPlayer({
      game_name: gameName,
      tag_line: tagLine,
      platform,
      preferred_role: role,
      force_refresh: true,
    });
    setProfile(synced);
  };

  const handleResetProviders = async () => {
    const res = await api.resetProviders();
    setProviders(res.providers);
    setFailoverAlert(null);
    setConfig((prev) =>
      prev ? { ...prev, llm: { ...prev.llm, simulate_antigravity_exhausted: false } } : prev
    );
  };

  const activeProvider = useMemo(
    () =>
      providers.find((p) => p.provider_id === recommendation?.provider_used) ||
      providers.find((p) => p.status === "active") ||
      providers.find((p) => p.status === "ready"),
    [providers, recommendation]
  );

  const turnBannerClass = draft?.is_my_turn
    ? draft.turn_action_type === "ban"
      ? "panel turn-banner turn-banner--ban"
      : "panel turn-banner turn-banner--pick"
    : "panel turn-banner";

  const timerPct = draft?.time_left_ms ? Math.min(100, Math.max(8, (draft.time_left_ms / 30000) * 100)) : 0;

  return (
    <div className="app-shell">
      {/* Top Header Bar */}
      <header className="header-bar">
        <div className="brand-group">
          <div className="brand-emblem" aria-hidden="true">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none">
              <path
                d="M12 2L20 6.5V17.5L12 22L4 17.5V6.5L12 2Z"
                stroke="currentColor"
                strokeWidth="1.8"
              />
              <path d="M12 7L16 12L12 17L8 12L12 7Z" fill="currentColor" opacity="0.9" />
            </svg>
          </div>
          <div>
            <h1 className="brand-title">DraftSage</h1>
            <div className="brand-subtitle">AI Tactical Ban &amp; Pick Advisor</div>
          </div>
        </div>

        <div className="header-controls">
          {/* LCU / Simulator Status */}
          <div
            className={`status-chip ${draft?.lcu_connected ? "status-chip--live" : "status-chip--sim"}`}
            title={
              draft?.lcu_connected
                ? "Read-only League Client watcher connected"
                : "League Client not detected locally — interactive Draft Simulator active"
            }
          >
            <span className="status-dot" />
            {draft?.lcu_connected ? "LCU Live (Read-Only)" : "Simulator Mode"}
            {wsConnected ? " · WS" : ""}
          </div>

          {/* Active LLM Provider Pill */}
          <button
            id="provider-status-pill"
            className={`status-chip ${
              config?.llm.simulate_antigravity_exhausted ? "status-chip--failover" : ""
            }`}
            onClick={() => setSettingsOpen(true)}
            title="Configure LLM provider priority and Antigravity -> Gemini API failover"
          >
            <Cpu size={13} />
            <span>{activeProvider?.display_name ?? "LLM Router"}</span>
            {recommendation?.model_used && (
              <span className="mono" style={{ opacity: 0.78 }}>
                · {recommendation.model_used}
              </span>
            )}
          </button>

          {/* Riot Compliance Shield */}
          <button id="open-compliance-btn" className="btn btn--emerald" onClick={openCompliance}>
            <ShieldCheck size={14} /> Riot Compliant
          </button>

          {/* Audio Alert Toggle */}
          <button
            id="toggle-sound-btn"
            className="btn btn--ghost btn--icon"
            onClick={() => setSoundEnabled((s) => !s)}
            title={soundEnabled ? "Mute turn alert chime" : "Enable turn alert chime"}
            aria-label="Toggle audio alerts"
          >
            {soundEnabled ? <Volume2 size={15} /> : <VolumeX size={15} />}
          </button>

          {/* Settings Drawer */}
          <button id="open-settings-btn" className="btn" onClick={() => setSettingsOpen(true)}>
            <Settings size={14} /> Settings
          </button>
        </div>
      </header>

      {/* Main 3-Column Draft War Room */}
      <main className="war-room">
        {/* Left Column: Blue Side (Your Team) */}
        <div className="rail-column">
          {draft && (
            <TeamRail
              side={draft.my_side}
              title={draft.my_side === "blue" ? "Blue Team · Your Side" : "Red Team · Your Side"}
              slots={draft.my_team}
              bans={draft.my_bans}
              comp={draft.team_comp}
              anonymized={draft.anonymized}
            />
          )}
        </div>

        {/* Center Stage: Live Turn Banner + Auto-Pushed Recommendations + Comfort Pool */}
        <div className="center-stage">
          {errorMsg && (
            <div className="failover-banner" style={{ borderColor: "var(--red-border)", background: "var(--red-soft)", color: "#fecaca" }}>
              <div className="failover-banner-content">
                <AlertTriangle size={16} />
                <div>
                  <strong>Connection Notice</strong>
                  <p style={{ color: "#fecaca" }}>{errorMsg}</p>
                </div>
              </div>
            </div>
          )}

          {/* Live Automatic Failover Alert Banner */}
          {failoverAlert && (
            <div id="failover-alert-banner" className="failover-banner" role="status">
              <div className="failover-banner-content">
                <Zap size={16} style={{ flexShrink: 0, marginTop: 2 }} />
                <div>
                  <strong>
                    Automatic LLM Failover: {failoverAlert.from_provider} → {failoverAlert.to_provider}
                  </strong>
                  <p>{failoverAlert.detail}</p>
                </div>
              </div>
              <button
                className="btn btn--ghost"
                style={{ padding: "4px 8px", fontSize: 11.5 }}
                onClick={() => setFailoverAlert(null)}
              >
                Dismiss
              </button>
            </div>
          )}

          {/* Live Turn Status Banner */}
          <section className={turnBannerClass} aria-live="polite">
            <div className="turn-banner-top">
              <div className="turn-headline-group">
                <div className="turn-eyebrow">
                  <span>{draft?.local_role || "MIDDLE"} LANE</span>
                  <span>·</span>
                  <span>{draft?.is_my_turn ? "AUTO-PUSH ARMED" : "SCOUTING OPPONENTS"}</span>
                  {recommendation?.auto_pushed && <span>· PUSHED ON TURN</span>}
                </div>
                <h2 className="turn-headline">
                  {draft?.is_my_turn
                    ? draft.turn_action_type === "ban"
                      ? "Your Turn to Ban — Top Threats & Pool Protectors"
                      : "Your Turn to Pick — Ranked Tactical Options"
                    : "Waiting for Draft Turn — Pre-Analyzing Matchups"}
                </h2>
              </div>

              <div className="turn-actions">
                <button
                  id="analyze-ban-btn"
                  className="btn btn--ghost"
                  onClick={() => handleRefreshAdvice("ban")}
                  disabled={loadingRec}
                >
                  Ban Options
                </button>
                <button
                  id="analyze-pick-btn"
                  className="btn btn--ghost"
                  onClick={() => handleRefreshAdvice("pick")}
                  disabled={loadingRec}
                >
                  Pick Options
                </button>
                <button
                  id="refresh-advice-btn"
                  className="btn btn--primary"
                  onClick={() => handleRefreshAdvice()}
                  disabled={loadingRec}
                >
                  <RefreshCw size={13} /> {loadingRec ? "Analyzing..." : "Analyze Now"}
                </button>
              </div>
            </div>

            {draft?.is_my_turn && (
              <div className="timer-track" title="Phase timer">
                <div
                  className={`timer-fill ${draft.turn_action_type === "ban" ? "timer-fill--ban" : ""}`}
                  style={{ width: `${timerPct}%` }}
                />
              </div>
            )}
          </section>

          {/* Draft Simulator Control Bar (Active when LCU isn't connected locally) */}
          {!draft?.lcu_connected && scenarios.length > 0 && (
            <section className="panel sim-bar" aria-label="Interactive Draft Simulator">
              <div className="sim-bar-left">
                <span className="kpi-label" style={{ whiteSpace: "nowrap" }}>
                  Draft Simulator
                </span>
                <select
                  id="simulator-scenario-select"
                  className="sim-select"
                  value={activeScenario}
                  onChange={(e) => handleScenarioChange(e.target.value)}
                >
                  {scenarios.map((sc) => (
                    <option key={sc.scenario_id} value={sc.scenario_id}>
                      {sc.title}
                    </option>
                  ))}
                </select>
              </div>
              <div className="sim-bar-actions">
                <button
                  id="sim-failover-btn"
                  className={`btn ${config?.llm.simulate_antigravity_exhausted ? "btn--warn" : "btn--ghost"}`}
                  onClick={handleToggleSimulatedFailover}
                  title="Simulate Antigravity token quota exhaustion to test automatic Gemini API failover"
                >
                  <Zap size={13} />
                  {config?.llm.simulate_antigravity_exhausted ? "Restore Antigravity" : "Test Quota Failover"}
                </button>
                <button id="sim-next-turn-btn" className="btn btn--primary" onClick={handleNextTurn} disabled={loadingRec}>
                  Next Turn <ChevronRight size={14} />
                </button>
              </div>
            </section>
          )}

          {/* Multi-Choice Recommendation Deck */}
          <section className="panel" aria-label="AI Draft Recommendations">
            <div className="rec-header-strip">
              <div>
                <h2 className="panel-title" style={{ color: "var(--gold-bright)" }}>
                  <Sparkles size={14} />
                  {recommendation?.turn_type === "ban" ? "Recommended Bans (Choose 1 of 4)" : "Recommended Picks (Choose 1 of 4)"}
                </h2>
                <p className="rec-summary">
                  {recommendation?.strategic_summary ||
                    "Combining your Riot match history, champion mastery, and latest OP.GG matchup data."}
                </p>
              </div>

              {recommendation && (
                <div className="rec-meta-pills">
                  <span className="meta-pill meta-pill--gold">{recommendation.provider_used}</span>
                  <span className="meta-pill">{recommendation.latency_ms}ms</span>
                  {recommendation.usage.total_tokens > 0 && (
                    <span className="meta-pill">{recommendation.usage.total_tokens.toLocaleString()} tok</span>
                  )}
                </div>
              )}
            </div>

            {loadingRec ? (
              <div className="loading-state">
                <div className="spinner" />
                <span>Evaluating personal mastery, OP.GG counters &amp; team comp synergy...</span>
              </div>
            ) : recommendation ? (
              <div className="rec-list">
                {recommendation.recommendations.map((rec) => {
                  const isBan = recommendation.turn_type === "ban";
                  const isComfort = rec.tag.toLowerCase().includes("comfort");
                  const tagCls = isBan
                    ? "archetype-tag archetype-tag--ban"
                    : isComfort
                    ? "archetype-tag archetype-tag--comfort"
                    : "archetype-tag";

                  return (
                    <article
                      key={`${rec.rank}-${rec.champion_name}`}
                      className={`rec-card ${rec.rank === 1 ? "rec-card--top" : ""}`}
                    >
                      <div className="rec-card-top">
                        <div className="rec-identity">
                          <span className={`rec-rank ${rec.rank === 1 ? "rec-rank--1" : ""}`}>#{rec.rank}</span>
                          <ChampionPortrait name={rec.champion_name} iconUrl={rec.icon_url} size="lg" />
                          <div className="rec-name-block">
                            <h3>
                              {rec.champion_name}
                              <span className={tagCls}>{rec.tag}</span>
                            </h3>
                            <div className="slot-meta">
                              {rec.personal_games > 0 ? (
                                <span>
                                  Your Form:{" "}
                                  <strong className="mono" style={{ color: "var(--text-primary)" }}>
                                    {rec.personal_win_rate}% WR
                                  </strong>{" "}
                                  ({rec.personal_games}g)
                                </span>
                              ) : (
                                <span>OP.GG Patch Meta Option</span>
                              )}
                              {rec.mastery_points > 0 && (
                                <>
                                  <span>·</span>
                                  <span className="mono">{formatMastery(rec.mastery_points)} Mastery</span>
                                </>
                              )}
                            </div>
                          </div>
                        </div>

                        <div className="rec-kpis">
                          <div className="kpi-cell">
                            <span className="kpi-label">OP.GG WR</span>
                            <span className="kpi-value">{rec.meta_win_rate.toFixed(1)}%</span>
                          </div>
                          <div className="kpi-cell">
                            <span className="kpi-label">{isBan ? "Threat Δ" : "Matchup Δ"}</span>
                            <span
                              className={`kpi-value ${
                                rec.matchup_delta > 0
                                  ? "kpi-value--pos"
                                  : rec.matchup_delta < 0
                                  ? "kpi-value--neg"
                                  : ""
                              }`}
                            >
                              {rec.matchup_delta > 0 ? `+${rec.matchup_delta.toFixed(1)}%` : `${rec.matchup_delta.toFixed(1)}%`}
                            </span>
                          </div>
                          <div className="kpi-cell">
                            <span className="kpi-label">Fit Score</span>
                            <span className="kpi-value kpi-value--gold">{rec.confidence_score}</span>
                          </div>
                        </div>
                      </div>

                      <p className="rec-rationale">{rec.rationale}</p>

                      <div className="rec-details-grid">
                        <div className="rec-detail-col">
                          <strong>{isBan ? "Threat & Counter Impact" : "Enemy Matchup Read"}</strong>
                          <div>{rec.counter_notes.join(" · ") || "Neutral lane priority"}</div>
                        </div>
                        <div className="rec-detail-col">
                          <strong>{isBan ? "Pool Protection" : "Team Comp Synergy"}</strong>
                          <div>{rec.synergy_notes.join(" · ") || "Balanced squad fit"}</div>
                        </div>
                      </div>

                      {rec.tradeoff && (
                        <div className="rec-tradeoff">
                          <strong>Tradeoff:</strong> {rec.tradeoff}
                        </div>
                      )}
                    </article>
                  );
                })}
              </div>
            ) : (
              <div className="loading-state">
                <span>Click &ldquo;Analyze Now&rdquo; or advance to your turn in the Draft Simulator.</span>
              </div>
            )}
          </section>

          {/* Personal Riot Champion Pool & Mastery Summary */}
          {profile && (
            <section className="panel" aria-label="Your Champion Pool & Mastery">
              <div className="panel-header">
                <h2 className="panel-title">
                  Your Riot Pool · <span className="mono" style={{ textTransform: "none" }}>{profile.riot_id}</span>
                </h2>
                <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                  <span className="meta-pill">
                    Recent {profile.recent_win_rate}% WR ({profile.total_recent_games}g)
                  </span>
                  <span className="meta-pill">{profile.data_source}</span>
                </div>
              </div>
              <div className="pool-body">
                <div className="pool-chips">
                  {profile.recent_champions.slice(0, 6).map((c) => {
                    const m = profile.masteries.find((x) => x.champion_id === c.champion_id);
                    return (
                      <div key={c.champion_id} className="pool-chip">
                        <ChampionPortrait name={c.champion_name} iconUrl={c.icon_url} size="sm" />
                        <div className="pool-chip-text">
                          <div className="pool-chip-name">{c.champion_name}</div>
                          <div className="pool-chip-stats">
                            {c.win_rate}% ({c.games}g) · {m ? formatMastery(m.mastery_points) : `${c.kda} KDA`}
                          </div>
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            </section>
          )}
        </div>

        {/* Right Column: Enemy Team + Live LLM Failover Chain + Data Provenance */}
        <div className="rail-column">
          {draft && (
            <TeamRail
              side={draft.my_side === "blue" ? "red" : "blue"}
              title={draft.my_side === "blue" ? "Red Team · Opponents" : "Blue Team · Opponents"}
              slots={draft.their_team}
              bans={draft.their_bans}
              anonymized={draft.anonymized}
            />
          )}

          {/* Live LLM Failover Chain Panel */}
          <section className="panel" aria-label="LLM Failover Chain">
            <div className="panel-header">
              <h2 className="panel-title">LLM Failover Chain</h2>
              <button
                className="btn btn--ghost"
                style={{ padding: "3px 8px", fontSize: 11 }}
                onClick={() => setSettingsOpen(true)}
              >
                Configure
              </button>
            </div>
            <div className="provider-mini-list">
              {providers
                .filter((p) => p.enabled)
                .map((p, idx) => (
                  <div
                    key={p.provider_id}
                    className={`provider-mini ${
                      p.provider_id === recommendation?.provider_used ? "provider-mini--active" : ""
                    }`}
                  >
                    <div className="provider-mini-top">
                      <span>
                        {idx + 1}. {p.display_name.split(" (")[0]}
                      </span>
                      <span className={`provider-badge provider-badge--${p.status}`}>{p.status}</span>
                    </div>
                    <div className="provider-mini-sub" title={p.reason}>
                      {p.model || p.provider_id}
                      {p.soft_token_budget > 0
                        ? ` · ${formatTokens(p.session_tokens_used)}/${formatTokens(p.soft_token_budget)} tok`
                        : ""}
                    </div>
                  </div>
                ))}
            </div>
          </section>

          {/* Data Sources & Provenance */}
          <section className="panel" aria-label="Data Sources">
            <div className="panel-header">
              <h2 className="panel-title">Live Data Provenance</h2>
            </div>
            <div className="kv-list">
              <div className="kv-row">
                <span className="kv-key">Riot Stats</span>
                <span className="kv-val">{recommendation?.data_sources.riot_profile || profile?.data_source || "ready"}</span>
              </div>
              <div className="kv-row">
                <span className="kv-key">OP.GG MCP</span>
                <span className="kv-val">{recommendation?.data_sources.opgg_stats || "mcp-api.op.gg"}</span>
              </div>
              <div className="kv-row">
                <span className="kv-key">Data Dragon</span>
                <span className="kv-val">Patch {recommendation?.data_sources.ddragon_patch || "latest"}</span>
              </div>
              <div className="kv-row">
                <span className="kv-key">Compliance</span>
                <span className="kv-val" style={{ color: "var(--emerald)" }}>
                  Read-Only · Anon
                </span>
              </div>
            </div>
          </section>
        </div>
      </main>

      {/* Mandatory Riot Games Legal Disclaimer Footer */}
      <footer className="legal-footer">
        <p>{legalDisclaimer}</p>
      </footer>

      {/* Settings Slide-Over Drawer */}
      {settingsOpen && config && (
        <SettingsDrawer
          config={config}
          secretsStatus={secretsStatus}
          providers={providers}
          onClose={() => setSettingsOpen(false)}
          onSaveConfig={handleSaveConfig}
          onSyncRiot={handleSyncRiot}
          onResetProviders={handleResetProviders}
        />
      )}

      {/* Riot Compliance Audit Modal */}
      {complianceOpen && (
        <ComplianceModal
          report={complianceReport}
          loading={loadingCompliance}
          onClose={() => setComplianceOpen(false)}
        />
      )}
    </div>
  );
}
