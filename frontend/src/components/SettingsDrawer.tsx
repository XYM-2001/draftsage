import { AlertTriangle, ArrowDown, ArrowUp, CheckCircle2, Download, ExternalLink, RefreshCw, X, Zap } from "lucide-react";
import { useState } from "react";
import type { AppConfig, BootstrapPayload, ProviderHealth, RoleName, UpdateStatus } from "../types/draft";

interface SettingsDrawerProps {
  config: AppConfig;
  secretsStatus: BootstrapPayload["secrets_status"];
  providers: ProviderHealth[];
  updateStatus: UpdateStatus | null;
  onClose: () => void;
  onSaveConfig: (patch: {
    riot?: Partial<AppConfig["riot"]>;
    opgg?: Partial<AppConfig["opgg"]>;
    lcu?: Partial<AppConfig["lcu"]>;
    llm?: Partial<AppConfig["llm"]>;
    notifications?: Partial<AppConfig["notifications"]>;
    updates?: Partial<NonNullable<AppConfig["updates"]>>;
    overlay?: Partial<NonNullable<AppConfig["overlay"]>>;
    secrets?: Record<string, string>;
    persist_secrets?: boolean;
  }) => Promise<void>;
  onSyncRiot: (gameName: string, tagLine: string, platform: string, role: RoleName) => Promise<void>;
  onResetProviders: () => Promise<void>;
  onCheckUpdates: () => Promise<void>;
  onInstallUpdate: () => Promise<void>;
}

const PLATFORMS = ["na1", "euw1", "eun1", "kr", "jp1", "br1", "la1", "la2", "oc1", "sg2", "tw2", "vn2", "tr1"];
const ROLES: RoleName[] = ["TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"];
const GEMINI_MODELS: { id: string; label: string }[] = [
  { id: "gemini-helium", label: "gemini-helium (Fastest · 2x Faster · Recommended Default)" },
  { id: "gemini-4-hydrogen", label: "gemini-4-hydrogen (Fast & Balanced)" },
  { id: "gemini-3.5-flash-lite", label: "gemini-3.5-flash-lite (Sub-second Ultra-Fast · Lowest Cost)" },
  { id: "gemini-4-neon", label: "gemini-4-neon (Higher Reasoning)" },
  { id: "gemini-4-carbon", label: "gemini-4-carbon (Deepest Reasoning · Slower)" },
];
const ANTIGRAVITY_MODELS: { id: string; label: string }[] = [
  { id: "gemini-helium-low", label: "gemini-helium-low (Fastest · Recommended Default)" },
  { id: "gemini-helium-medium", label: "gemini-helium-medium (Fast & Balanced)" },
  { id: "gemini-helium-high", label: "gemini-helium-high (Deeper Reasoning)" },
  { id: "gemini-4-hydrogen-low", label: "gemini-4-hydrogen-low (Legacy Fast)" },
  { id: "gemini-4-hydrogen-medium", label: "gemini-4-hydrogen-medium (Legacy Balanced)" },
  { id: "gemini-4-hydrogen-high", label: "gemini-4-hydrogen-high (Legacy Deep)" },
  { id: "gemini-4-neon-medium", label: "gemini-4-neon-medium (Higher Reasoning)" },
  { id: "gemini-4-carbon-medium", label: "gemini-4-carbon-medium (Deepest Reasoning)" },
];

export function SettingsDrawer({
  config,
  secretsStatus,
  providers,
  updateStatus,
  onClose,
  onSaveConfig,
  onSyncRiot,
  onResetProviders,
  onCheckUpdates,
  onInstallUpdate,
}: SettingsDrawerProps) {
  const [gameName, setGameName] = useState(config.riot.game_name);
  const [tagLine, setTagLine] = useState(config.riot.tag_line);
  const [platform, setPlatform] = useState(config.riot.platform);
  const [role, setRole] = useState<RoleName>(config.riot.preferred_role);

  const [riotApiKey, setRiotApiKey] = useState("");
  const [geminiApiKey, setGeminiApiKey] = useState("");
  const [openaiApiKey, setOpenaiApiKey] = useState("");
  const [persistSecrets, setPersistSecrets] = useState(true);

  const [order, setOrder] = useState<string[]>([...config.llm.provider_order]);
  const [providerConfigs, setProviderConfigs] = useState(() => ({ ...config.llm.providers }));

  const [opggUrl, setOpggUrl] = useState(config.opgg.mcp_url);
  const [opggTier, setOpggTier] = useState(config.opgg.tier);
  const [opggRankingPriority, setOpggRankingPriority] = useState<"win_rate" | "tier">(
    config.opgg.ranking_priority || "win_rate"
  );
  const [opggMinPickRate, setOpggMinPickRate] = useState<number>(config.opgg.min_pick_rate ?? 1.0);
  const [autoPush, setAutoPush] = useState(config.notifications.auto_push_on_turn);
  const [soundAlerts, setSoundAlerts] = useState(config.notifications.sound_alerts);
  const [desktopNotifs, setDesktopNotifs] = useState(config.notifications.browser_notifications);

  const [overlayEnabled, setOverlayEnabled] = useState(config.overlay?.enabled ?? true);
  const [overlayAutoShow, setOverlayAutoShow] = useState(config.overlay?.auto_show_on_augment ?? true);
  const [overlayAutoHide, setOverlayAutoHide] = useState(config.overlay?.auto_hide_after_pick ?? true);
  const [overlayAutoScan, setOverlayAutoScan] = useState(config.overlay?.auto_scan_ocr ?? true);
  const [overlayPosition, setOverlayPosition] = useState<"top" | "bottom" | "top_right">(
    config.overlay?.position ?? "top"
  );
  const [overlayCompact, setOverlayCompact] = useState(config.overlay?.compact_mode ?? false);
  const [overlayOpacity, setOverlayOpacity] = useState<number>(config.overlay?.opacity ?? 0.94);

  const [updatesEnabled, setUpdatesEnabled] = useState(config.updates?.enabled ?? true);
  const [autoInstallUpdates, setAutoInstallUpdates] = useState(config.updates?.auto_install ?? true);
  const [checkingUpdates, setCheckingUpdates] = useState(false);

  const [saving, setSaving] = useState(false);
  const [syncing, setSyncing] = useState(false);
  const [feedback, setFeedback] = useState<string>("");
  const [feedbackTone, setFeedbackTone] = useState<"success" | "error">("success");

  const moveProvider = (index: number, delta: -1 | 1) => {
    const target = index + delta;
    if (target < 0 || target >= order.length) return;
    const next = [...order];
    [next[index], next[target]] = [next[target], next[index]];
    setOrder(next);
  };

  const updateProviderField = (pid: string, field: string, value: unknown) => {
    setProviderConfigs((prev) => ({
      ...prev,
      [pid]: {
        ...prev[pid],
        [field]: value,
      },
    }));
  };

  const applyFastestPreset = () => {
    setProviderConfigs((prev) => {
      const next = { ...prev };
      if (next.antigravity_cli) {
        next.antigravity_cli = {
          ...next.antigravity_cli,
          model: "gemini-helium-low",
          timeout_seconds: 12,
        };
      }
      if (next.gemini_api) {
        next.gemini_api = {
          ...next.gemini_api,
          model: "gemini-helium",
          thinking_level: "minimal",
          timeout_seconds: 10,
        };
      }
      if (next.antigravity_sdk) {
        next.antigravity_sdk = {
          ...next.antigravity_sdk,
          model: "gemini-helium",
          timeout_seconds: 12,
        };
      }
      return next;
    });
    setFeedbackTone("success");
    setFeedback("Fastest LLM preset applied — click Save Configuration to persist.");
  };

  const handleToggleDesktopNotifs = async (checked: boolean) => {
    if (checked && typeof Notification !== "undefined" && Notification.permission === "default") {
      try {
        await Notification.requestPermission();
      } catch {
        // ignore permission failure
      }
    }
    setDesktopNotifs(checked);
  };

  const handleSave = async () => {
    setSaving(true);
    setFeedback("");
    try {
      const secrets: Record<string, string> = {};
      if (riotApiKey.trim()) secrets.RIOT_API_KEY = riotApiKey.trim();
      if (geminiApiKey.trim()) secrets.GEMINI_API_KEY = geminiApiKey.trim();
      if (openaiApiKey.trim()) secrets.OPENAI_API_KEY = openaiApiKey.trim();

      await onSaveConfig({
        riot: { game_name: gameName, tag_line: tagLine, platform, preferred_role: role },
        opgg: {
          mcp_url: opggUrl,
          tier: opggTier,
          ranking_priority: opggRankingPriority,
          min_pick_rate: opggMinPickRate,
        },
        llm: {
          provider_order: order,
          providers: providerConfigs,
          simulate_antigravity_exhausted: false,
        },
        notifications: {
          auto_push_on_turn: autoPush,
          sound_alerts: soundAlerts,
          browser_notifications: desktopNotifs,
        },
        overlay: {
          enabled: overlayEnabled,
          auto_show_on_augment: overlayAutoShow,
          auto_hide_after_pick: overlayAutoHide,
          auto_scan_ocr: overlayAutoScan,
          position: overlayPosition,
          compact_mode: overlayCompact,
          opacity: overlayOpacity,
        },
        updates: {
          enabled: updatesEnabled,
          auto_install: autoInstallUpdates,
        },
        secrets: Object.keys(secrets).length > 0 ? secrets : undefined,
        persist_secrets: persistSecrets,
      });
      setRiotApiKey("");
      setGeminiApiKey("");
      setOpenaiApiKey("");
      setFeedbackTone("success");
      setFeedback(
        persistSecrets && Object.keys(secrets).length > 0
          ? "Configuration and local API keys saved to .env."
          : "Configuration saved."
      );
    } catch (err) {
      setFeedbackTone("error");
      setFeedback(err instanceof Error ? err.message : "Failed to save settings.");
    } finally {
      setSaving(false);
    }
  };

  const handleSync = async () => {
    setSyncing(true);
    setFeedback("");
    try {
      if (riotApiKey.trim()) {
        await onSaveConfig({
          secrets: { RIOT_API_KEY: riotApiKey.trim() },
          persist_secrets: persistSecrets,
        });
        setRiotApiKey("");
      }
      await onSyncRiot(gameName, tagLine, platform, role);
      setFeedbackTone("success");
      setFeedback("Synced Riot match history and champion mastery.");
    } catch (err) {
      setFeedbackTone("error");
      setFeedback(err instanceof Error ? err.message : "Sync failed.");
    } finally {
      setSyncing(false);
    }
  };

  const handleManualUpdateCheck = async () => {
    setCheckingUpdates(true);
    try {
      await onCheckUpdates();
    } finally {
      setCheckingUpdates(false);
    }
  };

  const healthById = Object.fromEntries(providers.map((p) => [p.provider_id, p]));
  const isBusyUpdating =
    checkingUpdates ||
    updateStatus?.state === "checking" ||
    updateStatus?.state === "downloading" ||
    updateStatus?.state === "verifying" ||
    updateStatus?.state === "installing";

  return (
    <div className="backdrop" onClick={onClose} role="dialog" aria-modal="true" aria-label="DraftSage Settings">
      <aside className="drawer" onClick={(e) => e.stopPropagation()}>
        <div className="drawer-header">
          <h2>Configuration &amp; LLM Failover</h2>
          <button id="close-settings-btn" type="button" className="btn btn--ghost btn--icon" onClick={onClose} aria-label="Close settings">
            <X size={16} />
          </button>
        </div>

        <div className="drawer-body">
          {feedback && (
            <div
              className={`status-chip ${feedbackTone === "error" ? "" : "status-chip--live"}`}
              role={feedbackTone === "error" ? "alert" : "status"}
              style={
                feedbackTone === "error"
                  ? {
                      borderRadius: 8,
                      padding: "9px 12px",
                      justifyContent: "flex-start",
                      borderColor: "var(--red-border)",
                      background: "var(--red-soft)",
                      color: "#fecaca",
                    }
                  : { borderRadius: 8, padding: "9px 12px", justifyContent: "flex-start" }
              }
            >
              {feedbackTone === "error" ? <AlertTriangle size={14} /> : <CheckCircle2 size={14} />} {feedback}
            </div>
          )}

          {/* Section 1: Riot Account & API */}
          <div className="form-section">
            <h3>Riot ID &amp; Personal Stats (Official Riot API)</h3>
            <div className="form-grid">
              <div className="field">
                <label htmlFor="riot-game-name">Riot Game Name</label>
                <input
                  id="riot-game-name"
                  value={gameName}
                  onChange={(e) => setGameName(e.target.value)}
                  placeholder="e.g. Faker"
                />
              </div>
              <div className="field">
                <label htmlFor="riot-tag-line">Tag Line (without #)</label>
                <input
                  id="riot-tag-line"
                  value={tagLine}
                  onChange={(e) => setTagLine(e.target.value)}
                  placeholder="e.g. NA1"
                />
              </div>
              <div className="field">
                <label htmlFor="riot-platform">Platform / Shard</label>
                <select id="riot-platform" value={platform} onChange={(e) => setPlatform(e.target.value)}>
                  {PLATFORMS.map((p) => (
                    <option key={p} value={p}>
                      {p.toUpperCase()}
                    </option>
                  ))}
                </select>
              </div>
              <div className="field">
                <label htmlFor="riot-role">Primary Role</label>
                <select id="riot-role" value={role} onChange={(e) => setRole(e.target.value as RoleName)}>
                  {ROLES.map((r) => (
                    <option key={r} value={r}>
                      {r}
                    </option>
                  ))}
                </select>
              </div>
            </div>

            <div className="field">
              <label htmlFor="riot-api-key">
                Riot API Key {secretsStatus.riot_api_key_configured ? "(Saved)" : "(Optional)"}
              </label>
              <input
                id="riot-api-key"
                type="password"
                value={riotApiKey}
                onChange={(e) => setRiotApiKey(e.target.value)}
                placeholder={secretsStatus.riot_api_key_configured ? "•••••••• (leave blank to keep)" : "RGAPI-..."}
              />
              <span className="field-hint">
                Saved only to your private local .env file (never shared). Needed only for personal Match History &amp; Mastery.
              </span>
            </div>

            <label style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 12.5, color: "var(--text-secondary)" }}>
              <input
                type="checkbox"
                checked={persistSecrets}
                onChange={(e) => setPersistSecrets(e.target.checked)}
              />
              Remember entered API keys locally in private <code>.env</code> across restarts
            </label>

            <div>
              <button id="sync-riot-btn" className="btn" onClick={handleSync} disabled={syncing}>
                <RefreshCw size={13} /> {syncing ? "Syncing..." : "Sync Match History & Mastery"}
              </button>
            </div>
          </div>

          {/* Section 2: Configurable LLM Failover Chain */}
          <div className="form-section">
            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8, flexWrap: "wrap" }}>
              <h3>LLM Provider Failover Chain</h3>
              <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                <button
                  id="fastest-preset-btn"
                  type="button"
                  className="btn btn--ghost"
                  style={{ padding: "4px 9px", fontSize: 11.5 }}
                  onClick={applyFastestPreset}
                >
                  <Zap size={12} /> Fastest Preset
                </button>
                <button
                  type="button"
                  className="btn btn--ghost"
                  style={{ padding: "4px 9px", fontSize: 11.5 }}
                  onClick={onResetProviders}
                >
                  Reset Cooldowns
                </button>
              </div>
            </div>
            <p className="comp-note">
              DraftSage executes providers from top to bottom. When Antigravity quota or your soft token budget is
              exhausted, it automatically switches to Gemini API (and finally the zero-token Instant Engine).
            </p>

            <div className="form-grid">
              <div className="field">
                <label htmlFor="gemini-api-key">
                  Gemini API Key {secretsStatus.gemini_api_key_configured ? "(Configured)" : ""}
                </label>
                <input
                  id="gemini-api-key"
                  type="password"
                  value={geminiApiKey}
                  onChange={(e) => setGeminiApiKey(e.target.value)}
                  placeholder={secretsStatus.gemini_api_key_configured ? "••••••••" : "AIza... (aistudio.google.com)"}
                />
              </div>
              <div className="field">
                <label htmlFor="openai-api-key">
                  OpenAI / OpenRouter Key {secretsStatus.openai_api_key_configured ? "(Configured)" : ""}
                </label>
                <input
                  id="openai-api-key"
                  type="password"
                  value={openaiApiKey}
                  onChange={(e) => setOpenaiApiKey(e.target.value)}
                  placeholder="Optional (not needed for Ollama)"
                />
              </div>
            </div>

            {order.map((pid, idx) => {
              const pcfg = providerConfigs[pid];
              const health = healthById[pid];
              if (!pcfg) return null;

              return (
                <div key={pid} className="provider-config-card">
                  <div className="provider-config-head">
                    <label style={{ display: "flex", alignItems: "center", gap: 8, fontWeight: 600, fontSize: 13 }}>
                      <input
                        type="checkbox"
                        checked={pcfg.enabled}
                        onChange={(e) => updateProviderField(pid, "enabled", e.target.checked)}
                      />
                      <span>
                        #{idx + 1} {health?.display_name ?? pid}
                      </span>
                    </label>
                    <div style={{ display: "flex", alignItems: "center", gap: 4 }}>
                      {health && (
                        <span className={`provider-badge provider-badge--${health.status}`}>{health.status}</span>
                      )}
                      <button
                        type="button"
                        className="btn btn--ghost btn--icon"
                        onClick={() => moveProvider(idx, -1)}
                        disabled={idx === 0}
                        title="Move up priority"
                        aria-label={`Move ${health?.display_name ?? pid} up`}
                      >
                        <ArrowUp size={13} />
                      </button>
                      <button
                        type="button"
                        className="btn btn--ghost btn--icon"
                        onClick={() => moveProvider(idx, 1)}
                        disabled={idx === order.length - 1}
                        title="Move down priority"
                        aria-label={`Move ${health?.display_name ?? pid} down`}
                      >
                        <ArrowDown size={13} />
                      </button>
                    </div>
                  </div>

                  {pid !== "statistical_fallback" && (
                    <>
                      <div className="field">
                        <label htmlFor={`provider-model-${pid}`}>Model</label>
                        {pid === "gemini_api" ? (
                          <select
                            id={`provider-model-${pid}`}
                            value={pcfg.model}
                            onChange={(e) => updateProviderField(pid, "model", e.target.value)}
                          >
                            {!GEMINI_MODELS.some((m) => m.id === pcfg.model) && pcfg.model && (
                              <option value={pcfg.model}>{pcfg.model} (Configured)</option>
                            )}
                            {GEMINI_MODELS.map((m) => (
                              <option key={m.id} value={m.id}>
                                {m.label}
                              </option>
                            ))}
                          </select>
                        ) : pid === "antigravity_cli" ? (
                          <select
                            id={`provider-model-${pid}`}
                            value={pcfg.model}
                            onChange={(e) => updateProviderField(pid, "model", e.target.value)}
                          >
                            {!ANTIGRAVITY_MODELS.some((m) => m.id === pcfg.model) && pcfg.model && (
                              <option value={pcfg.model}>{pcfg.model} (Configured)</option>
                            )}
                            {ANTIGRAVITY_MODELS.map((m) => (
                              <option key={m.id} value={m.id}>
                                {m.label}
                              </option>
                            ))}
                          </select>
                        ) : (
                          <input
                            id={`provider-model-${pid}`}
                            value={pcfg.model}
                            onChange={(e) => updateProviderField(pid, "model", e.target.value)}
                          />
                        )}
                        {pid === "antigravity_cli" && pcfg.model !== "gemini-helium-low" && (
                          <span className="field-hint">
                            Tip: gemini-helium-low is the fastest Antigravity CLI model.
                          </span>
                        )}
                      </div>

                      <div className="form-grid">
                        <div className="field">
                          <label htmlFor={`provider-budget-${pid}`}>Soft Token Cap (0 = unlimited)</label>
                          <input
                            id={`provider-budget-${pid}`}
                            type="number"
                            min={0}
                            step={10000}
                            value={pcfg.soft_token_budget}
                            onChange={(e) =>
                              updateProviderField(
                                pid,
                                "soft_token_budget",
                                Math.max(0, Math.floor(Number(e.target.value) || 0))
                              )
                            }
                          />
                        </div>

                        <div className="field">
                          <label htmlFor={`provider-timeout-${pid}`}>Timeout (s)</label>
                          <input
                            id={`provider-timeout-${pid}`}
                            type="number"
                            min={5}
                            max={60}
                            step={1}
                            value={pcfg.timeout_seconds}
                            onChange={(e) => {
                              const num = Number(e.target.value);
                              updateProviderField(
                                pid,
                                "timeout_seconds",
                                Number.isFinite(num) ? Math.max(5, Math.min(60, Math.round(num))) : 12
                              );
                            }}
                          />
                        </div>
                      </div>
                    </>
                  )}

                  {pid === "gemini_api" && (
                    <>
                      <div className="field">
                        <label htmlFor={`provider-thinking-${pid}`}>Thinking</label>
                        <select
                          id={`provider-thinking-${pid}`}
                          value={pcfg.thinking_level ?? "minimal"}
                          onChange={(e) => updateProviderField(pid, "thinking_level", e.target.value)}
                        >
                          <option value="minimal">Minimal (Fastest)</option>
                          <option value="low">Low (Balanced)</option>
                          <option value="medium">Medium (Deeper)</option>
                          {pcfg.thinking_level === "high" && (
                            <option value="high">High (Deepest · Legacy)</option>
                          )}
                        </select>
                      </div>
                      <label
                        htmlFor={`provider-priority-${pid}`}
                        style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 12.5, color: "var(--text-secondary)" }}
                      >
                        <input
                          id={`provider-priority-${pid}`}
                          type="checkbox"
                          checked={(pcfg.service_tier ?? "standard") === "priority"}
                          onChange={(e) =>
                            updateProviderField(pid, "service_tier", e.target.checked ? "priority" : "standard")
                          }
                        />
                        Priority Tier (Paid · Lowest Latency)
                      </label>
                    </>
                  )}

                  {pid === "openai_compatible" && (
                    <div className="field">
                      <label>Base URL (Ollama / OpenRouter / OpenAI)</label>
                      <input
                        value={pcfg.base_url || ""}
                        onChange={(e) => updateProviderField(pid, "base_url", e.target.value)}
                        placeholder="http://localhost:11434/v1"
                      />
                    </div>
                  )}

                  {health?.quota_note && <span className="field-hint">{health.quota_note}</span>}
                </div>
              );
            })}
          </div>

          {/* Section 3: OP.GG MCP & Auto-Push UX */}
          <div className="form-section">
            <h3>OP.GG Official MCP &amp; Turn Notifications</h3>
            <div className="form-grid">
              <div className="field">
                <label htmlFor="opgg-priority">OP.GG Ranking Priority</label>
                <select
                  id="opgg-priority"
                  value={opggRankingPriority}
                  onChange={(e) => setOpggRankingPriority(e.target.value as "win_rate" | "tier")}
                >
                  <option value="win_rate">Win Rate First (Recommended — WR &gt; Tier)</option>
                  <option value="tier">Tier Label First</option>
                </select>
              </div>
              <div className="field">
                <label htmlFor="opgg-min-pr">Min Pick Rate % Floor</label>
                <input
                  id="opgg-min-pr"
                  type="number"
                  min={0}
                  max={10}
                  step={0.5}
                  value={opggMinPickRate}
                  onChange={(e) => {
                    const num = Number(e.target.value);
                    setOpggMinPickRate(Number.isFinite(num) ? Math.max(0, Math.min(10, num)) : 0);
                  }}
                />
              </div>
              <div className="field">
                <label htmlFor="opgg-url">OP.GG MCP Endpoint</label>
                <input id="opgg-url" value={opggUrl} onChange={(e) => setOpggUrl(e.target.value)} />
              </div>
              <div className="field">
                <label htmlFor="opgg-tier">Rank Bracket Filter</label>
                <select id="opgg-tier" value={opggTier} onChange={(e) => setOpggTier(e.target.value)}>
                  <option value="emerald_plus">Emerald+</option>
                  <option value="diamond_plus">Diamond+</option>
                  <option value="master_plus">Master+</option>
                  <option value="platinum_plus">Platinum+</option>
                  <option value="all">All Ranks</option>
                </select>
              </div>
            </div>

            <label style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 13 }}>
              <input type="checkbox" checked={autoPush} onChange={(e) => setAutoPush(e.target.checked)} />
              Automatically push recommendations when my Ban or Pick turn starts
            </label>
            <label style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 13 }}>
              <input type="checkbox" checked={soundAlerts} onChange={(e) => setSoundAlerts(e.target.checked)} />
              Play subtle audio chime on turn push
            </label>
            <label style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 13 }}>
              <input
                type="checkbox"
                checked={desktopNotifs}
                onChange={(e) => handleToggleDesktopNotifs(e.target.checked)}
              />
              Show OS desktop push notification when my turn begins
            </label>
          </div>

          {/* Section 4: In-Game Augment Overlay HUD */}
          <div className="form-section">
            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
              <h3>In-Game Augment Overlay HUD</h3>
              <span className="meta-pill">Zero-LLM · Auto-OCR</span>
            </div>
            <p className="comp-note">
              Displays a sleek floating HUD directly above your League client (Borderless Windowed recommended)
              when ARAM: Mayhem augment cards appear.
            </p>
            <label style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 13 }}>
              <input
                id="overlay-enabled-toggle"
                type="checkbox"
                checked={overlayEnabled}
                onChange={(e) => setOverlayEnabled(e.target.checked)}
              />
              Enable Embedded In-Game Augment HUD
            </label>
            <label style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 13 }}>
              <input
                id="overlay-autoscan-toggle"
                type="checkbox"
                checked={overlayAutoScan}
                disabled={!overlayEnabled}
                onChange={(e) => setOverlayAutoScan(e.target.checked)}
              />
              Automatically read offered cards on screen via OS OCR
            </label>
            <label style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 13 }}>
              <input
                id="overlay-autoshow-toggle"
                type="checkbox"
                checked={overlayAutoShow}
                disabled={!overlayEnabled}
                onChange={(e) => setOverlayAutoShow(e.target.checked)}
              />
              Auto-show HUD when Augment Selection opens
            </label>
            <label style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 13 }}>
              <input
                id="overlay-autohide-toggle"
                type="checkbox"
                checked={overlayAutoHide}
                disabled={!overlayEnabled}
                onChange={(e) => setOverlayAutoHide(e.target.checked)}
              />
              Auto-hide HUD cleanly after picking an augment
            </label>
            <label style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 13 }}>
              <input
                id="overlay-compact-toggle"
                type="checkbox"
                checked={overlayCompact}
                disabled={!overlayEnabled}
                onChange={(e) => setOverlayCompact(e.target.checked)}
              />
              Compact top-strip HUD mode
            </label>

            <div className="form-grid" style={{ marginTop: 4 }}>
              <div className="field">
                <label htmlFor="overlay-position">Overlay Position</label>
                <select
                  id="overlay-position"
                  value={overlayPosition}
                  disabled={!overlayEnabled}
                  onChange={(e) =>
                    setOverlayPosition(e.target.value as "top" | "bottom" | "top_right")
                  }
                >
                  <option value="top">Top Center (Recommended)</option>
                  <option value="top_right">Top Right</option>
                  <option value="bottom">Bottom Center</option>
                </select>
              </div>
              <div className="field">
                <label htmlFor="overlay-opacity">
                  HUD Opacity ({Math.round(overlayOpacity * 100)}%)
                </label>
                <input
                  id="overlay-opacity"
                  type="range"
                  min={0.65}
                  max={1}
                  step={0.05}
                  value={overlayOpacity}
                  disabled={!overlayEnabled}
                  onChange={(e) => setOverlayOpacity(Number(e.target.value))}
                />
              </div>
            </div>
          </div>

          {/* Section 5: Automatic App Updates */}
          <div className="form-section">
            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
              <h3>App Updates</h3>
              <span className="meta-pill">v{updateStatus?.current_version || "0.5.12"}</span>
            </div>
            <p className="comp-note">
              Checks official GitHub Releases automatically, verifies SHA-256 checksums, and installs updates
              when idle — never interrupting Champion Select or an active game.
            </p>

            <label style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 13 }}>
              <input
                id="updates-enabled-toggle"
                type="checkbox"
                checked={updatesEnabled}
                onChange={(e) => setUpdatesEnabled(e.target.checked)}
              />
              Automatically check for new DraftSage releases on startup
            </label>
            <label style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 13 }}>
              <input
                id="updates-autoinstall-toggle"
                type="checkbox"
                checked={autoInstallUpdates}
                disabled={!updatesEnabled}
                onChange={(e) => setAutoInstallUpdates(e.target.checked)}
              />
              Automatically download &amp; install updates when idle
            </label>

            <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap", marginTop: 4 }}>
              <button
                id="check-updates-btn"
                type="button"
                className="btn"
                onClick={handleManualUpdateCheck}
                disabled={isBusyUpdating}
              >
                <RefreshCw size={13} className={isBusyUpdating ? "spin" : ""} />
                {updateStatus?.state === "checking" || checkingUpdates
                  ? "Checking..."
                  : updateStatus?.state === "downloading"
                  ? `Downloading (${Math.round(updateStatus.progress_pct)}%)`
                  : updateStatus?.state === "verifying"
                  ? "Verifying..."
                  : updateStatus?.state === "installing"
                  ? "Installing..."
                  : "Check for Updates"}
              </button>

              {updateStatus?.update_available && updateStatus.can_auto_install && (
                <button
                  id="settings-install-update-btn"
                  type="button"
                  className="btn btn--primary"
                  onClick={() => void onInstallUpdate()}
                  disabled={
                    updateStatus.state === "downloading" ||
                    updateStatus.state === "verifying" ||
                    updateStatus.state === "installing"
                  }
                >
                  <Download size={13} />
                  {updateStatus.state === "ready_to_install"
                    ? `Restart & Update to v${updateStatus.latest_version}`
                    : `Download & Install v${updateStatus.latest_version}`}
                </button>
              )}

              {updateStatus?.update_available && !updateStatus.can_auto_install && updateStatus.release_url && (
                <a
                  href={updateStatus.release_url}
                  target="_blank"
                  rel="noreferrer"
                  className="btn btn--ghost"
                >
                  <ExternalLink size={13} /> View v{updateStatus.latest_version}
                </a>
              )}
            </div>

            {updateStatus && updateStatus.state !== "idle" && (
              <span className="field-hint">
                {updateStatus.state === "up_to_date"
                  ? `You're up to date on DraftSage v${updateStatus.current_version}.`
                  : updateStatus.state === "available"
                  ? `New release available: v${updateStatus.latest_version}`
                  : updateStatus.state === "checking"
                  ? "Checking for updates..."
                  : updateStatus.state === "downloading"
                  ? `Downloading v${updateStatus.latest_version} (${Math.round(updateStatus.progress_pct)}%)...`
                  : updateStatus.state === "verifying"
                  ? `Verifying v${updateStatus.latest_version}...`
                  : updateStatus.state === "ready_to_install"
                  ? `v${updateStatus.latest_version} downloaded${updateStatus.sha256_verified ? " & SHA-256 verified" : ""} — ready to install.`
                  : updateStatus.state === "installing"
                  ? `Installing v${updateStatus.latest_version} — DraftSage will relaunch automatically...`
                  : updateStatus.error || `Status: ${updateStatus.state.replace(/_/g, " ")}`}
              </span>
            )}
          </div>
        </div>

        <div className="drawer-footer">
          <button type="button" className="btn btn--ghost" onClick={onClose}>
            Cancel
          </button>
          <button id="save-settings-btn" type="button" className="btn btn--primary" onClick={handleSave} disabled={saving}>
            {saving ? "Saving..." : "Save Configuration"}
          </button>
        </div>
      </aside>
    </div>
  );
}
