import { AlertTriangle, CheckCircle2, Download, ExternalLink, RefreshCw, X } from "lucide-react";
import { useState } from "react";
import type { AppConfig, BootstrapPayload, PlayerProfile, ProviderHealth, RoleName, UpdateStatus } from "../types/draft";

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
  onSyncRiot: (gameName: string, tagLine: string, platform: string, role: RoleName) => Promise<PlayerProfile | void>;
  onResetProviders?: () => Promise<void>;
  onCheckUpdates: () => Promise<void>;
  onInstallUpdate: () => Promise<void>;
  onOpenCompliance?: () => void;
}

const PLATFORMS = ["na1", "euw1", "eun1", "kr", "jp1", "br1", "la1", "la2", "oc1", "sg2", "tw2", "vn2", "tr1"];
const ROLES: RoleName[] = ["TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"];

const ANTIGRAVITY_MODELS: { id: string; label: string }[] = [
  { id: "gemini-helium-low", label: "Gemini Helium Low (Fastest)" },
  { id: "gemini-helium-medium", label: "Gemini Helium Medium" },
  { id: "gemini-helium-high", label: "Gemini Helium High" },
  { id: "gemini-4-hydrogen-low", label: "Gemini 4 Hydrogen Low" },
];

const GEMINI_MODELS: { id: string; label: string }[] = [
  { id: "gemini-helium", label: "Gemini Helium (Fastest)" },
  { id: "gemini-4-hydrogen", label: "Gemini 4 Hydrogen" },
  { id: "gemini-3.5-flash-lite", label: "Gemini 3.5 Flash Lite" },
  { id: "gemini-4-neon", label: "Gemini 4 Neon" },
];

function formatEngineLabel(health?: ProviderHealth): string {
  if (!health) return "Instant Engine";
  if (health.provider_id === "antigravity_cli") return "Antigravity CLI";
  if (health.provider_id === "gemini_api") return "Gemini API";
  if (health.provider_id === "statistical_fallback") return "Instant Engine";
  return health.display_name || "Instant Engine";
}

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
  onOpenCompliance,
}: SettingsDrawerProps) {
  void onResetProviders;

  const [agyModel, setAgyModel] = useState(
    config.llm.providers.antigravity_cli?.model || "gemini-helium-low"
  );
  const [geminiModel, setGeminiModel] = useState(
    config.llm.providers.gemini_api?.model || "gemini-helium"
  );
  const [geminiApiKey, setGeminiApiKey] = useState("");

  const [gameName, setGameName] = useState(config.riot.game_name);
  const [tagLine, setTagLine] = useState(config.riot.tag_line);
  const [platform, setPlatform] = useState(config.riot.platform);
  const [role, setRole] = useState<RoleName>(config.riot.preferred_role);
  const [riotApiKey, setRiotApiKey] = useState("");

  const [overlayEnabled, setOverlayEnabled] = useState(config.overlay?.enabled ?? true);
  const [soundAlerts, setSoundAlerts] = useState(config.notifications.sound_alerts);

  const [checkingUpdates, setCheckingUpdates] = useState(false);
  const [saving, setSaving] = useState(false);
  const [syncing, setSyncing] = useState(false);
  const [feedback, setFeedback] = useState<string>("");
  const [feedbackTone, setFeedbackTone] = useState<"success" | "error">("success");

  const healthById = Object.fromEntries(providers.map((p) => [p.provider_id, p]));
  const activeHealth =
    providers.find((p) => p.status === "active") ||
    providers.find((p) => p.provider_id === "antigravity_cli" && p.status === "ready") ||
    providers.find((p) => p.provider_id === "gemini_api" && p.status === "ready") ||
    providers.find((p) => p.status === "ready") ||
    healthById.statistical_fallback;

  const agyConfig = config.llm.providers.antigravity_cli;
  const agyHealth = healthById.antigravity_cli;
  const showAgyModel = Boolean(
    agyConfig &&
      (agyHealth?.status === "ready" ||
        agyHealth?.status === "active" ||
        Boolean(agyConfig.model))
  );

  const handleSave = async () => {
    setSaving(true);
    setFeedback("");
    try {
      const secrets: Record<string, string> = {};
      if (riotApiKey.trim()) secrets.RIOT_API_KEY = riotApiKey.trim();
      if (geminiApiKey.trim()) secrets.GEMINI_API_KEY = geminiApiKey.trim();

      const nextProviders = { ...config.llm.providers };
      if (nextProviders.antigravity_cli) {
        nextProviders.antigravity_cli = {
          ...nextProviders.antigravity_cli,
          model: agyModel || nextProviders.antigravity_cli.model || "gemini-helium-low",
          timeout_seconds: 12,
        };
      }
      if (nextProviders.gemini_api) {
        nextProviders.gemini_api = {
          ...nextProviders.gemini_api,
          model: geminiModel || nextProviders.gemini_api.model || "gemini-helium",
          thinking_level: "minimal",
          timeout_seconds: 10,
        };
      }

      await onSaveConfig({
        riot: { game_name: gameName, tag_line: tagLine, platform, preferred_role: role },
        opgg: {
          mcp_url: config.opgg.mcp_url,
          tier: "emerald_plus",
          ranking_priority: "win_rate",
          min_pick_rate: 1.0,
        },
        llm: {
          provider_order: config.llm.provider_order,
          providers: nextProviders,
          simulate_antigravity_exhausted: false,
        },
        notifications: {
          auto_push_on_turn: true,
          sound_alerts: soundAlerts,
          browser_notifications: config.notifications.browser_notifications,
        },
        overlay: {
          enabled: overlayEnabled,
          auto_scan_ocr: overlayEnabled,
          auto_show_on_augment: overlayEnabled,
          auto_hide_after_pick: true,
          position: "top",
          compact_mode: false,
          opacity: 0.94,
        },
        updates: {
          enabled: true,
          auto_install: true,
        },
        secrets: Object.keys(secrets).length > 0 ? secrets : undefined,
        persist_secrets: true,
      });
      setRiotApiKey("");
      setGeminiApiKey("");
      setFeedbackTone("success");
      setFeedback(
        Object.keys(secrets).length > 0 ? "Settings and API keys saved locally." : "Settings saved."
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
          persist_secrets: true,
        });
        setRiotApiKey("");
      }
      const updatedProfile = await onSyncRiot(gameName, tagLine, platform, role);
      setFeedbackTone("success");
      const archetype = updatedProfile?.playstyle?.archetype?.trim();
      const syncedId = updatedProfile?.riot_id || (gameName && tagLine ? `${gameName}#${tagLine}` : "");
      setFeedback(
        archetype
          ? `Synced ${syncedId || "profile"} · ${archetype}`
          : syncedId
          ? `Synced ${syncedId}.`
          : "Synced Riot match history and mastery."
      );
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
          <h2>Settings</h2>
          <button
            id="close-settings-btn"
            type="button"
            className="btn btn--ghost btn--icon"
            onClick={onClose}
            aria-label="Close settings"
          >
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
                      padding: "8px 11px",
                      justifyContent: "flex-start",
                      borderColor: "var(--red-border)",
                      background: "var(--red-soft)",
                      color: "#fecaca",
                    }
                  : { borderRadius: 8, padding: "8px 11px", justifyContent: "flex-start" }
              }
            >
              {feedbackTone === "error" ? <AlertTriangle size={14} /> : <CheckCircle2 size={14} />} {feedback}
            </div>
          )}

          {/* Section 1: AI Engine */}
          <div className="form-section">
            <h3>AI Engine</h3>
            <div className="provider-config-head">
              <span style={{ fontSize: 12.5, fontWeight: 600, color: "var(--text-primary)" }}>
                {formatEngineLabel(activeHealth)}
              </span>
              {activeHealth && (
                <span className={`provider-badge provider-badge--${activeHealth.status}`}>
                  {activeHealth.status}
                </span>
              )}
            </div>

            {showAgyModel && (
              <div className="field">
                <label htmlFor="provider-model-antigravity_cli">Antigravity Model</label>
                <select
                  id="provider-model-antigravity_cli"
                  value={agyModel}
                  onChange={(e) => setAgyModel(e.target.value)}
                >
                  {!ANTIGRAVITY_MODELS.some((m) => m.id === agyModel) && agyModel && (
                    <option value={agyModel}>{agyModel}</option>
                  )}
                  {ANTIGRAVITY_MODELS.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.label}
                    </option>
                  ))}
                </select>
              </div>
            )}

            <div className="field">
              <label htmlFor="provider-model-gemini_api">Gemini Model</label>
              <select
                id="provider-model-gemini_api"
                value={geminiModel}
                onChange={(e) => setGeminiModel(e.target.value)}
              >
                {!GEMINI_MODELS.some((m) => m.id === geminiModel) && geminiModel && (
                  <option value={geminiModel}>{geminiModel}</option>
                )}
                {GEMINI_MODELS.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.label}
                  </option>
                ))}
              </select>
            </div>

            <div className="field">
              <label htmlFor="gemini-api-key">
                Gemini API Key {secretsStatus.gemini_api_key_configured ? "(Saved)" : "(Optional)"}
              </label>
              <input
                id="gemini-api-key"
                type="password"
                value={geminiApiKey}
                onChange={(e) => setGeminiApiKey(e.target.value)}
                placeholder={
                  secretsStatus.gemini_api_key_configured
                    ? "•••••••• (leave blank to keep)"
                    : "AIza... (optional)"
                }
              />
            </div>
          </div>

          {/* Section 2: Riot Account (Optional) */}
          <div className="form-section">
            <h3>Riot Account (Optional)</h3>
            <span className="field-hint" style={{ marginTop: -2 }}>
              No API key needed — Riot ID syncs via OP.GG &amp; auto-detects when League is open.
            </span>
            <div className="form-grid">
              <div className="field">
                <label htmlFor="riot-game-name">Riot Name</label>
                <input
                  id="riot-game-name"
                  value={gameName}
                  onChange={(e) => setGameName(e.target.value)}
                  placeholder="e.g. Faker"
                />
              </div>
              <div className="field">
                <label htmlFor="riot-tag-line">Tag</label>
                <input
                  id="riot-tag-line"
                  value={tagLine}
                  onChange={(e) => setTagLine(e.target.value)}
                  placeholder="e.g. NA1"
                />
              </div>
              <div className="field">
                <label htmlFor="riot-platform">Region</label>
                <select id="riot-platform" value={platform} onChange={(e) => setPlatform(e.target.value)}>
                  {PLATFORMS.map((p) => (
                    <option key={p} value={p}>
                      {p.toUpperCase()}
                    </option>
                  ))}
                </select>
              </div>
              <div className="field">
                <label htmlFor="riot-role">Main Role</label>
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
                placeholder={
                  secretsStatus.riot_api_key_configured
                    ? "•••••••• (leave blank to keep)"
                    : "RGAPI-..."
                }
              />
            </div>

            <div>
              <button id="sync-riot-btn" type="button" className="btn" onClick={handleSync} disabled={syncing}>
                <RefreshCw size={13} className={syncing ? "spin" : ""} /> {syncing ? "Syncing..." : "Sync"}
              </button>
            </div>
          </div>

          {/* Section 3: Preferences & Updates */}
          <div className="form-section">
            <h3>Preferences &amp; Updates</h3>

            <label className="settings-toggle-row" htmlFor="overlay-enabled-toggle">
              <span>In-Game Augment Overlay</span>
              <input
                id="overlay-enabled-toggle"
                type="checkbox"
                checked={overlayEnabled}
                onChange={(e) => setOverlayEnabled(e.target.checked)}
              />
            </label>

            <label className="settings-toggle-row" htmlFor="sound-alerts-toggle">
              <span>Turn Sound Alerts</span>
              <input
                id="sound-alerts-toggle"
                type="checkbox"
                checked={soundAlerts}
                onChange={(e) => setSoundAlerts(e.target.checked)}
              />
            </label>

            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8, flexWrap: "wrap", paddingTop: 4 }}>
              <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                <span style={{ fontSize: 12.5, color: "var(--text-primary)" }}>Updates</span>
                <span className="meta-pill">v{updateStatus?.current_version || "0.5.15"}</span>
              </div>
              <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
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
                    ? `${Math.round(updateStatus.progress_pct)}%`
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
                      ? `Restart & Update v${updateStatus.latest_version}`
                      : `Install v${updateStatus.latest_version}`}
                  </button>
                )}

                {updateStatus?.update_available && !updateStatus.can_auto_install && updateStatus.release_url && (
                  <a
                    href={updateStatus.release_url}
                    target="_blank"
                    rel="noreferrer"
                    className="btn btn--ghost"
                  >
                    <ExternalLink size={13} /> v{updateStatus.latest_version}
                  </a>
                )}
              </div>
            </div>

            {updateStatus && updateStatus.state !== "idle" && (
              <span className="field-hint">
                {updateStatus.state === "up_to_date"
                  ? `Up to date (v${updateStatus.current_version}).`
                  : updateStatus.state === "available"
                  ? `v${updateStatus.latest_version} available.`
                  : updateStatus.state === "checking"
                  ? "Checking for updates..."
                  : updateStatus.state === "downloading"
                  ? `Downloading v${updateStatus.latest_version} (${Math.round(updateStatus.progress_pct)}%)...`
                  : updateStatus.state === "verifying"
                  ? `Verifying v${updateStatus.latest_version}...`
                  : updateStatus.state === "ready_to_install"
                  ? `v${updateStatus.latest_version} ready to install.`
                  : updateStatus.state === "installing"
                  ? `Installing v${updateStatus.latest_version}...`
                  : updateStatus.error || `Status: ${updateStatus.state.replace(/_/g, " ")}`}
              </span>
            )}

            <div className="settings-compliance-row">
              <span>12/12 Riot Games Compliant</span>
              {onOpenCompliance && (
                <button
                  id="settings-open-compliance-btn"
                  type="button"
                  className="btn btn--ghost"
                  style={{ padding: "3px 8px", fontSize: 11.5 }}
                  onClick={onOpenCompliance}
                >
                  View Audit
                </button>
              )}
            </div>
          </div>
        </div>

        <div className="drawer-footer">
          <button type="button" className="btn btn--ghost" onClick={onClose}>
            Cancel
          </button>
          <button id="save-settings-btn" type="button" className="btn btn--primary" onClick={handleSave} disabled={saving}>
            {saving ? "Saving..." : "Save"}
          </button>
        </div>
      </aside>
    </div>
  );
}
