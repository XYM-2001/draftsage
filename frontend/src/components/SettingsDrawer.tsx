import { AlertTriangle, CheckCircle2, Download, ExternalLink, RefreshCw, X } from "lucide-react";
import { useState } from "react";
import type {
  AppConfig,
  BootstrapPayload,
  ConfigUpdate,
  PlayerProfile,
  ProviderHealth,
  RoleName,
  UpdateStatus,
} from "../types/draft";

interface SettingsDrawerProps {
  config: AppConfig;
  secretsStatus: BootstrapPayload["secrets_status"];
  providers: ProviderHealth[];
  updateStatus: UpdateStatus | null;
  onClose: () => void;
  onSaveConfig: (patch: ConfigUpdate) => Promise<void>;
  onSyncRiot: (gameName: string, tagLine: string, platform: string, role: RoleName) => Promise<PlayerProfile | void>;
  onCheckUpdates: () => Promise<void>;
  onInstallUpdate: () => Promise<void>;
  onOpenCompliance?: () => void;
}

const PLATFORMS = [
  "br1",
  "eun1",
  "euw1",
  "jp1",
  "kr",
  "la1",
  "la2",
  "me1",
  "na1",
  "oc1",
  "ph2",
  "ru",
  "sg2",
  "th2",
  "tr1",
  "tw2",
  "vn2",
];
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

function splitRiotId(rawName: string, rawTag: string): { name: string; tag: string } {
  const trimmedName = rawName.trim();
  const trimmedTag = rawTag.trim().replace(/^#+/, "");
  const hashIdx = trimmedName.indexOf("#");
  if (hashIdx >= 0) {
    const parsedName = trimmedName.slice(0, hashIdx).trim();
    const parsedTag = trimmedName.slice(hashIdx + 1).trim().replace(/^#+/, "");
    return { name: parsedName, tag: parsedTag || trimmedTag };
  }
  return { name: trimmedName, tag: trimmedTag };
}

export function SettingsDrawer({
  config,
  secretsStatus,
  providers,
  updateStatus,
  onClose,
  onSaveConfig,
  onSyncRiot,
  onCheckUpdates,
  onInstallUpdate,
  onOpenCompliance,
}: SettingsDrawerProps) {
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
  const [clearingKey, setClearingKey] = useState<string>("");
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

  const handleNameChange = (val: string) => {
    const hashIdx = val.indexOf("#");
    if (hashIdx >= 0) {
      const nextName = val.slice(0, hashIdx).trimStart();
      const nextTag = val.slice(hashIdx + 1).replace(/^#+/, "").trimStart();
      setGameName(nextName);
      if (nextTag) setTagLine(nextTag);
    } else {
      setGameName(val);
    }
  };

  const handleTagChange = (val: string) => {
    setTagLine(val.replace(/^#+/, ""));
  };

  const handleClearSecret = async (envKey: "RIOT_API_KEY" | "GEMINI_API_KEY", label: string) => {
    setClearingKey(envKey);
    setFeedback("");
    try {
      await onSaveConfig({
        clear_secrets: [envKey],
        persist_secrets: true,
      });
      if (envKey === "RIOT_API_KEY") setRiotApiKey("");
      if (envKey === "GEMINI_API_KEY") setGeminiApiKey("");
      setFeedbackTone("success");
      setFeedback(`${label} cleared.`);
    } catch (err) {
      setFeedbackTone("error");
      setFeedback(err instanceof Error ? err.message : `Failed to clear ${label}.`);
    } finally {
      setClearingKey("");
    }
  };

  const handleSave = async () => {
    setSaving(true);
    setFeedback("");
    try {
      const normalized = splitRiotId(gameName, tagLine);
      setGameName(normalized.name);
      setTagLine(normalized.tag);

      const secrets: Record<string, string> = {};
      if (riotApiKey.trim()) secrets.RIOT_API_KEY = riotApiKey.trim();
      if (geminiApiKey.trim()) secrets.GEMINI_API_KEY = geminiApiKey.trim();

      const nextProviders: Record<string, Partial<AppConfig["llm"]["providers"][string]>> = {};
      if (config.llm.providers.antigravity_cli) {
        nextProviders.antigravity_cli = {
          model: agyModel || config.llm.providers.antigravity_cli.model || "gemini-helium-low",
        };
      }
      if (config.llm.providers.gemini_api) {
        nextProviders.gemini_api = {
          model: geminiModel || config.llm.providers.gemini_api.model || "gemini-helium",
        };
      }

      const patch: ConfigUpdate = {
        riot: {
          game_name: normalized.name,
          tag_line: normalized.tag,
          platform,
          preferred_role: role,
        },
        notifications: {
          sound_alerts: soundAlerts,
        },
        overlay: {
          enabled: overlayEnabled,
          auto_scan_ocr: overlayEnabled,
          auto_show_on_augment: overlayEnabled,
        },
        persist_secrets: true,
      };
      if (Object.keys(nextProviders).length > 0) {
        patch.llm = { providers: nextProviders };
      }
      if (Object.keys(secrets).length > 0) {
        patch.secrets = secrets;
      }

      await onSaveConfig(patch);
      setRiotApiKey("");
      setGeminiApiKey("");
      setFeedbackTone("success");
      setFeedback(Object.keys(secrets).length > 0 ? "Settings and API keys saved." : "Settings saved.");
    } catch (err) {
      setFeedbackTone("error");
      setFeedback(err instanceof Error ? err.message : "Failed to save settings.");
    } finally {
      setSaving(false);
    }
  };

  const handleSync = async () => {
    const normalized = splitRiotId(gameName, tagLine);
    setGameName(normalized.name);
    setTagLine(normalized.tag);

    if (!normalized.name || !normalized.tag) {
      setFeedbackTone("error");
      setFeedback("Enter both Riot Name and Tag (e.g. Faker#KR1) before syncing.");
      return;
    }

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
      const updatedProfile = await onSyncRiot(normalized.name, normalized.tag, platform, role);
      if (updatedProfile && updatedProfile.data_source === "demo_profile") {
        throw new Error("Could not fetch a live Riot profile for that Riot ID.");
      }
      setFeedbackTone("success");
      const archetype = updatedProfile?.playstyle?.archetype?.trim();
      const syncedId = updatedProfile?.riot_id || `${normalized.name}#${normalized.tag}`;
      setFeedback(archetype ? `Synced ${syncedId} · ${archetype}` : `Synced ${syncedId}.`);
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
              className={`drawer-feedback ${
                feedbackTone === "error" ? "drawer-feedback--error" : "drawer-feedback--success"
              }`}
              role={feedbackTone === "error" ? "alert" : "status"}
            >
              {feedbackTone === "error" ? <AlertTriangle size={14} /> : <CheckCircle2 size={14} />}
              <span>{feedback}</span>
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
              <div className="secret-field-label">
                <label htmlFor="gemini-api-key">
                  Gemini API Key {secretsStatus.gemini_api_key_configured ? "(Saved)" : "(Optional)"}
                </label>
                {secretsStatus.gemini_api_key_configured && (
                  <button
                    id="clear-gemini-key-btn"
                    type="button"
                    className="secret-clear-btn"
                    disabled={clearingKey === "GEMINI_API_KEY"}
                    onClick={() => void handleClearSecret("GEMINI_API_KEY", "Gemini API key")}
                  >
                    {clearingKey === "GEMINI_API_KEY" ? "Clearing..." : "Clear"}
                  </button>
                )}
              </div>
              <input
                id="gemini-api-key"
                type="password"
                value={geminiApiKey}
                onChange={(e) => setGeminiApiKey(e.target.value)}
                placeholder={
                  secretsStatus.gemini_api_key_configured
                    ? "Leave blank to keep saved key"
                    : "AIza..."
                }
              />
            </div>
          </div>

          {/* Section 2: Riot Account (Optional) */}
          <div className="form-section">
            <h3>Riot Account</h3>
            <span className="field-hint" style={{ marginTop: -2 }}>
              Syncs via OP.GG without an API key, or auto-detects when League is open.
            </span>
            <div className="form-grid">
              <div className="field">
                <label htmlFor="riot-game-name">Riot Name</label>
                <input
                  id="riot-game-name"
                  value={gameName}
                  onChange={(e) => handleNameChange(e.target.value)}
                  placeholder="Name or Name#Tag"
                />
              </div>
              <div className="field">
                <label htmlFor="riot-tag-line">Tag</label>
                <input
                  id="riot-tag-line"
                  value={tagLine}
                  onChange={(e) => handleTagChange(e.target.value)}
                  placeholder="NA1"
                />
              </div>
              <div className="field">
                <label htmlFor="riot-platform">Region</label>
                <select id="riot-platform" value={platform} onChange={(e) => setPlatform(e.target.value)}>
                  {!PLATFORMS.includes(platform) && platform && (
                    <option value={platform}>{platform.toUpperCase()}</option>
                  )}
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
              <div className="secret-field-label">
                <label htmlFor="riot-api-key">
                  Riot API Key {secretsStatus.riot_api_key_configured ? "(Saved)" : "(Optional)"}
                </label>
                {secretsStatus.riot_api_key_configured && (
                  <button
                    id="clear-riot-key-btn"
                    type="button"
                    className="secret-clear-btn"
                    disabled={clearingKey === "RIOT_API_KEY"}
                    onClick={() => void handleClearSecret("RIOT_API_KEY", "Riot API key")}
                  >
                    {clearingKey === "RIOT_API_KEY" ? "Clearing..." : "Clear"}
                  </button>
                )}
              </div>
              <input
                id="riot-api-key"
                type="password"
                value={riotApiKey}
                onChange={(e) => setRiotApiKey(e.target.value)}
                placeholder={
                  secretsStatus.riot_api_key_configured
                    ? "Leave blank to keep saved key"
                    : "RGAPI-..."
                }
              />
            </div>

            <div>
              <button id="sync-riot-btn" type="button" className="btn" onClick={() => void handleSync()} disabled={syncing}>
                <RefreshCw size={13} className={syncing ? "spin" : ""} /> {syncing ? "Syncing..." : "Sync"}
              </button>
            </div>
          </div>

          {/* Section 3: Preferences & Updates */}
          <div className="form-section">
            <h3>Preferences</h3>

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
                <span className="meta-pill">v{updateStatus?.current_version || "0.5.16"}</span>
              </div>
              <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
                <button
                  id="check-updates-btn"
                  type="button"
                  className="btn"
                  onClick={() => void handleManualUpdateCheck()}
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
                    : "Check"}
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
                      ? `Restart v${updateStatus.latest_version}`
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
              <span>Riot Games Compliance</span>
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
          <button
            id="save-settings-btn"
            type="button"
            className="btn btn--primary"
            onClick={() => void handleSave()}
            disabled={saving}
          >
            {saving ? "Saving..." : "Save"}
          </button>
        </div>
      </aside>
    </div>
  );
}
