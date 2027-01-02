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
  onResetProviders?: (providerId?: string) => Promise<void>;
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

type BudgetPreset = "unlimited" | "free_safe" | "monthly_credit" | "custom";

function inferBudgetPreset(dailyReqCap: number, monthlyUsdCap: number): BudgetPreset {
  if (dailyReqCap === 0 && monthlyUsdCap === 0) return "unlimited";
  if (dailyReqCap === 18 && monthlyUsdCap === 0) return "free_safe";
  if (dailyReqCap === 0 && Math.abs(monthlyUsdCap - 9) < 0.001) return "monthly_credit";
  return "custom";
}

function isSafeBaseUrl(url: string): boolean {
  const trimmed = url.trim();
  if (!trimmed) return true;
  if (/\s/.test(trimmed)) return false;
  const low = trimmed.toLowerCase();
  if (low.startsWith("https://") && trimmed.length > 8 && trimmed[8] !== "/") return true;
  return /^http:\/\/(127\.0\.0\.1|localhost)(:\d+)?(\/|$)/i.test(trimmed);
}

function formatAgyUsageLine(
  health?: ProviderHealth
): { text: string; warn: boolean; canReset: boolean } | null {
  if (!health) return null;
  const used = health.session_tokens_used ?? 0;
  const cap = health.soft_token_budget ?? 0;
  const blockReason = (health.budget_blocked_reason || "").trim();
  const isExhausted = health.status === "exhausted";
  if (used <= 0 && !blockReason && !isExhausted) return null;

  const summary =
    cap > 0
      ? `Antigravity ${used.toLocaleString()}/${cap.toLocaleString()} tok`
      : `Antigravity ${used.toLocaleString()} tok (unlimited)`;
  if (blockReason) {
    return { text: `${summary} — ${blockReason}`, warn: true, canReset: true };
  }
  if (isExhausted) {
    const r = (health.reason || "Token limit active.").trim();
    return { text: `${summary} — ${r}`, warn: true, canReset: true };
  }
  return { text: summary, warn: false, canReset: used > 0 };
}

function formatGeminiUsageLine(health?: ProviderHealth): { text: string; warn: boolean } | null {
  if (!health) return null;
  const reqUsed = health.daily_requests_used ?? 0;
  const reqCap = health.daily_request_cap ?? 0;
  const tokUsed = health.daily_tokens_used ?? 0;
  const usdUsed = health.monthly_usd_used ?? 0;
  const usdCap = health.monthly_usd_cap ?? 0;
  const relayOn = Boolean(health.relay_configured);
  const blockReason = (health.budget_blocked_reason || "").trim();
  const isExhausted = health.status === "exhausted";

  const hasInfo =
    reqUsed > 0 ||
    tokUsed > 0 ||
    usdUsed > 0 ||
    reqCap > 0 ||
    usdCap > 0 ||
    relayOn ||
    Boolean(blockReason) ||
    isExhausted;
  if (!hasInfo) return null;

  const parts: string[] = [];
  if (relayOn) parts.push("Relay");
  if (reqCap > 0 || reqUsed > 0) {
    parts.push(reqCap > 0 ? `Today ${reqUsed}/${reqCap} req` : `Today ${reqUsed} req`);
  }
  if (usdCap > 0 || usdUsed > 0) {
    parts.push(
      usdCap > 0
        ? `$${usdUsed.toFixed(2)}/$${usdCap.toFixed(2)} mo`
        : `$${usdUsed.toFixed(2)} mo`
    );
  }
  const summary = parts.join(" · ");
  if (blockReason) {
    return { text: summary ? `${summary} — ${blockReason}` : blockReason, warn: true };
  }
  if (isExhausted) {
    const r = (health.reason || "Quota limit active.").trim();
    return { text: summary ? `${summary} — ${r}` : r, warn: true };
  }
  return summary ? { text: summary, warn: false } : null;
}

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
  onResetProviders,
  onOpenCompliance,
}: SettingsDrawerProps) {
  const agyConfig = config.llm.providers.antigravity_cli;
  const geminiCfg = config.llm.providers.gemini_api;
  const healthById = Object.fromEntries(providers.map((p) => [p.provider_id, p]));
  const agyHealth = healthById.antigravity_cli;
  const geminiHealth = healthById.gemini_api;

  const initialAgyBudget = agyConfig?.soft_token_budget ?? 500000;
  const initialDailyReqCap = geminiCfg?.daily_request_cap ?? 0;
  const initialMonthlyUsdCap = geminiCfg?.monthly_usd_cap ?? 0;
  const initialGeminiBaseUrl = geminiCfg?.base_url || "";
  const hasConfiguredLimitsOrRelay = Boolean(
    initialDailyReqCap > 0 ||
      initialMonthlyUsdCap > 0 ||
      (geminiCfg?.daily_token_cap ?? 0) > 0 ||
      (geminiCfg?.monthly_request_cap ?? 0) > 0 ||
      (geminiCfg?.monthly_token_cap ?? 0) > 0 ||
      initialGeminiBaseUrl.trim() ||
      agyHealth?.status === "exhausted"
  );

  const [agyModel, setAgyModel] = useState(
    agyConfig?.model || "gemini-helium-low"
  );
  const [agyTokenLimitInput, setAgyTokenLimitInput] = useState(String(initialAgyBudget));
  const [geminiModel, setGeminiModel] = useState(geminiCfg?.model || "gemini-helium");
  const [geminiApiKey, setGeminiApiKey] = useState("");
  const [limitsOpen, setLimitsOpen] = useState(hasConfiguredLimitsOrRelay);
  const [budgetPreset, setBudgetPreset] = useState<BudgetPreset>(() =>
    inferBudgetPreset(initialDailyReqCap, initialMonthlyUsdCap)
  );
  const [dailyReqCapInput, setDailyReqCapInput] = useState(
    initialDailyReqCap > 0 ? String(initialDailyReqCap) : ""
  );
  const [monthlyUsdCapInput, setMonthlyUsdCapInput] = useState(
    initialMonthlyUsdCap > 0 ? String(initialMonthlyUsdCap) : ""
  );
  const [geminiBaseUrl, setGeminiBaseUrl] = useState(initialGeminiBaseUrl);
  const [relayPasscode, setRelayPasscode] = useState("");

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
  const [resettingAgy, setResettingAgy] = useState(false);
  const [syncing, setSyncing] = useState(false);
  const [feedback, setFeedback] = useState<string>("");
  const [feedbackTone, setFeedbackTone] = useState<"success" | "error">("success");

  const activeHealth =
    providers.find((p) => p.status === "active") ||
    providers.find((p) => p.provider_id === "antigravity_cli" && p.status === "ready") ||
    providers.find((p) => p.provider_id === "gemini_api" && p.status === "ready") ||
    (agyHealth && agyHealth.status === "exhausted" ? agyHealth : undefined) ||
    (geminiHealth && geminiHealth.status === "exhausted" ? geminiHealth : undefined) ||
    providers.find((p) => p.status === "ready") ||
    healthById.statistical_fallback;
  const agyUsageLine = formatAgyUsageLine(agyHealth);
  const geminiUsageLine = formatGeminiUsageLine(geminiHealth);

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

  const handleClearSecret = async (
    envKey: "RIOT_API_KEY" | "GEMINI_API_KEY" | "GEMINI_RELAY_PASSCODE",
    label: string
  ) => {
    setClearingKey(envKey);
    setFeedback("");
    try {
      await onSaveConfig({
        clear_secrets: [envKey],
        persist_secrets: true,
      });
      if (envKey === "RIOT_API_KEY") setRiotApiKey("");
      if (envKey === "GEMINI_API_KEY") setGeminiApiKey("");
      if (envKey === "GEMINI_RELAY_PASSCODE") setRelayPasscode("");
      setFeedbackTone("success");
      setFeedback(`${label} cleared.`);
    } catch (err) {
      setFeedbackTone("error");
      setFeedback(err instanceof Error ? err.message : `Failed to clear ${label}.`);
    } finally {
      setClearingKey("");
    }
  };

  const handleResetAgy = async () => {
    if (!onResetProviders) return;
    setResettingAgy(true);
    setFeedback("");
    try {
      await onResetProviders("antigravity_cli");
      setFeedbackTone("success");
      setFeedback("Antigravity session tokens reset.");
    } catch (err) {
      setFeedbackTone("error");
      setFeedback(err instanceof Error ? err.message : "Failed to reset Antigravity session.");
    } finally {
      setResettingAgy(false);
    }
  };

  const handleSave = async () => {
    setSaving(true);
    setFeedback("");
    try {
      const normalized = splitRiotId(gameName, tagLine);
      setGameName(normalized.name);
      setTagLine(normalized.tag);

      const trimmedBaseUrl = geminiBaseUrl.trim();
      if (!isSafeBaseUrl(trimmedBaseUrl)) {
        throw new Error(
          "Gemini Relay URL must start with https://, http://127.0.0.1, or http://localhost."
        );
      }

      const rawAgyLimit = agyTokenLimitInput.trim();
      const parsedAgyLimit = rawAgyLimit ? Number.parseInt(rawAgyLimit, 10) : 0;
      const nextAgyBudget =
        Number.isFinite(parsedAgyLimit) && parsedAgyLimit > 0 ? parsedAgyLimit : 0;

      let nextDailyReqCap = initialDailyReqCap;
      let nextMonthlyUsdCap = initialMonthlyUsdCap;
      if (budgetPreset === "unlimited") {
        nextDailyReqCap = 0;
        nextMonthlyUsdCap = 0;
      } else if (budgetPreset === "free_safe") {
        nextDailyReqCap = 18;
        nextMonthlyUsdCap = 0;
      } else if (budgetPreset === "monthly_credit") {
        nextDailyReqCap = 0;
        nextMonthlyUsdCap = 9;
      } else {
        const parsedReq = dailyReqCapInput.trim() ? Number.parseInt(dailyReqCapInput.trim(), 10) : 0;
        const parsedUsd = monthlyUsdCapInput.trim() ? Number.parseFloat(monthlyUsdCapInput.trim()) : 0;
        nextDailyReqCap = Number.isFinite(parsedReq) && parsedReq > 0 ? parsedReq : 0;
        nextMonthlyUsdCap = Number.isFinite(parsedUsd) && parsedUsd > 0 ? parsedUsd : 0;
      }

      const secrets: Record<string, string> = {};
      if (riotApiKey.trim()) secrets.RIOT_API_KEY = riotApiKey.trim();
      if (geminiApiKey.trim()) secrets.GEMINI_API_KEY = geminiApiKey.trim();
      if (relayPasscode.trim()) secrets.GEMINI_RELAY_PASSCODE = relayPasscode.trim();

      const nextProviders: Record<string, Partial<AppConfig["llm"]["providers"][string]>> = {};
      if (config.llm.providers.antigravity_cli) {
        const agyPatch: Partial<AppConfig["llm"]["providers"][string]> = {};
        const nextAgyModel =
          agyModel || config.llm.providers.antigravity_cli.model || "gemini-helium-low";
        if (nextAgyModel !== config.llm.providers.antigravity_cli.model) {
          agyPatch.model = nextAgyModel;
        }
        if (nextAgyBudget !== initialAgyBudget) {
          agyPatch.soft_token_budget = nextAgyBudget;
        }
        if (Object.keys(agyPatch).length > 0) {
          nextProviders.antigravity_cli = agyPatch;
        }
      }
      if (geminiCfg) {
        const geminiPatch: Partial<AppConfig["llm"]["providers"][string]> = {};
        const nextGeminiModel = geminiModel || geminiCfg.model || "gemini-helium";
        if (nextGeminiModel !== geminiCfg.model) {
          geminiPatch.model = nextGeminiModel;
        }
        if (nextDailyReqCap !== initialDailyReqCap) {
          geminiPatch.daily_request_cap = nextDailyReqCap;
        }
        if (Math.abs(nextMonthlyUsdCap - initialMonthlyUsdCap) > 1e-6) {
          geminiPatch.monthly_usd_cap = nextMonthlyUsdCap;
        }
        if (trimmedBaseUrl !== initialGeminiBaseUrl.trim()) {
          geminiPatch.base_url = trimmedBaseUrl;
        }
        if (Object.keys(geminiPatch).length > 0) {
          nextProviders.gemini_api = geminiPatch;
        }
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
      setRelayPasscode("");
      setGeminiBaseUrl(trimmedBaseUrl);
      setAgyTokenLimitInput(String(nextAgyBudget));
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
            {agyUsageLine && (
              <div
                id="antigravity-usage-status-line"
                className={`settings-usage-line${
                  agyUsageLine.warn ? " settings-usage-line--warn" : ""
                }`}
                style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8 }}
              >
                <span>{agyUsageLine.text}</span>
                {agyUsageLine.canReset && onResetProviders && (
                  <button
                    id="reset-antigravity-tokens-btn"
                    type="button"
                    className="secret-clear-btn"
                    disabled={resettingAgy}
                    onClick={() => void handleResetAgy()}
                  >
                    {resettingAgy ? "Resetting..." : "Reset"}
                  </button>
                )}
              </div>
            )}
            {geminiUsageLine && (
              <div
                id="gemini-usage-status-line"
                className={`settings-usage-line${
                  geminiUsageLine.warn ? " settings-usage-line--warn" : ""
                }`}
              >
                {geminiUsageLine.text}
              </div>
            )}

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

            <details
              className="settings-disclosure"
              open={limitsOpen}
              onToggle={(e) => setLimitsOpen(e.currentTarget.open)}
            >
              <summary className="settings-disclosure-summary">Limits &amp; Relay</summary>
              <div className="settings-disclosure-body">
                {agyConfig && (
                  <div className="field">
                    <div className="secret-field-label">
                      <label htmlFor="antigravity-soft-token-budget">
                        Antigravity Token Limit (0 = unlimited)
                      </label>
                      {agyTokenLimitInput.trim() !== "0" && (
                        <button
                          id="antigravity-unlimited-btn"
                          type="button"
                          className="secret-clear-btn"
                          onClick={() => setAgyTokenLimitInput("0")}
                        >
                          Unlimited
                        </button>
                      )}
                    </div>
                    <input
                      id="antigravity-soft-token-budget"
                      type="number"
                      min={0}
                      step={25000}
                      value={agyTokenLimitInput}
                      onChange={(e) => setAgyTokenLimitInput(e.target.value)}
                      placeholder="0 = unlimited"
                    />
                  </div>
                )}

                <div className="field">
                  <label htmlFor="gemini-budget-preset">Budget Guard</label>
                  <select
                    id="gemini-budget-preset"
                    value={budgetPreset}
                    onChange={(e) => {
                      const next = e.target.value as BudgetPreset;
                      if (next === "custom") {
                        if (budgetPreset === "free_safe") {
                          setDailyReqCapInput("18");
                          setMonthlyUsdCapInput("");
                        } else if (budgetPreset === "monthly_credit") {
                          setDailyReqCapInput("");
                          setMonthlyUsdCapInput("9");
                        }
                      }
                      setBudgetPreset(next);
                    }}
                  >
                    <option value="unlimited">Unlimited</option>
                    <option value="free_safe">Free Tier Safe (18 req/day)</option>
                    <option value="monthly_credit">Monthly Credit ($9/mo)</option>
                    <option value="custom">Custom</option>
                  </select>
                </div>

                {budgetPreset === "custom" && (
                  <div className="form-grid">
                    <div className="field">
                      <label htmlFor="gemini-daily-request-cap">Daily Requests</label>
                      <input
                        id="gemini-daily-request-cap"
                        type="number"
                        min={0}
                        step={1}
                        value={dailyReqCapInput}
                        onChange={(e) => setDailyReqCapInput(e.target.value)}
                        placeholder="0 = unlimited"
                      />
                    </div>
                    <div className="field">
                      <label htmlFor="gemini-monthly-usd-cap">Monthly USD</label>
                      <input
                        id="gemini-monthly-usd-cap"
                        type="number"
                        min={0}
                        step={0.5}
                        value={monthlyUsdCapInput}
                        onChange={(e) => setMonthlyUsdCapInput(e.target.value)}
                        placeholder="0 = unlimited"
                      />
                    </div>
                  </div>
                )}

                <div className="field">
                  <label htmlFor="gemini-base-url">Gemini Relay URL</label>
                  <input
                    id="gemini-base-url"
                    type="url"
                    value={geminiBaseUrl}
                    onChange={(e) => setGeminiBaseUrl(e.target.value)}
                    placeholder="https://... (optional)"
                  />
                </div>

                <div className="field">
                  <div className="secret-field-label">
                    <label htmlFor="gemini-relay-passcode">
                      Friend Passcode{" "}
                      {secretsStatus.gemini_relay_passcode_configured ? "(Saved)" : "(Optional)"}
                    </label>
                    {secretsStatus.gemini_relay_passcode_configured && (
                      <button
                        id="clear-relay-passcode-btn"
                        type="button"
                        className="secret-clear-btn"
                        disabled={clearingKey === "GEMINI_RELAY_PASSCODE"}
                        onClick={() =>
                          void handleClearSecret("GEMINI_RELAY_PASSCODE", "Friend passcode")
                        }
                      >
                        {clearingKey === "GEMINI_RELAY_PASSCODE" ? "Clearing..." : "Clear"}
                      </button>
                    )}
                  </div>
                  <input
                    id="gemini-relay-passcode"
                    type="password"
                    value={relayPasscode}
                    onChange={(e) => setRelayPasscode(e.target.value)}
                    placeholder={
                      secretsStatus.gemini_relay_passcode_configured
                        ? "Leave blank to keep saved passcode"
                        : "Relay passcode"
                    }
                  />
                </div>
              </div>
            </details>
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
                <span className="meta-pill">v{updateStatus?.current_version || "0.5.19"}</span>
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
