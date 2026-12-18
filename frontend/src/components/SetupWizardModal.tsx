import { Check, CheckCircle2, Copy, Cpu, ExternalLink, KeyRound, Sparkles, UserCheck, X } from "lucide-react";
import { useState } from "react";
import type { AppConfig, BootstrapPayload, ProviderHealth, RoleName } from "../types/draft";

interface SetupWizardModalProps {
  config: AppConfig;
  secretsStatus: BootstrapPayload["secrets_status"];
  providers: ProviderHealth[];
  onSaveConfig: (patch: {
    riot?: Partial<AppConfig["riot"]>;
    opgg?: Partial<AppConfig["opgg"]>;
    llm?: Partial<AppConfig["llm"]>;
    notifications?: Partial<AppConfig["notifications"]>;
    secrets?: Record<string, string>;
    persist_secrets?: boolean;
  }) => Promise<void>;
  onSyncRiot: (gameName: string, tagLine: string, platform: string, role: RoleName) => Promise<void>;
  onClose: () => void;
}

const PLATFORMS = ["na1", "euw1", "eun1", "kr", "jp1", "br1", "la1", "la2", "oc1", "sg2", "tw2", "vn2", "tr1"];
const ROLES: RoleName[] = ["TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"];

const RIOT_APP_DESCRIPTION =
  "Personal, read-only League of Legends draft & ARAM assistant running locally on my machine. Uses Riot API (ACCOUNT-V1 by Riot ID, CHAMPION-MASTERY-V4, MATCH-V5 excluding Custom/Arena/Brawl) to summarize my own mastery and match history, OP.GG's official MCP server for aggregate win rates/counters/synergies/qualitative Mayhem augment tiers (never augment win rates), and a strict GET-only 4-endpoint LCU allowlist (/lol-gameflow/v1/gameflow-phase, /lol-gameflow/v1/session sanitized to queue/mode IDs only, /lol-champ-select/v1/session, /lol-summoner/v1/current-summoner) to detect my Ban/Pick or ARAM bench state. Enforces Ranked Champion Select anonymity (Ally 1-4, Enemy 1-5), presents 3-5 diverse options per turn (never auto-picks/auto-bans/dictates), and performs zero game memory access.";

export function SetupWizardModal({
  config,
  secretsStatus,
  providers,
  onSaveConfig,
  onSyncRiot,
  onClose,
}: SetupWizardModalProps) {
  const [step, setStep] = useState<1 | 2 | 3>(1);

  // Step 1: AI Providers
  const [geminiApiKey, setGeminiApiKey] = useState("");
  const [antigravityBudget, setAntigravityBudget] = useState(
    config.llm.providers.antigravity_cli?.soft_token_budget ?? 150000
  );
  const [enableLocalOllama, setEnableLocalOllama] = useState(
    Boolean(config.llm.providers.openai_compatible?.enabled)
  );

  // Step 2: Riot ID & API Key (Optional)
  const [gameName, setGameName] = useState(config.riot.game_name);
  const [tagLine, setTagLine] = useState(config.riot.tag_line);
  const [platform, setPlatform] = useState(config.riot.platform || "na1");
  const [role, setRole] = useState<RoleName>(config.riot.preferred_role || "MIDDLE");
  const [riotApiKey, setRiotApiKey] = useState("");
  const [copiedDesc, setCopiedDesc] = useState(false);

  // Step 3: Turn Alerts & Local Save
  const [autoPush, setAutoPush] = useState(config.notifications.auto_push_on_turn);
  const [soundAlerts, setSoundAlerts] = useState(config.notifications.sound_alerts);
  const [desktopNotifs, setDesktopNotifs] = useState(config.notifications.browser_notifications);
  const [persistSecrets, setPersistSecrets] = useState(true);

  const [saving, setSaving] = useState(false);
  const [statusMsg, setStatusMsg] = useState("");
  const [errorMsg, setErrorMsg] = useState("");

  const agyHealth = providers.find((p) => p.provider_id === "antigravity_cli");
  const geminiHealth = providers.find((p) => p.provider_id === "gemini_api");
  const aiReady =
    agyHealth?.status === "ready" ||
    agyHealth?.status === "active" ||
    secretsStatus.gemini_api_key_configured ||
    Boolean(geminiApiKey.trim());

  const handleCopyRiotDesc = async () => {
    try {
      await navigator.clipboard.writeText(RIOT_APP_DESCRIPTION);
      setCopiedDesc(true);
      setTimeout(() => setCopiedDesc(false), 2000);
    } catch {
      // ignore clipboard errors
    }
  };

  const handleToggleDesktop = async (checked: boolean) => {
    if (checked && typeof Notification !== "undefined" && Notification.permission === "default") {
      try {
        await Notification.requestPermission();
      } catch {
        // ignore
      }
    }
    setDesktopNotifs(checked);
  };

  const handleFinish = async () => {
    setSaving(true);
    setErrorMsg("");
    setStatusMsg("");
    try {
      const secrets: Record<string, string> = {};
      if (geminiApiKey.trim()) secrets.GEMINI_API_KEY = geminiApiKey.trim();
      if (riotApiKey.trim()) secrets.RIOT_API_KEY = riotApiKey.trim();

      const updatedProviders = {
        ...config.llm.providers,
        antigravity_cli: {
          ...config.llm.providers.antigravity_cli,
          soft_token_budget: antigravityBudget,
        },
        openai_compatible: {
          ...config.llm.providers.openai_compatible,
          enabled: enableLocalOllama,
        },
      };

      await onSaveConfig({
        riot: { game_name: gameName.trim(), tag_line: tagLine.trim(), platform, preferred_role: role },
        ...(config.opgg.ranking_priority !== "win_rate"
          ? { opgg: { ranking_priority: "win_rate" } }
          : {}),
        llm: { ...config.llm, providers: updatedProviders },
        notifications: {
          auto_push_on_turn: autoPush,
          sound_alerts: soundAlerts,
          browser_notifications: desktopNotifs,
        },
        secrets: Object.keys(secrets).length > 0 ? secrets : undefined,
        persist_secrets: persistSecrets,
      });

      if (gameName.trim() && tagLine.trim() && (riotApiKey.trim() || secretsStatus.riot_api_key_configured)) {
        setStatusMsg("Settings saved — syncing Riot profile...");
        try {
          await onSyncRiot(gameName.trim(), tagLine.trim(), platform, role);
        } catch (syncErr) {
          setStatusMsg("");
          setErrorMsg(
            syncErr instanceof Error
              ? `Settings saved, but Riot sync returned: ${syncErr.message}`
              : "Settings saved, but Riot sync failed."
          );
          setSaving(false);
          return;
        }
      }

      setStatusMsg("All set! Configuration saved locally.");
      setSaving(false);
      setTimeout(() => onClose(), 350);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Could not save setup configuration.");
      setSaving(false);
    }
  };

  return (
    <div
      className="backdrop backdrop--center"
      onClick={onClose}
      role="dialog"
      aria-modal="true"
      aria-label="DraftSage Quick Setup"
    >
      <div className="modal wizard-modal" onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <div className="wizard-title-group">
            <Sparkles size={17} style={{ color: "var(--gold-bright)" }} />
            <div>
              <h2>DraftSage Quick Setup</h2>
              <p className="wizard-subtitle">
                Works out of the box with OP.GG Instant Engine — optionally add Gemini AI or Riot ID below.
              </p>
            </div>
          </div>
          <button className="btn btn--ghost btn--icon" onClick={onClose} aria-label="Close setup wizard">
            <X size={16} />
          </button>
        </div>

        {/* Live System Readiness Strip */}
        <div className="wizard-readiness-bar">
          <span className="wizard-readiness-pill wizard-readiness-pill--ok">✓ Instant OP.GG Engine</span>
          <span className="wizard-readiness-pill wizard-readiness-pill--ok">✓ Read-Only LCU Sync</span>
          <span className={`wizard-readiness-pill ${aiReady ? "wizard-readiness-pill--ok" : ""}`}>
            {aiReady ? "✓ AI Upgrade Armed" : "○ AI Key Optional"}
          </span>
          <span
            className={`wizard-readiness-pill ${
              secretsStatus.riot_api_key_configured || riotApiKey.trim() ? "wizard-readiness-pill--ok" : ""
            }`}
          >
            {secretsStatus.riot_api_key_configured || riotApiKey.trim() ? "✓ Riot Mastery Linked" : "○ Riot ID Optional"}
          </span>
        </div>

        {/* Stepper Bar */}
        <div className="wizard-steps">
          <button
            className={`wizard-step-tab ${step === 1 ? "wizard-step-tab--active" : step > 1 ? "wizard-step-tab--done" : ""}`}
            onClick={() => setStep(1)}
          >
            <Cpu size={13} /> 1. AI Engine
          </button>
          <button
            className={`wizard-step-tab ${step === 2 ? "wizard-step-tab--active" : step > 2 ? "wizard-step-tab--done" : ""}`}
            onClick={() => setStep(2)}
          >
            <UserCheck size={13} /> 2. Riot Account (Optional)
          </button>
          <button
            className={`wizard-step-tab ${step === 3 ? "wizard-step-tab--active" : ""}`}
            onClick={() => setStep(3)}
          >
            <KeyRound size={13} /> 3. Alerts &amp; Preferences
          </button>
        </div>

        <div className="modal-body wizard-body">
          {statusMsg && (
            <div className="status-chip status-chip--live" style={{ borderRadius: 8, padding: "9px 12px" }}>
              <CheckCircle2 size={14} /> {statusMsg}
            </div>
          )}
          {errorMsg && (
            <div
              className="status-chip"
              style={{
                borderRadius: 8,
                padding: "9px 12px",
                borderColor: "var(--red-border)",
                background: "var(--red-soft)",
                color: "#fecaca",
              }}
            >
              {errorMsg}
            </div>
          )}

          {step === 1 && (
            <div className="wizard-panel">
              <div className="wizard-status-card">
                <div className="wizard-status-row">
                  <span>Primary: Antigravity CLI (<code>agy</code>)</span>
                  <span className={`pill ${agyHealth?.status === "ready" || agyHealth?.status === "active" ? "pill--good" : ""}`}>
                    {agyHealth?.status === "ready" || agyHealth?.status === "active" ? "Detected & Ready" : "Not detected (auto-skips)"}
                  </span>
                </div>
                <p className="field-hint">
                  If installed and signed in via <code>agy</code>, DraftSage uses your personal Antigravity quota first.
                </p>
              </div>

              <div className="field">
                <label htmlFor="wizard-agy-budget">Antigravity Soft Token Cap (switches to Gemini once reached)</label>
                <input
                  id="wizard-agy-budget"
                  type="number"
                  min={0}
                  step={10000}
                  value={antigravityBudget}
                  onChange={(e) =>
                    setAntigravityBudget(Math.max(0, Math.floor(Number(e.target.value) || 0)))
                  }
                />
              </div>

              <div className="field">
                <div className="wizard-label-row">
                  <label htmlFor="wizard-gemini-key">
                    Automatic Fallback: Gemini API Key{" "}
                    {secretsStatus.gemini_api_key_configured ? "(Already Saved)" : "(Optional)"}
                  </label>
                  <a
                    href="https://aistudio.google.com/app/api-keys"
                    target="_blank"
                    rel="noreferrer"
                    className="wizard-ext-link"
                  >
                    Get Key <ExternalLink size={11} />
                  </a>
                </div>
                <input
                  id="wizard-gemini-key"
                  type="password"
                  value={geminiApiKey}
                  onChange={(e) => setGeminiApiKey(e.target.value)}
                  placeholder={
                    secretsStatus.gemini_api_key_configured
                      ? "•••••••• (already configured — leave blank to keep)"
                      : "AIza... (uses Gemini Helium — 2x faster default; optional)"
                  }
                />
                <span className="field-hint">
                  Uses <strong>Gemini Helium</strong> (<code>gemini-helium</code>) by default for 2× faster draft
                  reads. Works out of the box with zero API keys via the OP.GG Instant Engine.{" "}
                  {geminiHealth?.reason ? `Status: ${geminiHealth.reason}` : ""}
                </span>
              </div>

              <label className="wizard-checkbox">
                <input
                  type="checkbox"
                  checked={enableLocalOllama}
                  onChange={(e) => setEnableLocalOllama(e.target.checked)}
                />
                Also enable local Ollama fallback (<code>http://localhost:11434/v1</code>)
              </label>
            </div>
          )}

          {step === 2 && (
            <div className="wizard-panel">
              <p className="comp-note" style={{ margin: 0 }}>
                DraftSage already prioritizes <strong>champion counters, OP.GG win rate, and 10-pick team synergy</strong>{" "}
                without any Riot key. Add your Riot ID &amp; key only if you also want your personal Mastery &amp; Match
                History as a secondary tie-breaker.
              </p>

              <div className="form-grid">
                <div className="field">
                  <label htmlFor="wizard-riot-name">Riot Game Name</label>
                  <input
                    id="wizard-riot-name"
                    value={gameName}
                    onChange={(e) => setGameName(e.target.value)}
                    placeholder="e.g. Faker"
                  />
                </div>
                <div className="field">
                  <label htmlFor="wizard-riot-tag">Tag Line (without #)</label>
                  <input
                    id="wizard-riot-tag"
                    value={tagLine}
                    onChange={(e) => setTagLine(e.target.value)}
                    placeholder="e.g. NA1"
                  />
                </div>
                <div className="field">
                  <label htmlFor="wizard-riot-platform">Platform / Server</label>
                  <select id="wizard-riot-platform" value={platform} onChange={(e) => setPlatform(e.target.value)}>
                    {PLATFORMS.map((p) => (
                      <option key={p} value={p}>
                        {p.toUpperCase()}
                      </option>
                    ))}
                  </select>
                </div>
                <div className="field">
                  <label htmlFor="wizard-riot-role">Main Role</label>
                  <select
                    id="wizard-riot-role"
                    value={role}
                    onChange={(e) => setRole(e.target.value as RoleName)}
                  >
                    {ROLES.map((r) => (
                      <option key={r} value={r}>
                        {r}
                      </option>
                    ))}
                  </select>
                </div>
              </div>

              <div className="field">
                <div className="wizard-label-row">
                  <label htmlFor="wizard-riot-key">
                    Riot API Key {secretsStatus.riot_api_key_configured ? "(Already Saved)" : "(Optional)"}
                  </label>
                  <a
                    href="https://developer.riotgames.com/"
                    target="_blank"
                    rel="noreferrer"
                    className="wizard-ext-link"
                  >
                    Riot Developer Portal <ExternalLink size={11} />
                  </a>
                </div>
                <input
                  id="wizard-riot-key"
                  type="password"
                  value={riotApiKey}
                  onChange={(e) => setRiotApiKey(e.target.value)}
                  placeholder={
                    secretsStatus.riot_api_key_configured
                      ? "•••••••• (already configured — leave blank to keep)"
                      : "RGAPI-..."
                  }
                />
              </div>

              <div className="wizard-status-card">
                <div className="wizard-status-row">
                  <span>Applying for a non-expiring Personal Key on Riot Portal?</span>
                  <button type="button" className="btn btn--ghost" style={{ padding: "4px 9px", fontSize: 11.5 }} onClick={handleCopyRiotDesc}>
                    {copiedDesc ? <Check size={12} /> : <Copy size={12} />}
                    {copiedDesc ? "Copied!" : "Copy Ready Description"}
                  </button>
                </div>
                <p className="field-hint">
                  Copies a Riot-compliant product summary listing all 4 read-only LCU endpoints and official Riot API routes.
                </p>
              </div>
            </div>
          )}

          {step === 3 && (
            <div className="wizard-panel">
              <div className="wizard-status-card">
                <div className="wizard-status-row">
                  <span>OP.GG Meta &amp; Priority Engine</span>
                  <span className="pill pill--good">Counters + Win Rate &gt; Tier &gt; Mastery</span>
                </div>
                <p className="field-hint">
                  Automatically connects to OP.GG&apos;s official MCP server and your running League Client (read-only) with zero extra setup.
                </p>
              </div>

              <label className="wizard-checkbox">
                <input type="checkbox" checked={autoPush} onChange={(e) => setAutoPush(e.target.checked)} />
                Automatically push instant advice + background AI upgrades on every turn
              </label>
              <label className="wizard-checkbox">
                <input type="checkbox" checked={soundAlerts} onChange={(e) => setSoundAlerts(e.target.checked)} />
                Play subtle audio chimes when turns open &amp; AI upgrades arrive
              </label>
              <label className="wizard-checkbox">
                <input
                  type="checkbox"
                  checked={desktopNotifs}
                  onChange={(e) => handleToggleDesktop(e.target.checked)}
                />
                Show OS desktop notification when alt-tabbed during Champion Select
              </label>
              <label className="wizard-checkbox">
                <input
                  type="checkbox"
                  checked={persistSecrets}
                  onChange={(e) => setPersistSecrets(e.target.checked)}
                />
                Save API keys locally in gitignored <code>.env</code> so you never need to re-enter them
              </label>
            </div>
          )}
        </div>

        <div className="modal-footer wizard-footer">
          <button className="btn btn--ghost" onClick={onClose}>
            Close
          </button>
          <div style={{ display: "flex", gap: 8 }}>
            {step > 1 && (
              <button className="btn" onClick={() => setStep((s) => (s === 3 ? 2 : 1))}>
                Back
              </button>
            )}
            {step < 3 && (
              <button className="btn" onClick={() => setStep((s) => (s === 1 ? 2 : 3))}>
                Next
              </button>
            )}
            <button
              id="wizard-save-btn"
              className="btn btn--primary"
              onClick={handleFinish}
              disabled={saving}
            >
              {saving ? "Saving..." : "Save & Apply"}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
