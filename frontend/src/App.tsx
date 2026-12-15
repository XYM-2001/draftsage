import {
  AlertTriangle,
  ArrowLeftRight,
  Bell,
  BellOff,
  Check,
  ChevronDown,
  ChevronRight,
  ChevronUp,
  Clock,
  Copy,
  Cpu,
  Crosshair,
  Keyboard,
  Plus,
  RefreshCw,
  Settings,
  ShieldCheck,
  Sparkles,
  TrendingUp,
  Volume2,
  VolumeX,
  X,
  Zap,
} from "lucide-react";
import { Suspense, lazy, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ChampionPortrait } from "./components/ChampionPortrait";
import { TeamRail } from "./components/TeamRail";

const ChampionPickerModal = lazy(() =>
  import("./components/ChampionPickerModal").then((m) => ({ default: m.ChampionPickerModal }))
);
const ComplianceModal = lazy(() =>
  import("./components/ComplianceModal").then((m) => ({ default: m.ComplianceModal }))
);
const MayhemInGameView = lazy(() =>
  import("./components/MayhemInGameView").then((m) => ({ default: m.MayhemInGameView }))
);
const OpggMetaView = lazy(() =>
  import("./components/OpggMetaView").then((m) => ({ default: m.OpggMetaView }))
);
const SettingsDrawer = lazy(() =>
  import("./components/SettingsDrawer").then((m) => ({ default: m.SettingsDrawer }))
);
const SetupWizardModal = lazy(() =>
  import("./components/SetupWizardModal").then((m) => ({ default: m.SetupWizardModal }))
);
import {
  api,
  buildWsUrl,
  formatProviderLabel,
  playAiReadyChime,
  playTurnChime,
  sendDesktopAiReadyNotification,
  sendDesktopTurnNotification,
} from "./lib/api";
import type {
  AppConfig,
  BootstrapPayload,
  ChampionCatalogItem,
  ComplianceAuditReport,
  DraftRecommendationResponse,
  DraftSlot,
  DraftState,
  FailoverEvent,
  LiveGameState,
  OpggMetaResponse,
  PlayerProfile,
  ProviderHealth,
  RoleName,
  SimulatorScenario,
} from "./types/draft";

const RIOT_FALLBACK_DISCLAIMER =
  "DraftSage isn't endorsed by Riot Games and doesn't reflect the views or opinions of Riot Games or anyone officially involved in producing or managing Riot Games properties. Riot Games, and all associated properties are trademarks or registered trademarks of Riot Games, Inc.";

const QUICK_ROLES: { id: RoleName; short: string }[] = [
  { id: "TOP", short: "TOP" },
  { id: "JUNGLE", short: "JGL" },
  { id: "MIDDLE", short: "MID" },
  { id: "BOTTOM", short: "BOT" },
  { id: "UTILITY", short: "SUP" },
];

type RecFilter = "all" | "winrate" | "comfort" | "counter" | "synergy";

interface ToastItem {
  id: number;
  message: string;
  tone: "info" | "success" | "warn";
}

interface AiPushNotice {
  providerLabel: string;
  model: string;
  turnType: "ban" | "pick";
  role: string;
  topPicks: string[];
  latencyMs: number;
}

function isAgenticRecommendation(rec: DraftRecommendationResponse | null | undefined): boolean {
  if (!rec || rec.is_preliminary) return false;
  return rec.provider_used !== "instant_opgg_engine" && rec.provider_used !== "statistical_fallback";
}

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

function formatGameflowStatus(phase: string | undefined, lcuConnected: boolean): {
  short: string;
  headline: string;
  detail: string;
} {
  if (!lcuConnected) {
    return {
      short: "Client Offline",
      headline: "Waiting for League of Legends Client",
      detail:
        "Launch League of Legends and DraftSage will automatically detect your Lobby, Queue, and Champion Select turns (read-only). Zero AI tokens are spent while waiting.",
    };
  }
  switch (phase) {
    case "ChampSelect":
      return {
        short: "Champion Select",
        headline: "Live Champion Select Connected",
        detail: "Tracking all 10 draft slots and bans in real time.",
      };
    case "Lobby":
      return {
        short: "In Lobby",
        headline: "League Client Connected — In Lobby",
        detail:
          "Armed and ready. DraftSage stays quiet in Lobby (0 AI tokens used) and will automatically push counter & win-rate advice the moment your Ban or Pick turn starts.",
      };
    case "Matchmaking":
      return {
        short: "In Queue",
        headline: "League Client Connected — In Queue (Matchmaking)",
        detail:
          "Searching for a match. DraftSage will automatically lock onto Champion Select as soon as queue pops.",
      };
    case "ReadyCheck":
      return {
        short: "Match Found",
        headline: "Match Found — Ready Check!",
        detail: "Accept the queue — DraftSage will attach automatically once Champion Select opens.",
      };
    case "InProgress":
    case "Reconnect":
      return {
        short: "In Game",
        headline: "Match In Progress",
        detail:
          "Good luck on the Rift! DraftSage stays idle during gameplay (zero AI tokens) and will automatically re-arm for your next draft.",
      };
    case "WaitingForStats":
    case "PreEndOfGame":
    case "EndOfGame":
      return {
        short: "Post-Game",
        headline: "Post-Game Screen",
        detail: "Match complete. Queue up again whenever you're ready — DraftSage is standing by.",
      };
    default:
      return {
        short: "Client Home",
        headline: "League Client Connected — Client Home",
        detail:
          "Connected to League of Legends (strictly read-only). Join a Lobby or start queue — DraftSage will auto-activate when Champion Select begins.",
      };
  }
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

  // Enhanced UX state
  const [appView, setAppView] = useState<"draft" | "mayhem_ingame">("draft");
  const [liveGame, setLiveGame] = useState<LiveGameState | null>(null);
  const [suggestedMayhemChamp, setSuggestedMayhemChamp] = useState<string>("Jinx");
  const [centerTab, setCenterTab] = useState<"advice" | "opgg_meta">("advice");
  const [recFilter, setRecFilter] = useState<RecFilter>("all");
  const [expandedCards, setExpandedCards] = useState<Record<string, boolean>>({});
  const [copiedChamp, setCopiedChamp] = useState<string>("");
  const [secondsLeft, setSecondsLeft] = useState<number>(0);
  const [toasts, setToasts] = useState<ToastItem[]>([]);

  // OP.GG Win-Rate Meta Leaderboard & Full Champion Picker Catalog
  const [opggMeta, setOpggMeta] = useState<OpggMetaResponse | null>(null);
  const [loadingOpggMeta, setLoadingOpggMeta] = useState(false);
  const [championCatalog, setChampionCatalog] = useState<ChampionCatalogItem[]>([]);
  const [pickerTarget, setPickerTarget] = useState<
    | { mode: "slot"; team: "my" | "their"; slot: DraftSlot }
    | { mode: "ban"; team: "my" | "their" }
    | { mode: "bench" }
    | null
  >(null);

  const [wsConnected, setWsConnected] = useState(false);
  const [loadingRec, setLoadingRec] = useState(false);
  const [refiningAi, setRefiningAi] = useState(false);
  const [aiPushNotice, setAiPushNotice] = useState<AiPushNotice | null>(null);
  const [aiFlashActive, setAiFlashActive] = useState(false);
  const [failoverAlert, setFailoverAlert] = useState<FailoverEvent | null>(null);
  const [soundEnabled, setSoundEnabled] = useState(true);
  const [desktopNotifsEnabled, setDesktopNotifsEnabled] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string>("");

  const [settingsOpen, setSettingsOpen] = useState(false);
  const [wizardOpen, setWizardOpen] = useState(false);
  const [complianceOpen, setComplianceOpen] = useState(false);
  const [complianceReport, setComplianceReport] = useState<ComplianceAuditReport | null>(null);
  const [loadingCompliance, setLoadingCompliance] = useState(false);

  const soundRef = useRef(soundEnabled);
  const desktopNotifsRef = useRef(desktopNotifsEnabled);
  const lastChimeKeyRef = useRef<string>("");
  const lastAiNotifiedAtRef = useRef<number>(0);
  const lastAutoOpenedMatchRef = useRef<string>("");
  const lastUnlockedSlotsRef = useRef<number>(0);
  const aiNoticeTimerRef = useRef<number | null>(null);
  const aiFlashTimerRef = useRef<number | null>(null);
  const navReqIdRef = useRef<number>(0);

  useEffect(() => {
    soundRef.current = soundEnabled;
  }, [soundEnabled]);

  useEffect(() => {
    desktopNotifsRef.current = desktopNotifsEnabled;
  }, [desktopNotifsEnabled]);

  useEffect(() => {
    return () => {
      if (aiNoticeTimerRef.current) window.clearTimeout(aiNoticeTimerRef.current);
      if (aiFlashTimerRef.current) window.clearTimeout(aiFlashTimerRef.current);
    };
  }, []);

  const pushToast = useCallback((message: string, tone: ToastItem["tone"] = "info") => {
    const id = Date.now() + Math.floor(Math.random() * 1000);
    setToasts((prev) => [...prev.slice(-2), { id, message, tone }]);
    window.setTimeout(() => {
      setToasts((prev) => prev.filter((t) => t.id !== id));
    }, 3200);
  }, []);

  const clearAiPushNotice = useCallback(() => {
    if (aiNoticeTimerRef.current) {
      window.clearTimeout(aiNoticeTimerRef.current);
      aiNoticeTimerRef.current = null;
    }
    setAiPushNotice(null);
  }, []);

  const triggerAgenticAiNotice = useCallback(
    (rec: DraftRecommendationResponse) => {
      const providerLabel = formatProviderLabel(rec.provider_used);
      const topPicks = rec.recommendations.slice(0, 3).map((r) => r.champion_name);
      const actionLabel = rec.turn_type === "ban" ? "Bans" : "Picks";

      setAiPushNotice({
        providerLabel,
        model: rec.model_used,
        turnType: rec.turn_type,
        role: rec.role,
        topPicks,
        latencyMs: rec.latency_ms,
      });

      if (aiNoticeTimerRef.current) window.clearTimeout(aiNoticeTimerRef.current);
      aiNoticeTimerRef.current = window.setTimeout(() => {
        setAiPushNotice(null);
        aiNoticeTimerRef.current = null;
      }, 7500);

      setAiFlashActive(true);
      if (aiFlashTimerRef.current) window.clearTimeout(aiFlashTimerRef.current);
      aiFlashTimerRef.current = window.setTimeout(() => {
        setAiFlashActive(false);
        aiFlashTimerRef.current = null;
      }, 1800);

      pushToast(
        `AI Agent pushed ${actionLabel} (${providerLabel}): ${topPicks.join(" · ") || rec.role}`,
        "success"
      );
      if (soundRef.current) playAiReadyChime();
      if (desktopNotifsRef.current) sendDesktopAiReadyNotification(rec);
    },
    [pushToast]
  );

  const copyChampionName = useCallback(
    async (name: string) => {
      try {
        await navigator.clipboard.writeText(name);
      } catch {
        // Fallback when clipboard permission is unavailable
      }
      setCopiedChamp(name);
      pushToast(`Copied "${name}" — paste in League Client search`, "success");
      window.setTimeout(() => setCopiedChamp((prev) => (prev === name ? "" : prev)), 1500);
    },
    [pushToast]
  );

  // Visibility-aware 1s countdown timer (0 React renders while idle or tabbed into fullscreen LoL)
  useEffect(() => {
    const targetMs = draft?.is_my_turn && draft.time_left_ms ? draft.time_left_ms : 0;
    const deadline = Date.now() + targetMs;
    const syncRemaining = () => {
      const next = targetMs > 0 ? Math.max(0, Math.ceil((deadline - Date.now()) / 1000)) : 0;
      setSecondsLeft((prev) => (prev === next ? prev : next));
    };
    const initTimer = window.setTimeout(syncRemaining, 0);
    if (targetMs <= 0) {
      return () => window.clearTimeout(initTimer);
    }
    const interval = window.setInterval(() => {
      if (!document.hidden) syncRemaining();
    }, 1000);
    const onVisibility = () => {
      if (!document.hidden) syncRemaining();
    };
    document.addEventListener("visibilitychange", onVisibility);
    return () => {
      window.clearTimeout(initTimer);
      window.clearInterval(interval);
      document.removeEventListener("visibilitychange", onVisibility);
    };
  }, [draft?.draft_fingerprint, draft?.time_left_ms, draft?.is_my_turn]);

  // Bootstrap initial state, full champion catalog & first recommendation (only if already in an active turn)
  useEffect(() => {
    let mounted = true;
    (async () => {
      try {
        const [data, champsRes] = await Promise.all([api.bootstrap(), api.getChampions()]);
        if (!mounted) return;
        setConfig(data.config);
        setSecretsStatus(data.secrets_status);
        setProviders(data.providers);
        setProfile(data.player_profile);
        setDraft(data.draft_state);
        if (data.live_game) {
          setLiveGame(data.live_game);
          if (data.live_game.in_game && data.live_game.is_mayhem) {
            setAppView("mayhem_ingame");
          }
        }
        if (data.suggested_mayhem_champion) {
          setSuggestedMayhemChamp(data.suggested_mayhem_champion);
        }
        setScenarios(data.simulator_scenarios);
        setChampionCatalog(champsRes.champions);
        setSoundEnabled(data.config.notifications.sound_alerts);
        setDesktopNotifsEnabled(data.config.notifications.browser_notifications);
        if (data.legal_disclaimer) setLegalDisclaimer(data.legal_disclaimer);

        if (data.latest_recommendation) {
          if (isAgenticRecommendation(data.latest_recommendation)) {
            lastAiNotifiedAtRef.current = data.latest_recommendation.generated_at;
          }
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
        if (mounted) {
          setErrorMsg(err instanceof Error ? err.message : "Unable to connect to DraftSage backend.");
        }
      }
    })();
    return () => {
      mounted = false;
    };
  }, []);

  // Manual OP.GG Win-Rate Meta refresh handler
  const loadOpggMeta = useCallback(
    async (role?: string, forceRefresh = false, gameMode?: string) => {
      setLoadingOpggMeta(true);
      try {
        const res = await api.getOpggMeta(role, forceRefresh, gameMode);
        setOpggMeta(res);
      } catch (err) {
        pushToast(err instanceof Error ? err.message : "Could not load OP.GG meta", "warn");
      } finally {
        setLoadingOpggMeta(false);
      }
    },
    [pushToast]
  );

  useEffect(() => {
    if (centerTab !== "opgg_meta") return;
    let cancelled = false;
    (async () => {
      setOpggMeta(null);
      setLoadingOpggMeta(true);
      try {
        const res = await api.getOpggMeta(draft?.local_role, false, draft?.game_mode);
        if (!cancelled) setOpggMeta(res);
      } catch {
        // ignore transient fetch failure on tab switch
      } finally {
        if (!cancelled) setLoadingOpggMeta(false);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [centerTab, draft?.local_role, draft?.game_mode, config?.opgg.ranking_priority]);

  // Live WebSocket subscription with keep-alive ping & exponential backoff reconnect
  useEffect(() => {
    let ws: WebSocket | null = null;
    let reconnectTimer: number | null = null;
    let pingTimer: number | null = null;
    let reconnectDelayMs = 1500;
    let disposed = false;

    const connect = () => {
      if (disposed) return;
      ws = new WebSocket(buildWsUrl());
      ws.onopen = () => {
        setWsConnected(true);
        reconnectDelayMs = 1500;
        if (pingTimer) window.clearInterval(pingTimer);
        pingTimer = window.setInterval(() => {
          if (ws && ws.readyState === WebSocket.OPEN) {
            ws.send("ping");
          }
        }, 45_000);
      };
      ws.onclose = () => {
        setWsConnected(false);
        if (pingTimer) {
          window.clearInterval(pingTimer);
          pingTimer = null;
        }
        if (!disposed) {
          const delay = reconnectDelayMs;
          reconnectDelayMs = Math.min(reconnectDelayMs * 2, 15_000);
          reconnectTimer = window.setTimeout(connect, delay);
        }
      };
      ws.onmessage = (event) => {
        try {
          const msg = JSON.parse(event.data);
          switch (msg.type) {
            case "draft_state": {
              const nextDraft = msg.payload as DraftState;
              setDraft(nextDraft);
              const selfChamp = nextDraft.my_team.find((s) => s.is_self && s.champion_name)?.champion_name;
              if (selfChamp) setSuggestedMayhemChamp(selfChamp);
              if (nextDraft.source === "lcu" && nextDraft.gameflow_phase === "ChampSelect") {
                setAppView("draft");
              }
              setRecommendation((prev) =>
                prev && prev.game_mode && nextDraft.game_mode && prev.game_mode !== nextDraft.game_mode
                  ? null
                  : prev
              );
              break;
            }
            case "live_game_state": {
              const nextLive = msg.payload as LiveGameState;
              setLiveGame(nextLive);
              if (nextLive.in_game && nextLive.champion_name) {
                setSuggestedMayhemChamp(nextLive.champion_name);
                if (nextLive.is_mayhem) {
                  const matchKey = `${nextLive.champion_name}:${nextLive.normalized_mode}`;
                  if (lastAutoOpenedMatchRef.current !== matchKey) {
                    lastAutoOpenedMatchRef.current = matchKey;
                    lastUnlockedSlotsRef.current = nextLive.unlocked_augment_slots;
                    setAppView("mayhem_ingame");
                    pushToast(
                      `Live ARAM: Mayhem detected (${nextLive.champion_name}) — In-Game Augment Advisor ready`,
                      "success"
                    );
                  } else if (
                    nextLive.unlocked_augment_slots > lastUnlockedSlotsRef.current &&
                    nextLive.current_augment_milestone > 0
                  ) {
                    lastUnlockedSlotsRef.current = nextLive.unlocked_augment_slots;
                    pushToast(
                      `Level ${nextLive.current_augment_milestone} Augment Unlocked (${nextLive.champion_name}) — Ready to choose!`,
                      "success"
                    );
                    if (soundRef.current) playTurnChime("pick");
                  }
                }
              } else if (!nextLive.in_game) {
                lastAutoOpenedMatchRef.current = "";
                lastUnlockedSlotsRef.current = 0;
              }
              break;
            }
            case "recommendation_loading":
              setRefiningAi(true);
              setRecommendation((prev) => {
                if (!prev) setLoadingRec(true);
                return prev;
              });
              break;
            case "recommendation_cleared":
              setRecommendation(null);
              setLoadingRec(false);
              setRefiningAi(false);
              clearAiPushNotice();
              lastChimeKeyRef.current = "";
              break;
            case "recommendation_error": {
              const detail = (msg.payload as { detail?: string })?.detail || "Recommendation failed.";
              setLoadingRec(false);
              setRefiningAi(false);
              setErrorMsg(detail);
              pushToast(detail, "warn");
              break;
            }
            case "ai_refinement_stopped":
              setLoadingRec(false);
              setRefiningAi(false);
              break;
            case "recommendation_pushed": {
              const rec = msg.payload as DraftRecommendationResponse;
              const isPrelim = Boolean(rec.is_preliminary);
              const isAgenticAi = isAgenticRecommendation(rec);
              setRecommendation(rec);
              setLoadingRec(false);
              setRefiningAi(isPrelim);
              setErrorMsg("");
              if (isPrelim) {
                clearAiPushNotice();
              } else {
                setExpandedCards({});
              }
              if (isAgenticAi) {
                if (rec.generated_at !== lastAiNotifiedAtRef.current) {
                  lastAiNotifiedAtRef.current = rec.generated_at;
                  triggerAgenticAiNotice(rec);
                }
              } else if (rec.auto_pushed) {
                const chimeKey = `${rec.turn_type}:${rec.role}:${rec.board_picks_considered?.enemies_revealed?.join(",") || ""}:${rec.board_picks_considered?.bans?.join(",") || ""}`;
                if (lastChimeKeyRef.current !== chimeKey) {
                  lastChimeKeyRef.current = chimeKey;
                  if (soundRef.current) playTurnChime(rec.turn_type);
                  if (desktopNotifsRef.current) sendDesktopTurnNotification(rec);
                }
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
                pushToast(`LLM Failover: ${evt.from_provider} → ${evt.to_provider}`, "warn");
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
      if (pingTimer) window.clearInterval(pingTimer);
      ws?.close();
    };
  }, [clearAiPushNotice, pushToast, triggerAgenticAiNotice]);

  const applyRestRecommendation = useCallback(
    (rec: DraftRecommendationResponse | null) => {
      if (!rec) {
        clearAiPushNotice();
        setRecommendation(null);
        setRefiningAi(false);
        return;
      }
      if (rec.is_preliminary) {
        clearAiPushNotice();
      } else if (isAgenticRecommendation(rec) && rec.generated_at !== lastAiNotifiedAtRef.current) {
        lastAiNotifiedAtRef.current = rec.generated_at;
        triggerAgenticAiNotice(rec);
      }
      setRecommendation((prev) => {
        // Never let an earlier preliminary HTTP response overwrite a finalized AI answer already pushed via WS
        if (
          prev &&
          !prev.is_preliminary &&
          rec.is_preliminary &&
          prev.generated_at >= rec.generated_at
        ) {
          return prev;
        }
        setRefiningAi(Boolean(rec.is_preliminary));
        return rec;
      });
    },
    [clearAiPushNotice, triggerAgenticAiNotice]
  );

  const handleRefreshAdvice = useCallback(
    async (turnOverride?: "ban" | "pick") => {
      const reqId = ++navReqIdRef.current;
      setLoadingRec(true);
      setErrorMsg("");
      try {
        const rec = await api.recommend(turnOverride);
        if (reqId !== navReqIdRef.current) return;
        applyRestRecommendation(rec);
      } catch (err) {
        if (reqId !== navReqIdRef.current) return;
        const msg = err instanceof Error ? err.message : "Failed to generate recommendations.";
        setErrorMsg(msg);
        pushToast(msg, "warn");
      } finally {
        if (reqId === navReqIdRef.current) setLoadingRec(false);
      }
    },
    [applyRestRecommendation, pushToast]
  );

  const handleScenarioChange = async (scenarioId: string) => {
    const reqId = ++navReqIdRef.current;
    setAppView("draft");
    setActiveScenario(scenarioId);
    setRecFilter("all");
    setLoadingRec(true);
    setErrorMsg("");
    try {
      const res = await api.selectScenario(scenarioId, 0, true);
      if (reqId !== navReqIdRef.current) return;
      setDraft(res.draft_state);
      const selfChamp = res.draft_state.my_team.find((s) => s.is_self && s.champion_name)?.champion_name;
      if (selfChamp) setSuggestedMayhemChamp(selfChamp);
      if (res.latest_recommendation) applyRestRecommendation(res.latest_recommendation);
    } catch (err) {
      if (reqId !== navReqIdRef.current) return;
      const msg = err instanceof Error ? err.message : "Failed to load simulator scenario.";
      setErrorMsg(msg);
      pushToast(msg, "warn");
    } finally {
      if (reqId === navReqIdRef.current) setLoadingRec(false);
    }
  };

  const handleNextTurn = useCallback(async () => {
    const reqId = ++navReqIdRef.current;
    setLoadingRec(true);
    setErrorMsg("");
    try {
      const res = await api.stepSimulator("next");
      if (reqId !== navReqIdRef.current) return;
      setDraft(res.draft_state);
      if (res.latest_recommendation) applyRestRecommendation(res.latest_recommendation);
    } catch (err) {
      if (reqId !== navReqIdRef.current) return;
      const msg = err instanceof Error ? err.message : "Failed to advance simulator turn.";
      setErrorMsg(msg);
      pushToast(msg, "warn");
    } finally {
      if (reqId === navReqIdRef.current) setLoadingRec(false);
    }
  }, [applyRestRecommendation, pushToast]);

  const handleReturnToLive = useCallback(async () => {
    const reqId = ++navReqIdRef.current;
    setAppView("draft");
    setRecFilter("all");
    setLoadingRec(true);
    setErrorMsg("");
    try {
      const res = await api.returnToLive();
      if (reqId !== navReqIdRef.current) return;
      setDraft(res.draft_state);
      applyRestRecommendation(res.latest_recommendation);
      pushToast(
        res.draft_state.lcu_connected
          ? `Synced with League Client (${res.draft_state.gameflow_phase})`
          : "Live Client Sync active — waiting for League of Legends",
        "info"
      );
    } catch (err) {
      if (reqId !== navReqIdRef.current) return;
      const msg = err instanceof Error ? err.message : "Failed to sync League Client status.";
      setErrorMsg(msg);
      pushToast(msg, "warn");
    } finally {
      if (reqId === navReqIdRef.current) setLoadingRec(false);
    }
  }, [applyRestRecommendation, pushToast]);

  const handleOpenMayhemInGame = useCallback(() => {
    const selfChamp = draft?.my_team.find((s) => s.is_self && s.champion_name)?.champion_name;
    if (selfChamp) setSuggestedMayhemChamp(selfChamp);
    setAppView("mayhem_ingame");
  }, [draft]);

  const handleQuickRoleSwitch = async (role: RoleName) => {
    const reqId = ++navReqIdRef.current;
    setLoadingRec(true);
    setErrorMsg("");
    try {
      const res = await api.switchRole(role, true);
      if (reqId !== navReqIdRef.current) return;
      setDraft(res.draft_state);
      if (res.latest_recommendation) applyRestRecommendation(res.latest_recommendation);
      pushToast(`Switched lane to ${role}`, "info");
    } catch (err) {
      if (reqId !== navReqIdRef.current) return;
      const msg = err instanceof Error ? err.message : "Failed to switch lane.";
      setErrorMsg(msg);
      pushToast(msg, "warn");
    } finally {
      if (reqId === navReqIdRef.current) setLoadingRec(false);
    }
  };

  const handlePickerSelect = async (championName: string) => {
    if (!pickerTarget) return;
    const target = pickerTarget;
    setPickerTarget(null);
    setLoadingRec(true);
    setErrorMsg("");
    try {
      if (target.mode === "slot") {
        const res = await api.editBoardSlot({
          team: target.team,
          cell_id: target.slot.cell_id,
          champion_name: championName,
          as_hover: false,
          auto_recommend: true,
        });
        setDraft(res.draft_state);
        if (res.latest_recommendation) applyRestRecommendation(res.latest_recommendation);
        pushToast(
          championName
            ? `Locked ${championName} on ${target.slot.display_label} — recalculated all picks`
            : `Cleared ${target.slot.display_label}`,
          "info"
        );
      } else if (target.mode === "bench" && championName) {
        const res = await api.editBoardBench({
          champion_name: championName,
          action: "add",
          auto_recommend: true,
        });
        setDraft(res.draft_state);
        if (res.latest_recommendation) applyRestRecommendation(res.latest_recommendation);
        pushToast(`Added ${championName} to ARAM Bench — recalculated pool`, "info");
      } else if (target.mode === "ban" && championName) {
        const res = await api.editBoardBan({
          team: target.team,
          champion_name: championName,
          action: "add",
          auto_recommend: true,
        });
        setDraft(res.draft_state);
        if (res.latest_recommendation) applyRestRecommendation(res.latest_recommendation);
        pushToast(`Added ban: ${championName}`, "info");
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Failed to update draft board.";
      setErrorMsg(msg);
      pushToast(msg, "warn");
    } finally {
      setLoadingRec(false);
    }
  };

  const handleBenchSwap = async (championName: string) => {
    setLoadingRec(true);
    setErrorMsg("");
    try {
      const res = await api.editBoardBench({
        champion_name: championName,
        action: "swap_self",
        auto_recommend: true,
      });
      setDraft(res.draft_state);
      if (res.latest_recommendation) applyRestRecommendation(res.latest_recommendation);
      pushToast(`Swapped to ${championName} from Bench`, "success");
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Failed to swap bench champion.";
      setErrorMsg(msg);
      pushToast(msg, "warn");
    } finally {
      setLoadingRec(false);
    }
  };

  const handleRemoveBench = async (championName: string) => {
    setLoadingRec(true);
    setErrorMsg("");
    try {
      const res = await api.editBoardBench({
        champion_name: championName,
        action: "remove",
        auto_recommend: true,
      });
      setDraft(res.draft_state);
      if (res.latest_recommendation) applyRestRecommendation(res.latest_recommendation);
      pushToast(`Removed ${championName} from Bench`, "info");
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Failed to remove bench champion.";
      setErrorMsg(msg);
      pushToast(msg, "warn");
    } finally {
      setLoadingRec(false);
    }
  };

  const handleRemoveBan = async (team: "my" | "their", championName: string) => {
    setLoadingRec(true);
    setErrorMsg("");
    try {
      const res = await api.editBoardBan({
        team,
        champion_name: championName,
        action: "remove",
        auto_recommend: true,
      });
      setDraft(res.draft_state);
      if (res.latest_recommendation) applyRestRecommendation(res.latest_recommendation);
      pushToast(`Removed ban: ${championName}`, "info");
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Failed to remove ban.";
      setErrorMsg(msg);
      pushToast(msg, "warn");
    } finally {
      setLoadingRec(false);
    }
  };

  const handleToggleSimulatedFailover = async () => {
    if (!config) return;
    const nextVal = !config.llm.simulate_antigravity_exhausted;
    try {
      const res = await api.simulateExhaustion(nextVal);
      setConfig((prev) =>
        prev
          ? { ...prev, llm: { ...prev.llm, simulate_antigravity_exhausted: res.simulate_antigravity_exhausted } }
          : prev
      );
      setProviders(res.providers);
      if (nextVal) {
        await handleRefreshAdvice();
      } else {
        setFailoverAlert(null);
        pushToast("Antigravity provider quota restored", "success");
      }
    } catch (err) {
      pushToast(err instanceof Error ? err.message : "Failed to toggle failover test", "warn");
    }
  };

  const handleToggleDesktopAlerts = async () => {
    const nextVal = !desktopNotifsEnabled;
    if (nextVal && typeof Notification !== "undefined" && Notification.permission === "default") {
      try {
        const perm = await Notification.requestPermission();
        if (perm !== "granted") {
          pushToast("Browser desktop notification permission not granted", "warn");
          return;
        }
      } catch {
        // ignore
      }
    }
    setDesktopNotifsEnabled(nextVal);
    setConfig((prev) =>
      prev
        ? { ...prev, notifications: { ...prev.notifications, browser_notifications: nextVal } }
        : prev
    );
    void api.updateConfig({ notifications: { browser_notifications: nextVal } }).catch(() => {});
    pushToast(nextVal ? "Desktop turn alerts enabled" : "Desktop turn alerts muted", "info");
  };

  const handleToggleSoundAlerts = () => {
    const nextVal = !soundEnabled;
    setSoundEnabled(nextVal);
    setConfig((prev) =>
      prev ? { ...prev, notifications: { ...prev.notifications, sound_alerts: nextVal } } : prev
    );
    void api.updateConfig({ notifications: { sound_alerts: nextVal } }).catch(() => {});
  };

  const openCompliance = async () => {
    setComplianceOpen(true);
    setLoadingCompliance(true);
    try {
      const report = await api.getComplianceReport();
      setComplianceReport(report);
    } catch (err) {
      pushToast(err instanceof Error ? err.message : "Failed to run compliance check", "warn");
    } finally {
      setLoadingCompliance(false);
    }
  };

  const handleSaveConfig = async (patch: Parameters<typeof api.updateConfig>[0]) => {
    const prevOpgg = config?.opgg;
    const res = await api.updateConfig(patch);
    setConfig(res.config);
    setSecretsStatus(res.secrets_status);
    setProviders(res.providers);
    setSoundEnabled(res.config.notifications.sound_alerts);
    setDesktopNotifsEnabled(res.config.notifications.browser_notifications);
    pushToast("Settings saved locally", "success");

    const opggChanged =
      Boolean(patch.opgg) &&
      (!prevOpgg ||
        prevOpgg.ranking_priority !== res.config.opgg.ranking_priority ||
        prevOpgg.min_pick_rate !== res.config.opgg.min_pick_rate ||
        prevOpgg.tier !== res.config.opgg.tier);
    if (opggChanged && (draft?.source === "simulator" || draft?.gameflow_phase === "ChampSelect")) {
      void handleRefreshAdvice();
    }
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
    pushToast(`Synced Riot profile: ${synced.riot_id}`, "success");
  };

  const handleResetProviders = async () => {
    try {
      const res = await api.resetProviders();
      setProviders(res.providers);
      setFailoverAlert(null);
      setConfig((prev) =>
        prev ? { ...prev, llm: { ...prev.llm, simulate_antigravity_exhausted: false } } : prev
      );
      pushToast("Reset LLM cooldowns and token counters", "info");
    } catch (err) {
      pushToast(err instanceof Error ? err.message : "Failed to reset providers", "warn");
    }
  };

  const inActiveDraft = Boolean(
    draft && (draft.source === "simulator" || draft.gameflow_phase === "ChampSelect")
  );
  const inSimulator = draft?.source === "simulator";
  const isAramMode = draft?.game_mode === "aram" || draft?.game_mode === "aram_mayhem";
  const isMayhemMode = draft?.game_mode === "aram_mayhem";
  const modeLabel = isMayhemMode ? "ARAM: Mayhem" : isAramMode ? "ARAM" : "Draft";
  const benchChampions = useMemo(() => draft?.bench_champions ?? [], [draft?.bench_champions]);

  const filteredRecommendations = useMemo(() => {
    const recs = recommendation?.recommendations ?? [];
    if (recFilter === "all") return recs;
    if (recFilter === "winrate") {
      return [...recs].sort((a, b) => b.meta_win_rate - a.meta_win_rate);
    }
    if (recFilter === "comfort") {
      const m = recs.filter((r) => r.personal_games > 0 || r.tag.toLowerCase().includes("comfort"));
      return m.length ? m : recs;
    }
    if (recFilter === "counter") {
      const m = recs.filter((r) => r.matchup_delta > 0 || r.tag.toLowerCase().includes("counter"));
      return m.length ? m : recs;
    }
    if (recFilter === "synergy") {
      const m = recs.filter((r) => r.tag.toLowerCase().includes("synergy") || r.synergy_notes.length > 0);
      return m.length ? m : recs;
    }
    return recs;
  }, [recommendation, recFilter]);

  // Global keyboard shortcuts for zero-friction 30-second draft execution
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") {
        if (e.key === "Escape") {
          setPickerTarget(null);
          setSettingsOpen(false);
          setWizardOpen(false);
          setComplianceOpen(false);
        }
        return;
      }
      if (e.metaKey || e.ctrlKey || e.altKey) return;

      if (e.key === "Escape") {
        setPickerTarget(null);
        setSettingsOpen(false);
        setWizardOpen(false);
        setComplianceOpen(false);
      } else if (e.key === ",") {
        e.preventDefault();
        setSettingsOpen(true);
      } else if (appView !== "draft") {
        return;
      } else if ((e.key === "r" || e.key === "R") && inActiveDraft) {
        e.preventDefault();
        handleRefreshAdvice();
      } else if ((e.key === "b" || e.key === "B") && inActiveDraft && !isAramMode) {
        e.preventDefault();
        handleRefreshAdvice("ban");
      } else if ((e.key === "p" || e.key === "P") && inActiveDraft && !isAramMode) {
        e.preventDefault();
        handleRefreshAdvice("pick");
      } else if ((e.key === "n" || e.key === "N") && inSimulator && !isAramMode) {
        e.preventDefault();
        handleNextTurn();
      } else if (["1", "2", "3", "4"].includes(e.key) && filteredRecommendations.length > 0) {
        const idx = Number(e.key) - 1;
        const targetRec = filteredRecommendations[idx];
        if (targetRec) {
          e.preventDefault();
          copyChampionName(targetRec.champion_name);
        }
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [appView, inActiveDraft, inSimulator, isAramMode, filteredRecommendations, handleRefreshAdvice, handleNextTurn, copyChampionName]);

  const activeProvider = useMemo(
    () =>
      providers.find((p) => p.provider_id === recommendation?.provider_used) ||
      providers.find((p) => p.status === "active") ||
      providers.find((p) => p.status === "ready"),
    [providers, recommendation]
  );

  const unavailableNames = useMemo(() => {
    const set = new Set<string>();
    if (!draft) return set;
    draft.my_bans.forEach((b) => b.champion_name && set.add(b.champion_name.toLowerCase()));
    draft.their_bans.forEach((b) => b.champion_name && set.add(b.champion_name.toLowerCase()));
    draft.my_team.forEach((s) => {
      if (isAramMode && s.is_self) return;
      if (s.champion_name) set.add(s.champion_name.toLowerCase());
    });
    draft.their_team.forEach((s) => s.champion_name && set.add(s.champion_name.toLowerCase()));
    return set;
  }, [draft, isAramMode]);

  const benchUnavailableNames = useMemo(() => {
    const set = new Set<string>(unavailableNames);
    if (!draft) return set;
    draft.my_team.forEach((s) => s.champion_name && set.add(s.champion_name.toLowerCase()));
    benchChampions.forEach((b) => b.champion_name && set.add(b.champion_name.toLowerCase()));
    return set;
  }, [unavailableNames, draft, benchChampions]);

  const turnBannerClass = draft?.is_my_turn
    ? draft.turn_action_type === "ban"
      ? "panel turn-banner turn-banner--ban"
      : "panel turn-banner turn-banner--pick"
    : "panel turn-banner";

  const timerPct = draft?.is_my_turn
    ? Math.min(100, Math.max(4, (secondsLeft / (isAramMode ? 60 : 30)) * 100))
    : 0;
  const isUrgent = draft?.is_my_turn && secondsLeft > 0 && secondsLeft <= 10;

  const alliesConsidered =
    (recommendation?.board_picks_considered.allies_locked?.length ?? 0) +
    (recommendation?.board_picks_considered.allies_hovered?.length ?? 0);
  const enemiesConsidered = recommendation?.board_picks_considered.enemies_revealed?.length ?? 0;
  const bansConsidered = recommendation?.board_picks_considered.bans?.length ?? 0;
  const benchConsidered = recommendation?.board_picks_considered.bench?.length ?? benchChampions.length;
  const laneRead = recommendation?.lane_matchup_read;

  const liveStatus = formatGameflowStatus(draft?.gameflow_phase, Boolean(draft?.lcu_connected));

  return (
    <div className="app-shell">
      {/* Top Header Bar */}
      <header className="header-bar">
        <div className="brand-group">
          <div className="brand-emblem" aria-hidden="true">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none">
              <path d="M12 2L20 6.5V17.5L12 22L4 17.5V6.5L12 2Z" stroke="currentColor" strokeWidth="1.8" />
              <path d="M12 7L16 12L12 17L8 12L12 7Z" fill="currentColor" opacity="0.9" />
            </svg>
          </div>
          <div>
            <h1 className="brand-title">DraftSage</h1>
            <div className="brand-subtitle">Live Draft · ARAM · Mayhem</div>
          </div>
        </div>

        {/* Clean 1-Click Mode Switcher */}
        <nav className="mode-nav-group" aria-label="Mode Switcher">
          <button
            type="button"
            className={`mode-nav-btn ${
              appView === "draft" && !inSimulator ? "mode-nav-btn--active mode-nav-btn--live" : ""
            }`}
            onClick={handleReturnToLive}
            disabled={loadingRec}
            title={
              draft?.lcu_connected
                ? `Connected to League Client (${draft.gameflow_phase})`
                : "Sync with live League of Legends Client"
            }
          >
            <span className="status-dot" />
            {draft?.lcu_connected && !inSimulator ? `Live · ${liveStatus.short}` : "Live Client"}
          </button>
          <button
            type="button"
            className={`mode-nav-btn ${
              appView === "draft" && inSimulator && !isAramMode ? "mode-nav-btn--active" : ""
            }`}
            onClick={() =>
              handleScenarioChange(
                activeScenario.startsWith("aram") ? "bot_guess_enemy_adc" : activeScenario
              )
            }
            disabled={loadingRec}
            title="Practice Summoner's Rift Draft (Counters, Lane Guess & Duo Synergy)"
          >
            Draft
          </button>
          <button
            type="button"
            className={`mode-nav-btn ${
              appView === "draft" && inSimulator && draft?.game_mode === "aram"
                ? "mode-nav-btn--active"
                : ""
            }`}
            onClick={() => handleScenarioChange("aram_bench_swap")}
            disabled={loadingRec}
            title="Practice Classic ARAM Shared Bench Swaps"
          >
            ARAM
          </button>
          <button
            type="button"
            className={`mode-nav-btn ${
              appView === "draft" && inSimulator && isMayhemMode
                ? "mode-nav-btn--active mode-nav-btn--mayhem"
                : ""
            }`}
            onClick={() => handleScenarioChange("aram_mayhem_augments")}
            disabled={loadingRec}
            title="Practice ARAM: Mayhem Bench & Target Augments"
          >
            Mayhem
          </button>
          <button
            id="nav-mayhem-ingame-btn"
            type="button"
            className={`mode-nav-btn ${
              appView === "mayhem_ingame" ? "mode-nav-btn--active mode-nav-btn--mayhem" : ""
            }`}
            onClick={handleOpenMayhemInGame}
            title="In-Game ARAM: Mayhem Live OP.GG Augment & Refresh Advisor (Zero-LLM)"
          >
            {liveGame?.in_game && <span className="status-dot" />}
            In-Game Augments
          </button>
        </nav>

        <div className="header-controls">
          <button
            id="provider-status-pill"
            className={`status-chip ${config?.llm.simulate_antigravity_exhausted ? "status-chip--failover" : ""}`}
            onClick={() => setSettingsOpen(true)}
            title="Configure LLM provider priority and Antigravity -> Gemini API failover"
          >
            <Cpu size={13} />
            <span>{activeProvider?.display_name.split(" (")[0] ?? "Instant Engine"}</span>
            {wsConnected && <span className="mono" style={{ opacity: 0.65 }}>· WS</span>}
          </button>

          <button
            id="open-compliance-btn"
            className="btn btn--emerald"
            style={{ padding: "6px 10px", fontSize: 12 }}
            onClick={openCompliance}
            title="View automated 12/12 Riot Games Compliance Audit"
          >
            <ShieldCheck size={14} /> Riot Safe
          </button>

          <div className="toolbar-icon-group">
            <button
              id="toggle-desktop-notifs-btn"
              className={`btn btn--ghost btn--icon ${desktopNotifsEnabled ? "btn--icon-active" : ""}`}
              onClick={handleToggleDesktopAlerts}
              title={
                desktopNotifsEnabled
                  ? "Mute OS desktop turn & AI Agent push alerts"
                  : "Enable OS desktop turn & AI Agent push alerts"
              }
              aria-label="Toggle desktop notifications"
            >
              {desktopNotifsEnabled ? <Bell size={14} /> : <BellOff size={14} />}
            </button>

            <button
              id="toggle-sound-btn"
              className={`btn btn--ghost btn--icon ${soundEnabled ? "btn--icon-active" : ""}`}
              onClick={handleToggleSoundAlerts}
              title={
                soundEnabled
                  ? "Mute turn & AI Agent ready chimes"
                  : "Enable turn & AI Agent ready chimes"
              }
              aria-label="Toggle audio alerts"
            >
              {soundEnabled ? <Volume2 size={14} /> : <VolumeX size={14} />}
            </button>
          </div>

          <button
            id="open-wizard-btn"
            className={`btn ${
              !secretsStatus.gemini_api_key_configured &&
              activeProvider?.provider_id === "statistical_fallback"
                ? "btn--primary"
                : ""
            }`}
            style={{ padding: "6px 11px", fontSize: 12 }}
            onClick={() => setWizardOpen(true)}
            title="Fast setup for Gemini AI key, Riot ID, and turn alerts"
          >
            <Sparkles size={13} /> Setup
          </button>

          <button
            id="open-settings-btn"
            className="btn btn--ghost btn--icon"
            onClick={() => setSettingsOpen(true)}
            title="Advanced Settings (Shortcut: ,)"
            aria-label="Settings"
          >
            <Settings size={15} />
          </button>
        </div>
      </header>

      {appView === "mayhem_ingame" ? (
        <main className="mayhem-shell">
          <Suspense
            fallback={
              <div className="loading-state" style={{ minHeight: 320 }}>
                <div className="spinner" />
                <span>Loading ARAM: Mayhem Augment Advisor...</span>
              </div>
            }
          >
            <MayhemInGameView
              liveGame={liveGame}
              suggestedChampion={suggestedMayhemChamp}
              championCatalog={championCatalog}
              onLiveGameUpdate={setLiveGame}
              onToast={pushToast}
            />
          </Suspense>
        </main>
      ) : (
      /* Main 3-Column Draft War Room */
      <main className="war-room">
        {/* Left Column: Blue Side (Your Team) */}
        <div className="rail-column">
          {draft && (
            <TeamRail
              side={draft.my_side}
              teamKey="my"
              title={
                isAramMode
                  ? `Your ${modeLabel} Squad`
                  : draft.my_side === "blue"
                  ? "Blue Team · Your Side"
                  : "Red Team · Your Side"
              }
              slots={draft.my_team}
              bans={draft.my_bans}
              comp={draft.team_comp}
              isAram={isAramMode}
              anonymized={draft.anonymized}
              editable={inSimulator}
              onEditSlot={(team, slot) => setPickerTarget({ mode: "slot", team, slot })}
              onAddBan={(team) => setPickerTarget({ mode: "ban", team })}
              onRemoveBan={handleRemoveBan}
            />
          )}
        </div>

        {/* Center Stage: Live Turn Banner + Recommendations / OP.GG Win-Rate Meta + Pool */}
        <div className="center-stage">
          {errorMsg && (
            <div
              className="failover-banner"
              style={{ borderColor: "var(--red-border)", background: "var(--red-soft)", color: "#fecaca" }}
            >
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

          {/* Live Turn / Gameflow Status Banner */}
          <section className={turnBannerClass} aria-live="polite">
            <div className="turn-banner-top">
              <div className="turn-headline-group">
                <div className="turn-eyebrow">
                  {inActiveDraft ? (
                    <>
                      {isAramMode ? (
                        <span className={`mode-badge ${isMayhemMode ? "mode-badge--mayhem" : "mode-badge--aram"}`}>
                          {isMayhemMode ? "ARAM: MAYHEM · AUGMENTS" : "ARAM · HOWLING ABYSS"}
                        </span>
                      ) : (
                        <span>{draft?.local_role || "MIDDLE"} LANE</span>
                      )}
                      <span>·</span>
                      <span>
                        {isAramMode
                          ? `${benchChampions.length} ON BENCH · AUTO-PUSH ARMED`
                          : draft?.is_my_turn
                          ? "AUTO-PUSH ARMED"
                          : "SCOUTING ALL 10 PICKS"}
                      </span>
                      {draft?.is_my_turn && secondsLeft > 0 && (
                        <>
                          <span>·</span>
                          <span className={`clock-pill ${isUrgent ? "clock-pill--urgent" : ""}`}>
                            <Clock size={11} /> {secondsLeft}s
                          </span>
                        </>
                      )}
                    </>
                  ) : (
                    <>
                      <span>{draft?.lcu_connected ? "LEAGUE CLIENT SYNCED" : "LIVE CLIENT STANDBY"}</span>
                      <span>·</span>
                      <span>{liveStatus.short.toUpperCase()}</span>
                      <span>·</span>
                      <span>DRAFT · ARAM · MAYHEM AUTO-DETECT</span>
                    </>
                  )}
                </div>
                <h2 className="turn-headline">
                  {inActiveDraft
                    ? isMayhemMode
                      ? "ARAM: Mayhem — Keep vs Bench Swap + Target Augments"
                      : isAramMode
                      ? "ARAM Champ Select — Best Keep vs Bench Swap for Your 5v5 Comp"
                      : draft?.is_my_turn
                      ? draft.turn_action_type === "ban"
                        ? "Your Turn to Ban — Highest-WR Threats & Pool Protectors"
                        : "Your Turn to Pick — Lane Counters, Duo Synergy & Top OP.GG WR"
                      : "Waiting for Draft Turn — Pre-Analyzing All Picks"
                    : liveStatus.headline}
                </h2>
              </div>

              <div className="turn-actions">
                {inActiveDraft ? (
                  <>
                    {!isAramMode && (
                      <>
                        <button
                          id="analyze-ban-btn"
                          className={`btn btn--ghost ${recommendation?.turn_type === "ban" ? "btn--active-mode" : ""}`}
                          onClick={() => handleRefreshAdvice("ban")}
                          disabled={loadingRec}
                          title="Preview Ban recommendations (Shortcut: B)"
                        >
                          Ban Options
                        </button>
                        <button
                          id="analyze-pick-btn"
                          className={`btn btn--ghost ${recommendation?.turn_type === "pick" ? "btn--active-mode" : ""}`}
                          onClick={() => handleRefreshAdvice("pick")}
                          disabled={loadingRec}
                          title="Preview Pick recommendations (Shortcut: P)"
                        >
                          Pick Options
                        </button>
                      </>
                    )}
                    {isMayhemMode && (
                      <button
                        id="mayhem-open-ingame-shortcut"
                        type="button"
                        className="btn btn--ghost"
                        onClick={handleOpenMayhemInGame}
                        title="Open live OP.GG In-Game Augment & Refresh Advisor (0 AI tokens)"
                      >
                        <Sparkles size={13} /> In-Game Augments
                      </button>
                    )}
                    <button
                      id="refresh-advice-btn"
                      className="btn btn--primary"
                      onClick={() => handleRefreshAdvice()}
                      disabled={loadingRec}
                      title="Re-analyze current lobby (Shortcut: R)"
                    >
                      <RefreshCw size={13} /> {loadingRec ? "Analyzing..." : "Analyze"}
                    </button>
                  </>
                ) : (
                  <>
                    <button
                      id="sync-live-status-btn"
                      className="btn btn--ghost"
                      onClick={handleReturnToLive}
                      disabled={loadingRec}
                      title="Re-check local League of Legends Client status right now"
                    >
                      <RefreshCw size={13} /> Sync Client
                    </button>
                    <button
                      id="open-mayhem-ingame-cta"
                      className={`btn ${
                        draft?.gameflow_phase === "InProgress" ? "btn--primary" : "btn--ghost"
                      }`}
                      onClick={handleOpenMayhemInGame}
                      title="Live OP.GG ARAM: Mayhem Augment & Refresh Advisor (Zero-LLM)"
                    >
                      <Sparkles size={13} /> In-Game Augments
                    </button>
                    <button
                      id="launch-aram-btn"
                      className="btn btn--ghost"
                      onClick={() => handleScenarioChange("aram_bench_swap")}
                      disabled={loadingRec}
                      title="Try interactive ARAM Bench Swap Advisor"
                    >
                      Try ARAM
                    </button>
                    <button
                      id="launch-mayhem-btn"
                      className="btn btn--ghost"
                      onClick={() => handleScenarioChange("aram_mayhem_augments")}
                      disabled={loadingRec}
                      title="Try interactive ARAM: Mayhem + Augment Advisor"
                    >
                      Try Mayhem
                    </button>
                    <button
                      id="launch-simulator-btn"
                      className="btn btn--primary"
                      onClick={() =>
                        handleScenarioChange(
                          activeScenario.startsWith("aram") ? "mid_ranked_draft" : activeScenario
                        )
                      }
                      disabled={loadingRec}
                      title="Open interactive Draft Simulator to practice Ban/Pick or test LLM failover"
                    >
                      Try Draft Simulator
                    </button>
                  </>
                )}
              </div>
            </div>

            {/* Quick Role Switcher Strip (Summoner's Rift Draft & Standby) */}
            {!isAramMode && (!draft?.lcu_connected || !inActiveDraft || inSimulator) && (
              <div className="role-switcher-row">
                <span className="kpi-label">Your Role:</span>
                <div className="filter-pills">
                  {QUICK_ROLES.map((r) => (
                    <button
                      key={r.id}
                      id={`role-btn-${r.id.toLowerCase()}`}
                      className={`pill-btn ${draft?.local_role === r.id ? "pill-btn--gold" : ""}`}
                      onClick={() => handleQuickRoleSwitch(r.id)}
                      disabled={loadingRec}
                    >
                      {r.short}
                    </button>
                  ))}
                </div>
                <span className="field-hint" style={{ marginLeft: "auto" }}>
                  {inSimulator
                    ? "Tip: Click any Blue/Red champion or ban slot to test custom matchups"
                    : "Mode & role auto-detect when Draft, ARAM, or ARAM: Mayhem starts"}
                </span>
              </div>
            )}

            {inActiveDraft && draft?.is_my_turn && (
              <div className="timer-track" title={`Phase timer: ${secondsLeft}s remaining`}>
                <div
                  className={`timer-fill ${
                    draft.turn_action_type === "ban" || isUrgent ? "timer-fill--ban" : ""
                  }`}
                  style={{ width: `${timerPct}%` }}
                />
              </div>
            )}
          </section>

          {/* Draft / ARAM Simulator Control Bar (Only shown while practicing in Simulator Mode) */}
          {inSimulator && scenarios.length > 0 && (
            <section className="panel sim-bar" aria-label="Interactive Simulator">
              <div className="sim-bar-left">
                <span className="kpi-label" style={{ whiteSpace: "nowrap" }}>
                  Simulator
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
                  id="exit-simulator-btn"
                  className="btn btn--ghost"
                  onClick={handleReturnToLive}
                  disabled={loadingRec}
                  title="Exit Simulator and sync with your actual League Client"
                >
                  Live Client Sync
                </button>
                <button
                  id="sim-failover-btn"
                  className={`btn ${config?.llm.simulate_antigravity_exhausted ? "btn--warn" : "btn--ghost"}`}
                  onClick={handleToggleSimulatedFailover}
                  title="Simulate Antigravity token quota exhaustion to test automatic Gemini API failover"
                >
                  <Zap size={13} />
                  {config?.llm.simulate_antigravity_exhausted ? "Restore Antigravity" : "Test Quota Failover"}
                </button>
                {!isAramMode && (
                  <button
                    id="sim-next-turn-btn"
                    className="btn btn--primary"
                    onClick={handleNextTurn}
                    disabled={loadingRec}
                    title="Advance to next draft turn (Shortcut: N)"
                  >
                    Next Turn <ChevronRight size={14} />
                  </button>
                )}
              </div>
            </section>
          )}

          {/* Shared Team Bench Strip (ARAM & ARAM: Mayhem) */}
          {isAramMode && inActiveDraft && (
            <section id="aram-bench-bar" className="panel bench-panel" aria-label="Shared Team Bench">
              <div className="bench-header">
                <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                  <ArrowLeftRight size={14} color="var(--gold-bright)" />
                  <span className="panel-title">
                    Shared Team Bench ({benchChampions.length})
                  </span>
                  {isMayhemMode && (
                    <span className="meta-pill meta-pill--mayhem">Augments Active · Runes &amp; Exhaust Off</span>
                  )}
                </div>
                {inSimulator && (
                  <button
                    id="add-bench-champ-btn"
                    className="btn btn--ghost"
                    style={{ padding: "4px 9px", fontSize: 11.5 }}
                    onClick={() => setPickerTarget({ mode: "bench" })}
                    disabled={loadingRec}
                  >
                    <Plus size={12} /> Add to Bench
                  </button>
                )}
              </div>
              <div className="bench-chips">
                {benchChampions.length === 0 ? (
                  <span className="field-hint">
                    No champions on the shared bench yet — bench swaps will appear here automatically.
                  </span>
                ) : (
                  benchChampions.map((bc) => (
                    <div key={bc.champion_id || bc.champion_name} className="bench-chip">
                      <button
                        type="button"
                        className="bench-chip-main"
                        onClick={() =>
                          inSimulator
                            ? handleBenchSwap(bc.champion_name)
                            : copyChampionName(bc.champion_name)
                        }
                        title={
                          inSimulator
                            ? `Click to swap ${bc.champion_name} from Bench into your slot`
                            : `Click to copy ${bc.champion_name}`
                        }
                      >
                        <ChampionPortrait name={bc.champion_name} iconUrl={bc.icon_url} size="sm" />
                        <span>{bc.champion_name}</span>
                      </button>
                      {inSimulator && (
                        <button
                          type="button"
                          className="bench-chip-remove"
                          onClick={() => handleRemoveBench(bc.champion_name)}
                          title={`Remove ${bc.champion_name} from Bench`}
                          aria-label={`Remove ${bc.champion_name} from bench`}
                        >
                          <X size={11} />
                        </button>
                      )}
                    </div>
                  ))
                )}
              </div>
            </section>
          )}

          {/* Main Center Panel: Tabs for AI Recommendations vs OP.GG Win-Rate Meta */}
          <section className="panel" aria-label="AI Draft Recommendations and OP.GG Win Rate Meta">
            <div className="center-tabs-header">
              <div className="center-tabs" role="tablist">
                <button
                  id="tab-ai-advice"
                  role="tab"
                  aria-selected={centerTab === "advice"}
                  className={`center-tab ${centerTab === "advice" ? "center-tab--active" : ""}`}
                  onClick={() => setCenterTab("advice")}
                >
                  <Sparkles size={13} />
                  {isAramMode
                    ? `${modeLabel} Pool Rankings (Keep vs Bench)`
                    : recommendation?.turn_type === "ban"
                    ? "Recommended Bans (4 Options)"
                    : "Recommended Picks (4 Options)"}
                </button>
                <button
                  id="tab-opgg-meta"
                  role="tab"
                  aria-selected={centerTab === "opgg_meta"}
                  className={`center-tab ${centerTab === "opgg_meta" ? "center-tab--active" : ""}`}
                  onClick={() => setCenterTab("opgg_meta")}
                >
                  <TrendingUp size={13} />
                  OP.GG Win-Rate Meta ({isAramMode ? modeLabel : draft?.local_role || "MIDDLE"})
                </button>
              </div>

              {recommendation && centerTab === "advice" && (
                <div className="rec-meta-pills">
                  {refiningAi ? (
                    <span
                      className="meta-pill"
                      style={{
                        borderColor: "rgba(31, 209, 141, 0.5)",
                        color: "var(--emerald)",
                        display: "inline-flex",
                        alignItems: "center",
                        gap: 6,
                      }}
                    >
                      <Zap size={11} /> Instant (Non-LLM) · AI running in background...
                    </span>
                  ) : (
                    <>
                      <span className="meta-pill meta-pill--emerald">
                        OP.GG: {recommendation.opgg_ranking_priority === "win_rate" ? "WR > Tier" : "Tier"}
                      </span>
                      <span className="meta-pill meta-pill--gold">
                        {recommendation.provider_used === "instant_opgg_engine"
                          ? "Instant (Non-LLM)"
                          : formatProviderLabel(recommendation.provider_used)}
                      </span>
                      <span className="meta-pill">{recommendation.latency_ms}ms</span>
                    </>
                  )}
                </div>
              )}
            </div>

            {aiPushNotice && (
              <div id="ai-push-banner" className="ai-push-banner" role="status" aria-live="polite">
                <div className="ai-push-banner-left">
                  <span className="ai-push-icon">
                    <Sparkles size={14} />
                  </span>
                  <div className="ai-push-text">
                    <div className="ai-push-title">
                      <span>
                        AI Agent Pushed {aiPushNotice.turnType === "ban" ? "Bans" : "Picks"} (
                        {aiPushNotice.role})
                      </span>
                      <span className="ai-push-provider">{aiPushNotice.providerLabel}</span>
                      {aiPushNotice.latencyMs > 0 && (
                        <span className="field-hint mono">{aiPushNotice.latencyMs}ms</span>
                      )}
                    </div>
                    <div className="ai-push-sub">
                      {aiPushNotice.topPicks.length > 0
                        ? `Top AI recommendations: ${aiPushNotice.topPicks.join(" · ")}`
                        : "Recommendations upgraded with full AI draft analysis."}
                    </div>
                  </div>
                </div>
                <div className="ai-push-actions">
                  {centerTab !== "advice" && (
                    <button
                      className="btn btn--emerald"
                      style={{ padding: "4px 9px", fontSize: 11.5 }}
                      onClick={() => setCenterTab("advice")}
                    >
                      View AI {aiPushNotice.turnType === "ban" ? "Bans" : "Picks"}
                    </button>
                  )}
                  <button
                    id="dismiss-ai-push-banner-btn"
                    className="btn btn--ghost btn--icon"
                    onClick={clearAiPushNotice}
                    title="Dismiss AI push notification"
                    aria-label="Dismiss AI notification"
                  >
                    <X size={14} />
                  </button>
                </div>
              </div>
            )}

            {centerTab === "opgg_meta" ? (
              <Suspense
                fallback={
                  <div className="loading-state">
                    <div className="spinner" />
                    <span>Loading OP.GG Win-Rate Meta...</span>
                  </div>
                }
              >
                <OpggMetaView
                  meta={opggMeta}
                  loading={loadingOpggMeta}
                  unavailableNames={unavailableNames}
                  onRefresh={() => loadOpggMeta(draft?.local_role, true, draft?.game_mode)}
                  onCopyChampion={copyChampionName}
                />
              </Suspense>
            ) : (
              <>
                {/* Full-Draft Coverage & Filter Bar */}
                {recommendation && (
                  <div className="coverage-strip">
                    <div className="coverage-left">
                      <p className="rec-summary" style={{ margin: 0 }}>
                        {recommendation.strategic_summary}
                      </p>

                      {/* Summoner's Rift Lane Matchup & Predicted Opponent Read */}
                      {!isAramMode &&
                        laneRead &&
                        (laneRead.enemy_lane_opponent ||
                          (laneRead.predicted_lane_opponents?.length ?? 0) > 0 ||
                          laneRead.ally_lane_partner ||
                          laneRead.enemy_lane_partner) && (() => {
                          const shortRole = (r?: string) =>
                            ({
                              TOP: "TOP",
                              JUNGLE: "JGL",
                              MIDDLE: "MID",
                              BOTTOM: "BOT",
                              UTILITY: "SUP",
                            }[(r || "").toUpperCase()] || r || "");
                          const partnerShort = shortRole(laneRead.partner_role);
                          return (
                            <div id="lane-matchup-read" className="lane-read-banner">
                              <Crosshair size={13} className="lane-read-icon" />
                              <div className="lane-read-chips">
                                {laneRead.enemy_lane_status === "predicted" &&
                                (laneRead.predicted_lane_opponents?.length ?? 0) > 0 ? (
                                  <span
                                    className="lane-read-chip lane-read-chip--guess"
                                    title={laneRead.enemy_lane_reason || "Predicted enemy lane opponent"}
                                  >
                                    Guessed Enemy {laneRead.my_role || recommendation.role}:{" "}
                                    <strong>
                                      {laneRead.predicted_lane_opponents!
                                        .slice(0, 3)
                                        .map((p) => p.champion)
                                        .join(" / ")}
                                    </strong>
                                  </span>
                                ) : laneRead.enemy_lane_opponent ? (
                                  <span className="lane-read-chip lane-read-chip--enemy">
                                    {laneRead.enemy_lane_status === "revealed_inferred"
                                      ? `Inferred Enemy ${laneRead.my_role || recommendation.role}:`
                                      : `Enemy ${laneRead.my_role || recommendation.role}:`}{" "}
                                    <strong>{laneRead.enemy_lane_opponent}</strong>
                                  </span>
                                ) : null}

                                {laneRead.ally_lane_partner && (
                                  <span className="lane-read-chip lane-read-chip--ally">
                                    Your {partnerShort} Duo:{" "}
                                    <strong>{laneRead.ally_lane_partner}</strong>
                                  </span>
                                )}

                                {laneRead.enemy_lane_partner && (
                                  <span className="lane-read-chip lane-read-chip--enemy-duo">
                                    Enemy {partnerShort}:{" "}
                                    <strong>{laneRead.enemy_lane_partner}</strong>
                                  </span>
                                )}
                              </div>
                            </div>
                          );
                        })()}

                      <div className="coverage-badges">
                        <span className="coverage-chip">
                          Evaluated <strong>{recommendation.evaluated_candidates_count}</strong>{" "}
                          {isAramMode ? "current + bench options" : "role/pool candidates"}
                        </span>
                        {isAramMode ? (
                          <span className="coverage-chip">
                            Pool Considered: <strong>{alliesConsidered}</strong> Squad ·{" "}
                            <strong>{benchConsidered}</strong> Bench
                            {isMayhemMode ? " · Mayhem Augments Ranked" : ""}
                          </span>
                        ) : (
                          <span className="coverage-chip">
                            Board Picks Considered: <strong>{alliesConsidered}</strong> Allies ·{" "}
                            <strong>{enemiesConsidered}</strong> Enemies · <strong>{bansConsidered}</strong> Bans
                          </span>
                        )}
                      </div>
                    </div>

                    <div className="filter-pills">
                      {(
                        [
                          ["all", "All"],
                          ["winrate", "Sort: WR%"],
                          ["comfort", "Comfort"],
                          ["counter", isAramMode ? "Comp Fit" : "Counters"],
                          ["synergy", "Synergy"],
                        ] as [RecFilter, string][]
                      ).map(([fid, label]) => (
                        <button
                          key={fid}
                          className={`pill-btn ${recFilter === fid ? "pill-btn--active" : ""}`}
                          onClick={() => setRecFilter(fid)}
                        >
                          {label}
                        </button>
                      ))}
                    </div>
                  </div>
                )}

                {loadingRec && !recommendation ? (
                  <div className="loading-state">
                    <div className="spinner" />
                    <span>
                      {isAramMode
                        ? `Evaluating your current roll & ${benchChampions.length} bench champions for ${modeLabel}...`
                        : "Evaluating all candidates by OP.GG win rate against all 10 draft slots..."}
                    </span>
                  </div>
                ) : recommendation ? (
                  <div className={`rec-list ${aiFlashActive ? "rec-list--ai-flash" : ""}`}>
                    {filteredRecommendations.map((rec) => {
                      const isBan = recommendation.turn_type === "ban";
                      const isComfort = rec.tag.toLowerCase().includes("comfort");
                      const isTopWr = rec.tag.toLowerCase().includes("win");
                      const tagCls = isBan
                        ? "archetype-tag archetype-tag--ban"
                        : isComfort
                        ? "archetype-tag archetype-tag--comfort"
                        : isTopWr
                        ? "archetype-tag archetype-tag--wr"
                        : "archetype-tag";

                      const cardKey = `${rec.rank}-${rec.champion_name}`;
                      const isExpanded = expandedCards[cardKey] ?? rec.rank <= 2;
                      const wrBarPct = Math.max(8, Math.min(100, ((rec.meta_win_rate - 46) / 9) * 100));
                      const poolStatus = rec.pool_status || "";
                      const augments = rec.recommended_augments ?? [];

                      return (
                        <article
                          key={cardKey}
                          className={`rec-card ${rec.rank === 1 ? "rec-card--top" : ""}`}
                        >
                          <div className="rec-card-top">
                            <div className="rec-identity">
                              <span className={`rec-rank ${rec.rank === 1 ? "rec-rank--1" : ""}`}>
                                #{rec.rank}
                              </span>
                              <ChampionPortrait name={rec.champion_name} iconUrl={rec.icon_url} size="lg" />
                              <div className="rec-name-block">
                                <h3>
                                  {rec.champion_name}
                                  {poolStatus === "current" && (
                                    <span className="pool-badge pool-badge--current">KEEP CURRENT</span>
                                  )}
                                  {poolStatus === "bench" && (
                                    <span className="pool-badge pool-badge--bench">SWAP FROM BENCH</span>
                                  )}
                                  <span className={tagCls}>{rec.tag}</span>
                                  {rec.win_rate_rank > 0 && (
                                    <span
                                      className={`wr-rank-pill ${
                                        rec.win_rate_rank <= 3 ? "wr-rank-pill--top" : ""
                                      }`}
                                      title={`#${rec.win_rate_rank} highest OP.GG win rate in ${recommendation.role} (Tier ${rec.opgg_tier || "?"})`}
                                    >
                                      #{rec.win_rate_rank} WR
                                    </span>
                                  )}
                                  {rec.opgg_tier > 0 && (
                                    <span
                                      className="tier-muted-pill"
                                      title="OP.GG Tier (secondary reference — win rate takes priority)"
                                    >
                                      T{rec.opgg_tier}
                                    </span>
                                  )}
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
                                    <span>
                                      {isAramMode ? `OP.GG ${modeLabel} Contender` : "OP.GG Win-Rate Contender"}
                                    </span>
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
                                <span
                                  className={`kpi-value ${
                                    rec.meta_win_rate >= 52.0 ? "kpi-value--pos" : ""
                                  }`}
                                >
                                  {rec.meta_win_rate.toFixed(1)}%
                                </span>
                                <div className="wr-bar-track" style={{ width: 58, marginTop: 3 }}>
                                  <div className="wr-bar-fill" style={{ width: `${wrBarPct}%` }} />
                                </div>
                              </div>
                              <div className="kpi-cell">
                                <span className="kpi-label">
                                  {isBan ? "Threat Δ" : isAramMode ? "Comp Δ" : "Matchup Δ"}
                                </span>
                                <span
                                  className={`kpi-value ${
                                    rec.matchup_delta > 0
                                      ? "kpi-value--pos"
                                      : rec.matchup_delta < 0
                                      ? "kpi-value--neg"
                                      : ""
                                  }`}
                                >
                                  {rec.matchup_delta > 0
                                    ? `+${rec.matchup_delta.toFixed(1)}%`
                                    : `${rec.matchup_delta.toFixed(1)}%`}
                                </span>
                              </div>
                              <div className="kpi-cell">
                                <span className="kpi-label">Fit</span>
                                <span className="kpi-value kpi-value--gold">{rec.confidence_score}</span>
                              </div>

                              <button
                                className="btn btn--ghost"
                                style={{ padding: "5px 9px", fontSize: 11.5 }}
                                onClick={() => copyChampionName(rec.champion_name)}
                                title={`Copy "${rec.champion_name}" to paste in League Client (Shortcut: ${rec.rank})`}
                              >
                                {copiedChamp === rec.champion_name ? (
                                  <>
                                    <Check size={12} color="var(--emerald)" /> Copied
                                  </>
                                ) : (
                                  <>
                                    <Copy size={12} /> Copy
                                  </>
                                )}
                              </button>

                              <button
                                className="btn btn--ghost btn--icon"
                                onClick={() =>
                                  setExpandedCards((prev) => ({ ...prev, [cardKey]: !isExpanded }))
                                }
                                title={isExpanded ? "Collapse details" : "Expand matchup & synergy breakdown"}
                                aria-label={isExpanded ? "Collapse card" : "Expand card"}
                              >
                                {isExpanded ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
                              </button>
                            </div>
                          </div>

                          <p className="rec-rationale">{rec.rationale}</p>

                          {augments.length > 0 && (
                            <div className="mayhem-augments-strip" aria-label="Recommended Mayhem Augments">
                              <span className="mayhem-augments-label">
                                <Sparkles size={11} /> Target Augments:
                              </span>
                              {augments.slice(0, 3).map((aug) => {
                                const gradeCls =
                                  aug.grade === "S+"
                                    ? "augment-grade--sp"
                                    : aug.grade === "S"
                                    ? "augment-grade--s"
                                    : "augment-grade--a";
                                return (
                                  <span
                                    key={`${rec.champion_name}-${aug.name}`}
                                    className="augment-chip"
                                    title={aug.description || `${aug.name} (${aug.grade} tier Mayhem augment)`}
                                  >
                                    <span className={`augment-grade ${gradeCls}`}>{aug.grade}</span>
                                    <span>{aug.name}</span>
                                  </span>
                                );
                              })}
                            </div>
                          )}

                          {isExpanded && (
                            <>
                              <div className="rec-details-grid">
                                <div className="rec-detail-col">
                                  <strong>
                                    {isBan
                                      ? "Threat & Counter Impact"
                                      : isMayhemMode
                                      ? "Howling Abyss & Mayhem Read"
                                      : isAramMode
                                      ? "Howling Abyss Strength"
                                      : "All-Enemy Matchup Read"}
                                  </strong>
                                  <div>{rec.counter_notes.join(" · ") || "Neutral lane priority"}</div>
                                </div>
                                <div className="rec-detail-col">
                                  <strong>
                                    {isBan
                                      ? "Pool & Team Protection"
                                      : isAramMode
                                      ? "5v5 Team Comp Fit"
                                      : "All-Ally Team Synergy"}
                                  </strong>
                                  <div>{rec.synergy_notes.join(" · ") || "Balanced squad fit"}</div>
                                </div>
                              </div>

                              {rec.tradeoff && (
                                <div className="rec-tradeoff">
                                  <strong>Tradeoff:</strong> {rec.tradeoff}
                                </div>
                              )}
                            </>
                          )}
                        </article>
                      );
                    })}
                  </div>
                ) : (
                  <div className="standby-hub">
                    <div className="standby-hero">
                      <div
                        className={`status-chip ${draft?.lcu_connected ? "status-chip--live" : ""}`}
                        style={{ fontSize: 12 }}
                      >
                        <span className="status-dot" />
                        {draft?.lcu_connected ? `Live Client: ${liveStatus.short}` : "Waiting for League Client"}
                      </div>
                      <h3 className="standby-title">{liveStatus.headline}</h3>
                      <p className="standby-desc">{liveStatus.detail}</p>
                    </div>

                    <div className="standby-tiles">
                      <div className="standby-tile">
                        <span className="kpi-label">League Sync</span>
                        <strong style={{ color: draft?.lcu_connected ? "var(--emerald)" : "var(--text-primary)" }}>
                          {draft?.lcu_connected ? `Connected · ${liveStatus.short}` : "Auto-Detect Armed"}
                        </strong>
                        <span className="field-hint">Read-only LCU · Zero FPS impact in-game</span>
                      </div>
                      <div className="standby-tile">
                        <span className="kpi-label">Recommendation Pipeline</span>
                        <strong style={{ color: "var(--gold-bright)" }}>
                          &lt;30ms Instant → Background AI
                        </strong>
                        <span className="field-hint">
                          {activeProvider && activeProvider.provider_id !== "statistical_fallback"
                            ? `AI Ready: ${activeProvider.display_name.split(" (")[0]}`
                            : "OP.GG Instant Engine (Add Gemini in Setup)"}
                        </span>
                      </div>
                      <div className="standby-tile">
                        <span className="kpi-label">Supported Modes</span>
                        <strong>Draft · ARAM · ARAM: Mayhem</strong>
                        <span className="field-hint">Auto-detects queue, bench &amp; lane opponents</span>
                      </div>
                    </div>

                    <div className="standby-quick-grid">
                      <button
                        type="button"
                        className="standby-quick-card"
                        onClick={() => handleScenarioChange("bot_guess_enemy_adc")}
                        disabled={loadingRec}
                      >
                        <strong>Bot Lane Counter &amp; Guess</strong>
                        <span>Predict unrevealed Enemy ADC + Lulu duo synergy</span>
                      </button>
                      <button
                        type="button"
                        className="standby-quick-card"
                        onClick={() => handleScenarioChange("aram_bench_swap")}
                        disabled={loadingRec}
                      >
                        <strong>Classic ARAM Bench</strong>
                        <span>Rank Keep Current vs Swap from Shared Bench</span>
                      </button>
                      <button
                        type="button"
                        className="standby-quick-card"
                        onClick={() => handleScenarioChange("aram_mayhem_augments")}
                        disabled={loadingRec}
                      >
                        <strong>ARAM: Mayhem + Augments</strong>
                        <span>Bench pool + Riot-compliant S+/S/A target augments</span>
                      </button>
                      <button
                        type="button"
                        className="standby-quick-card standby-quick-card--gold"
                        onClick={() => setCenterTab("opgg_meta")}
                      >
                        <strong>OP.GG Win-Rate Meta</strong>
                        <span>Live patch leaderboard sorted strictly WR &gt; Tier</span>
                      </button>
                    </div>
                  </div>
                )}

                {/* Subtle Keyboard Shortcut Bar */}
                <div className="shortcut-bar">
                  <Keyboard size={12} />
                  <span>
                    <kbd>1</kbd>–<kbd>4</kbd> Copy champion
                  </span>
                  <span>
                    <kbd>R</kbd> Analyze
                  </span>
                  {!isAramMode && (
                    <span>
                      <kbd>B</kbd>/<kbd>P</kbd> Ban/Pick
                    </span>
                  )}
                  {inSimulator && !isAramMode && (
                    <span>
                      <kbd>N</kbd> Next Turn
                    </span>
                  )}
                  <span>
                    <kbd>,</kbd> Settings
                  </span>
                </div>
              </>
            )}
          </section>

          {/* Personal Riot Champion Pool & Mastery Summary */}
          {profile && (
            <section className="panel" aria-label="Your Champion Pool & Mastery">
              <div className="panel-header">
                <h2 className="panel-title">
                  Your Riot Pool ·{" "}
                  <span className="mono" style={{ textTransform: "none" }}>
                    {profile.riot_id}
                  </span>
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
                      <button
                        key={c.champion_id}
                        type="button"
                        className="pool-chip pool-chip--interactive"
                        onClick={() => copyChampionName(c.champion_name)}
                        title={`Click to copy ${c.champion_name}`}
                      >
                        <ChampionPortrait name={c.champion_name} iconUrl={c.icon_url} size="sm" />
                        <div className="pool-chip-text">
                          <div className="pool-chip-name">{c.champion_name}</div>
                          <div className="pool-chip-stats">
                            {c.win_rate}% ({c.games}g) ·{" "}
                            {m ? formatMastery(m.mastery_points) : `${c.kda} KDA`}
                          </div>
                        </div>
                      </button>
                    );
                  })}
                </div>
              </div>
            </section>
          )}
        </div>

        {/* Right Column: Enemy Team + Enemy Threat Profile + Live LLM Failover Chain + Provenance */}
        <div className="rail-column">
          {draft && (
            <TeamRail
              side={draft.my_side === "blue" ? "red" : "blue"}
              teamKey="their"
              title={
                isAramMode
                  ? "Opponents · Hidden in Champ Select"
                  : draft.my_side === "blue"
                  ? "Red Team · Opponents"
                  : "Blue Team · Opponents"
              }
              slots={draft.their_team}
              bans={draft.their_bans}
              comp={draft.enemy_comp}
              isEnemyComp={true}
              isAram={isAramMode}
              anonymized={draft.anonymized}
              editable={inSimulator && !isAramMode}
              onEditSlot={(team, slot) => setPickerTarget({ mode: "slot", team, slot })}
              onAddBan={(team) => setPickerTarget({ mode: "ban", team })}
              onRemoveBan={handleRemoveBan}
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
                <span className="kv-key">OP.GG Ranking</span>
                <span className="kv-val" style={{ color: "var(--emerald)" }}>
                  {config?.opgg.ranking_priority === "tier" ? "Tier First" : "Win Rate > Tier"}
                </span>
              </div>
              <div className="kv-row">
                <span className="kv-key">Riot Stats</span>
                <span className="kv-val">
                  {recommendation?.data_sources.riot_profile || profile?.data_source || "ready"}
                </span>
              </div>
              <div className="kv-row">
                <span className="kv-key">OP.GG MCP</span>
                <span className="kv-val">
                  {recommendation?.data_sources.opgg_stats || "mcp-api.op.gg"}
                </span>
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
      )}

      {/* Bottom-Right Live Toast Stack */}
      {toasts.length > 0 && (
        <div className="toast-stack" aria-live="polite">
          {toasts.map((t) => (
            <div key={t.id} className={`toast toast--${t.tone}`}>
              {t.message}
            </div>
          ))}
        </div>
      )}

      {/* Mandatory Riot Games Legal Disclaimer Footer */}
      <footer className="legal-footer">
        <p>{legalDisclaimer}</p>
      </footer>

      <Suspense fallback={null}>
        {/* Interactive Champion Picker Modal (for testing any pick/ban/bench on the board) */}
        {pickerTarget && (
          <ChampionPickerModal
            title={
              pickerTarget.mode === "slot"
                ? `Assign Champion — ${pickerTarget.slot.display_label} (${pickerTarget.slot.assigned_role || "FLEX"})`
                : pickerTarget.mode === "bench"
                ? `Add Champion to ${modeLabel} Bench`
                : `Add ${pickerTarget.team === "my" ? "Allied" : "Enemy"} Ban`
            }
            subtitle={
              pickerTarget.mode === "bench"
                ? "Add a champion to the shared team bench to immediately re-rank Keep vs Bench Swap options."
                : "DraftSage automatically recalculates win-rate-first advice against every pick on the board."
            }
            champions={championCatalog}
            unavailableNames={pickerTarget.mode === "bench" ? benchUnavailableNames : unavailableNames}
            currentChampion={
              pickerTarget.mode === "slot" ? pickerTarget.slot.champion_name : undefined
            }
            allowClear={pickerTarget.mode === "slot"}
            onSelect={handlePickerSelect}
            onClose={() => setPickerTarget(null)}
          />
        )}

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

        {/* Guided 3-Step Quick Setup Wizard */}
        {wizardOpen && config && (
          <SetupWizardModal
            config={config}
            secretsStatus={secretsStatus}
            providers={providers}
            onSaveConfig={handleSaveConfig}
            onSyncRiot={handleSyncRiot}
            onClose={() => setWizardOpen(false)}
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
      </Suspense>
    </div>
  );
}
