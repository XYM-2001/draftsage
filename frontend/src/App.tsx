import {
  Activity,
  AlertTriangle,
  ArrowLeftRight,
  Bell,
  BellOff,
  Check,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  ChevronUp,
  Copy,
  Cpu,
  Crosshair,
  Download,
  ExternalLink,
  Eye,
  Keyboard,
  Play,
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
import {
  AiRefiningPill,
  TurnCountdownPill,
  TurnTimerProgressBar,
} from "./components/TurnTimers";

const ChampionPickerModal = lazy(() =>
  import("./components/ChampionPickerModal").then((m) => ({ default: m.ChampionPickerModal }))
);
const ComplianceModal = lazy(() =>
  import("./components/ComplianceModal").then((m) => ({ default: m.ComplianceModal }))
);
const LiveStatsView = lazy(() =>
  import("./components/LiveStatsView").then((m) => ({ default: m.LiveStatsView }))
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
  BanEntry,
  BootstrapPayload,
  ChampionCatalogItem,
  ComplianceAuditReport,
  DraftRecommendationResponse,
  DraftSlot,
  DraftState,
  FailoverEvent,
  LiveGameState,
  MayhemOverlayState,
  OpggMetaResponse,
  PlayerProfile,
  ProviderHealth,
  RoleName,
  SimulatorScenario,
  UpdateStatus,
} from "./types/draft";

const RIOT_FALLBACK_DISCLAIMER =
  "DraftSage isn't endorsed by Riot Games and doesn't reflect the views or opinions of Riot Games or anyone officially involved in producing or managing Riot Games properties. Riot Games, and all associated properties are trademarks or registered trademarks of Riot Games, Inc.";

const META_ROLES: { id: RoleName; short: string }[] = [
  { id: "TOP", short: "TOP" },
  { id: "JUNGLE", short: "JGL" },
  { id: "MIDDLE", short: "MID" },
  { id: "BOTTOM", short: "BOT" },
  { id: "UTILITY", short: "SUP" },
];

type RecFilter = "all" | "winrate" | "comfort" | "counter" | "synergy";
type AppView = "draft" | "live_stats" | "opgg_meta" | "mayhem_ingame";
type MetaMode = "draft" | "aram" | "aram_mayhem";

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

function sameDraftSnapshot(prev: DraftState | null, next: DraftState): boolean {
  if (!prev) return false;
  return (
    prev.draft_fingerprint === next.draft_fingerprint &&
    prev.time_left_ms === next.time_left_ms &&
    prev.lcu_connected === next.lcu_connected &&
    prev.gameflow_phase === next.gameflow_phase &&
    prev.is_my_turn === next.is_my_turn &&
    prev.turn_action_type === next.turn_action_type &&
    prev.local_role === next.local_role &&
    prev.phase === next.phase &&
    prev.source === next.source &&
    prev.game_mode === next.game_mode
  );
}

function sameStatsMap(
  a: Record<string, number | undefined> | undefined,
  b: Record<string, number | undefined> | undefined
): boolean {
  if (a === b) return true;
  const aObj = a || {};
  const bObj = b || {};
  const aKeys = Object.keys(aObj);
  const bKeys = Object.keys(bObj);
  if (aKeys.length !== bKeys.length) return false;
  for (const k of aKeys) {
    if (!Object.prototype.hasOwnProperty.call(bObj, k) || !Object.is(aObj[k], bObj[k])) {
      return false;
    }
  }
  return true;
}

function sameLiveGameSnapshot(
  prev: LiveGameState | null,
  next: LiveGameState,
  bucketClock = true
): boolean {
  if (!prev) return false;
  const sameTime = bucketClock
    ? Math.floor((prev.game_time_seconds ?? 0) / 5) ===
      Math.floor((next.game_time_seconds ?? 0) / 5)
    : Object.is(prev.game_time_seconds, next.game_time_seconds);
  return (
    prev.in_game === next.in_game &&
    prev.source === next.source &&
    prev.champion_name === next.champion_name &&
    prev.icon_url === next.icon_url &&
    prev.normalized_mode === next.normalized_mode &&
    prev.is_mayhem === next.is_mayhem &&
    prev.level === next.level &&
    prev.is_dead === next.is_dead &&
    prev.build_archetype === next.build_archetype &&
    prev.unlocked_augment_slots === next.unlocked_augment_slots &&
    prev.augment_round === next.augment_round &&
    prev.current_augment_milestone === next.current_augment_milestone &&
    prev.next_augment_level === next.next_augment_level &&
    prev.can_select_augment_now === next.can_select_augment_now &&
    sameTime &&
    (prev.items || []).join("|") === (next.items || []).join("|") &&
    prev.enemy_tank_count === next.enemy_tank_count &&
    prev.enemy_ranged_count === next.enemy_ranged_count &&
    prev.enemy_assassin_dive_count === next.enemy_assassin_dive_count &&
    prev.enemy_healer_count === next.enemy_healer_count &&
    (prev.ally_champions || []).join("|") === (next.ally_champions || []).join("|") &&
    (prev.enemy_champions || []).join("|") === (next.enemy_champions || []).join("|") &&
    sameStatsMap(prev.my_stats, next.my_stats)
  );
}

function sameOverlaySnapshot(prev: MayhemOverlayState | null, next: MayhemOverlayState): boolean {
  if (!prev) return false;
  return (
    prev.visible === next.visible &&
    prev.ocr_scanning === next.ocr_scanning &&
    prev.source === next.source &&
    prev.champion_name === next.champion_name &&
    prev.rarity === next.rarity &&
    prev.compact_mode === next.compact_mode &&
    prev.opacity === next.opacity &&
    prev.position === next.position &&
    prev.offered.join("|") === next.offered.join("|") &&
    prev.picked_augments.join("|") === next.picked_augments.join("|") &&
    prev.refreshes_available.join(",") === next.refreshes_available.join(",") &&
    prev.already_seen.join("|") === next.already_seen.join("|") &&
    prev.command_line_headliner === next.command_line_headliner &&
    prev.detection_confidence === next.detection_confidence &&
    prev.last_scan_error === next.last_scan_error &&
    prev.last_ocr_scan_at === next.last_ocr_scan_at &&
    prev.evaluation?.headline === next.evaluation?.headline &&
    prev.evaluation?.verdict === next.evaluation?.verdict &&
    prev.evaluation?.recommended_pick === next.evaluation?.recommended_pick
  );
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
  const [legalDisclaimer, setLegalDisclaimer] = useState(RIOT_FALLBACK_DISCLAIMER);

  // Clean production views: Live Draft | OP.GG Meta | In-Game Augments
  const [appView, setAppView] = useState<AppView>("draft");
  const [liveGame, setLiveGame] = useState<LiveGameState | null>(null);
  const [overlayState, setOverlayState] = useState<MayhemOverlayState | null>(null);
  const [suggestedMayhemChamp, setSuggestedMayhemChamp] = useState<string>("Jinx");
  const [centerTab, setCenterTab] = useState<"advice" | "opgg_meta">("advice");
  const [metaMode, setMetaMode] = useState<MetaMode>("draft");
  const [metaRole, setMetaRole] = useState<RoleName>("MIDDLE");
  const [recFilter, setRecFilter] = useState<RecFilter>("all");
  const [expandedCards, setExpandedCards] = useState<Record<string, boolean>>({});
  const [copiedChamp, setCopiedChamp] = useState<string>("");
  const [toasts, setToasts] = useState<ToastItem[]>([]);

  // OP.GG Win-Rate Meta Leaderboard & Champion Catalog (for Mayhem Champion Selector)
  const [opggMeta, setOpggMeta] = useState<OpggMetaResponse | null>(null);
  const [loadingOpggMeta, setLoadingOpggMeta] = useState(false);
  const [opggMetaError, setOpggMetaError] = useState<string>("");
  const [championCatalog, setChampionCatalog] = useState<ChampionCatalogItem[]>([]);
  const [ddragonPatch, setDdragonPatch] = useState<string>("");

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
  const [updateStatus, setUpdateStatus] = useState<UpdateStatus | null>(null);
  const [updateBannerDismissed, setUpdateBannerDismissed] = useState(false);
  const [isRefreshingLiveGame, setIsRefreshingLiveGame] = useState(false);
  const [switchingRole, setSwitchingRole] = useState(false);

  const [scenarios, setScenarios] = useState<SimulatorScenario[]>([]);
  const [activeScenarioId, setActiveScenarioId] = useState<string>("mid_ranked_draft");
  const [scenarioStepIndex, setScenarioStepIndex] = useState<number>(0);
  const [switchingScenario, setSwitchingScenario] = useState(false);

  const [shortcutsOpen, setShortcutsOpen] = useState(false);
  const [pickerTarget, setPickerTarget] = useState<
    | { kind: "slot"; team: "my" | "their"; cellId: number; label: string; currentName: string }
    | { kind: "ban"; team: "my" | "their"; existingName: string }
    | { kind: "bench" }
    | null
  >(null);

  const soundRef = useRef(soundEnabled);
  const desktopNotifsRef = useRef(desktopNotifsEnabled);
  const latestRecRef = useRef<DraftRecommendationResponse | null>(null);
  const lastChimeKeyRef = useRef<string>("");
  const lastTurnIdRef = useRef<string>("");
  const lastAiNotifiedAtRef = useRef<number>(0);
  const lastAutoOpenedMatchRef = useRef<string>("");
  const lastUnlockedSlotsRef = useRef<number>(0);
  const lastSeenUpdateVersionRef = useRef<string>("");
  const aiNoticeTimerRef = useRef<number | null>(null);
  const aiFlashTimerRef = useRef<number | null>(null);
  const copyTimerRef = useRef<number | null>(null);
  const navReqIdRef = useRef<number>(0);
  const liveGameReqRef = useRef<number>(0);
  const opggMetaReqRef = useRef<number>(0);
  const prevChampSelectRef = useRef<boolean>(false);
  const prevMyTurnRef = useRef<boolean>(false);

  const commitRecommendation = useCallback((next: DraftRecommendationResponse | null) => {
    latestRecRef.current = next;
    setRecommendation(next);
  }, []);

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
      if (copyTimerRef.current) window.clearTimeout(copyTimerRef.current);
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
    async (name: string): Promise<boolean> => {
      let copiedOk = false;
      try {
        await navigator.clipboard.writeText(name);
        copiedOk = true;
      } catch {
        let ta: HTMLTextAreaElement | null = null;
        try {
          ta = document.createElement("textarea");
          ta.value = name;
          ta.setAttribute("readonly", "");
          ta.style.position = "fixed";
          ta.style.opacity = "0";
          document.body.appendChild(ta);
          ta.select();
          copiedOk = document.execCommand("copy");
        } catch {
          copiedOk = false;
        } finally {
          if (ta && ta.parentNode) {
            ta.parentNode.removeChild(ta);
          }
        }
      }
      if (copiedOk) {
        setCopiedChamp(name);
        pushToast(`Copied "${name}" — paste in League Client search`, "success");
        if (copyTimerRef.current) window.clearTimeout(copyTimerRef.current);
        copyTimerRef.current = window.setTimeout(() => {
          setCopiedChamp((prev) => (prev === name ? "" : prev));
          copyTimerRef.current = null;
        }, 1500);
      } else {
        pushToast(`Could not copy "${name}" — type it directly in League Client`, "warn");
      }
      return copiedOk;
    },
    [pushToast]
  );

  const opggMetaCacheRef = useRef<Map<string, { expiresAt: number; data: OpggMetaResponse }>>(
    new Map()
  );
  const champCatalogFetchedRef = useRef<boolean>(false);

  // Bootstrap initial state & first recommendation (only if already in an active turn)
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
        if (Array.isArray(data.simulator_scenarios) && data.simulator_scenarios.length > 0) {
          setScenarios(data.simulator_scenarios);
          if (data.draft_state.source === "simulator") {
            const matched = data.simulator_scenarios.find(
              (s) =>
                Boolean(data.draft_state.scenario_name) &&
                data.draft_state.scenario_name.startsWith(s.title)
            );
            if (matched) setActiveScenarioId(matched.scenario_id);
          }
        }
        if (data.draft_state.source === "simulator") {
          void api
            .listSimulatorScenarios()
            .then((meta) => {
              if (!mounted) return;
              if (meta.scenarios.length > 0) setScenarios(meta.scenarios);
              if (meta.active_scenario_id) setActiveScenarioId(meta.active_scenario_id);
              setScenarioStepIndex(meta.step_index ?? 0);
            })
            .catch(() => {
              // Scenarios were already populated from bootstrap payload
            });
        }
        const initLiveCS =
          data.draft_state.source === "lcu" && data.draft_state.gameflow_phase === "ChampSelect";
        prevChampSelectRef.current = initLiveCS;
        prevMyTurnRef.current = initLiveCS && Boolean(data.draft_state.is_my_turn);
        setMetaRole(data.config.riot.preferred_role || "MIDDLE");
        if (data.ddragon_patch) setDdragonPatch(data.ddragon_patch);
        if (data.live_game) {
          setLiveGame(data.live_game);
          if (data.live_game.in_game && data.live_game.is_mayhem) {
            setAppView("mayhem_ingame");
          }
        }
        if (data.overlay_state) {
          setOverlayState(data.overlay_state);
        }
        if (data.suggested_mayhem_champion) {
          setSuggestedMayhemChamp(data.suggested_mayhem_champion);
        }
        if (data.update_status) {
          lastSeenUpdateVersionRef.current = data.update_status.latest_version || "";
          setUpdateStatus(data.update_status);
        }
        setSoundEnabled(data.config.notifications.sound_alerts);
        setDesktopNotifsEnabled(data.config.notifications.browser_notifications);
        if (data.legal_disclaimer) setLegalDisclaimer(data.legal_disclaimer);

        if (data.latest_recommendation && (!initLiveCS || data.draft_state.is_my_turn)) {
          if (isAgenticRecommendation(data.latest_recommendation)) {
            lastAiNotifiedAtRef.current = data.latest_recommendation.generated_at;
          }
          commitRecommendation(data.latest_recommendation);
          setRefiningAi(Boolean(data.latest_recommendation.is_preliminary));
        } else if (
          data.draft_state.is_my_turn &&
          (data.draft_state.turn_action_type === "ban" || data.draft_state.turn_action_type === "pick")
        ) {
          setLoadingRec(true);
          try {
            const rec = await api.recommend(
              data.draft_state.source === "simulator"
                ? data.draft_state.turn_action_type
                : undefined
            );
            if (mounted) {
              const prev = latestRecRef.current;
              const isStale =
                Boolean(prev && prev.generated_at > rec.generated_at) ||
                Boolean(
                  prev &&
                    !prev.is_preliminary &&
                    rec.is_preliminary &&
                    prev.generated_at >= rec.generated_at
                );
              if (!isStale) {
                commitRecommendation(rec);
                setRefiningAi(Boolean(rec.is_preliminary));
              }
            }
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
  }, [commitRecommendation]);

  // Lazily fetch the full champion catalog when Mayhem In-Game view or Practice Sandbox is opened
  const isPracticeActive = draft?.source === "simulator";
  useEffect(() => {
    if (
      (appView !== "mayhem_ingame" && !isPracticeActive) ||
      champCatalogFetchedRef.current ||
      championCatalog.length > 0
    ) {
      return;
    }
    champCatalogFetchedRef.current = true;
    let cancelled = false;
    api
      .getChampions()
      .then((res) => {
        if (cancelled) return;
        setChampionCatalog(res.champions);
        if (res.patch) setDdragonPatch(res.patch);
      })
      .catch(() => {
        champCatalogFetchedRef.current = false;
      });
    return () => {
      cancelled = true;
    };
  }, [appView, isPracticeActive, championCatalog.length]);

  const inActiveDraft = Boolean(
    draft && (draft.gameflow_phase === "ChampSelect" || draft.source === "simulator")
  );
  const isAramMode = draft?.game_mode === "aram" || draft?.game_mode === "aram_mayhem";
  const isMayhemMode = draft?.game_mode === "aram_mayhem";
  const modeLabel = isMayhemMode ? "ARAM: Mayhem" : isAramMode ? "ARAM" : "Draft";
  const benchChampions = useMemo(() => draft?.bench_champions ?? [], [draft?.bench_champions]);

  // Manual OP.GG Win-Rate Meta refresh handler (bypasses short-lived client cache when forceRefresh=true)
  const loadOpggMeta = useCallback(
    async (role?: string, forceRefresh = false, gameMode?: string) => {
      const cacheKey = `${gameMode || "draft"}:${role || "MIDDLE"}:${config?.opgg.ranking_priority || "win_rate"}:${config?.opgg.tier || "emerald_plus"}:${config?.opgg.min_pick_rate ?? 0.5}`;
      const reqId = ++opggMetaReqRef.current;
      if (!forceRefresh) {
        const hit = opggMetaCacheRef.current.get(cacheKey);
        if (hit && Date.now() < hit.expiresAt) {
          setOpggMetaError("");
          setOpggMeta(hit.data);
          setLoadingOpggMeta(false);
          return;
        }
      }
      setOpggMetaError("");
      setLoadingOpggMeta(true);
      try {
        const res = await api.getOpggMeta(role, forceRefresh, gameMode);
        const cache = opggMetaCacheRef.current;
        if (cache.has(cacheKey)) cache.delete(cacheKey);
        else if (cache.size >= 6) {
          const oldest = cache.keys().next().value;
          if (oldest !== undefined) cache.delete(oldest);
        }
        cache.set(cacheKey, { expiresAt: Date.now() + 90_000, data: res });
        if (reqId !== opggMetaReqRef.current) return;
        setOpggMetaError("");
        setOpggMeta(res);
      } catch (err) {
        if (reqId !== opggMetaReqRef.current) return;
        const msg = err instanceof Error ? err.message : "Could not load OP.GG meta";
        setOpggMetaError(msg);
        pushToast(msg, "warn");
      } finally {
        if (reqId === opggMetaReqRef.current) {
          setLoadingOpggMeta(false);
        }
      }
    },
    [pushToast, config?.opgg.ranking_priority, config?.opgg.tier, config?.opgg.min_pick_rate]
  );

  // Resolve active OP.GG Meta request params for either standalone OP.GG Meta view or in-draft tab
  const metaQueryActive = appView === "opgg_meta" || (appView === "draft" && inActiveDraft && centerTab === "opgg_meta");
  const activeMetaRole =
    appView === "opgg_meta"
      ? metaMode === "draft"
        ? metaRole
        : "ARAM"
      : draft?.local_role || metaRole;
  const activeMetaGameMode =
    appView === "opgg_meta" ? metaMode : draft?.game_mode || "draft";

  useEffect(() => {
    if (!metaQueryActive) return;
    const cacheKey = `${activeMetaGameMode}:${activeMetaRole}:${config?.opgg.ranking_priority || "win_rate"}:${config?.opgg.tier || "emerald_plus"}:${config?.opgg.min_pick_rate ?? 0.5}`;
    const reqId = ++opggMetaReqRef.current;
    const hit = opggMetaCacheRef.current.get(cacheKey);
    if (hit && Date.now() < hit.expiresAt) {
      const t = window.setTimeout(() => {
        if (reqId !== opggMetaReqRef.current) return;
        setOpggMetaError("");
        setOpggMeta(hit.data);
        setLoadingOpggMeta(false);
      }, 0);
      return () => window.clearTimeout(t);
    }
    let cancelled = false;
    (async () => {
      setOpggMetaError("");
      setLoadingOpggMeta(true);
      try {
        const res = await api.getOpggMeta(activeMetaRole, false, activeMetaGameMode);
        const cache = opggMetaCacheRef.current;
        if (cache.has(cacheKey)) cache.delete(cacheKey);
        else if (cache.size >= 6) {
          const oldest = cache.keys().next().value;
          if (oldest !== undefined) cache.delete(oldest);
        }
        cache.set(cacheKey, { expiresAt: Date.now() + 90_000, data: res });
        if (!cancelled && reqId === opggMetaReqRef.current) {
          setOpggMetaError("");
          setOpggMeta(res);
        }
      } catch (err) {
        if (!cancelled && reqId === opggMetaReqRef.current) {
          setOpggMetaError(
            err instanceof Error ? err.message : "Could not load OP.GG win-rate leaderboard."
          );
        }
      } finally {
        if (!cancelled && reqId === opggMetaReqRef.current) setLoadingOpggMeta(false);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [
    metaQueryActive,
    activeMetaRole,
    activeMetaGameMode,
    config?.opgg.ranking_priority,
    config?.opgg.tier,
    config?.opgg.min_pick_rate,
  ]);

  // Live WebSocket subscription with visibility-aware keep-alive ping & exponential backoff reconnect
  useEffect(() => {
    let ws: WebSocket | null = null;
    let reconnectTimer: number | null = null;
    let pingTimer: number | null = null;
    let reconnectDelayMs = 1500;
    let disposed = false;

    const sendPing = () => {
      if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send("ping");
      }
    };
    const onVisibility = () => {
      if (!document.hidden) sendPing();
    };
    document.addEventListener("visibilitychange", onVisibility);

    const connect = () => {
      if (disposed) return;
      ws = new WebSocket(buildWsUrl());
      ws.onopen = () => {
        setWsConnected(true);
        setErrorMsg("");
        reconnectDelayMs = 1500;
        if (pingTimer) window.clearInterval(pingTimer);
        pingTimer = window.setInterval(() => {
          if (!document.hidden) sendPing();
        }, 60_000);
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
              setDraft((prev) => (sameDraftSnapshot(prev, nextDraft) ? prev : nextDraft));
              const selfChamp = nextDraft.my_team.find((s) => s.is_self && s.champion_name)?.champion_name;
              if (selfChamp) setSuggestedMayhemChamp(selfChamp);
              const isLiveChampSelect =
                nextDraft.source === "lcu" && nextDraft.gameflow_phase === "ChampSelect";
              const isMyTurnNow = isLiveChampSelect && Boolean(nextDraft.is_my_turn);
              // Only auto-switch to Live Draft / Advice when entering Champ Select OR when your Ban/Pick turn newly begins
              if (
                (isLiveChampSelect && !prevChampSelectRef.current) ||
                (isMyTurnNow && !prevMyTurnRef.current)
              ) {
                setAppView("draft");
                setCenterTab("advice");
              }
              const leftChampSelect = prevChampSelectRef.current && !isLiveChampSelect;
              prevChampSelectRef.current = isLiveChampSelect;
              prevMyTurnRef.current = isMyTurnNow;
              if (
                (isLiveChampSelect && !nextDraft.is_my_turn) ||
                (leftChampSelect && nextDraft.source !== "simulator")
              ) {
                if (leftChampSelect) {
                  lastTurnIdRef.current = "";
                  lastChimeKeyRef.current = "";
                }
                commitRecommendation(null);
                setLoadingRec(false);
                setRefiningAi(false);
                clearAiPushNotice();
              } else {
                const curRec = latestRecRef.current;
                if (
                  curRec &&
                  curRec.game_mode &&
                  nextDraft.game_mode &&
                  curRec.game_mode !== nextDraft.game_mode
                ) {
                  commitRecommendation(null);
                }
              }
              break;
            }
            case "live_game_state": {
              const nextLive = msg.payload as LiveGameState;
              setLiveGame((prev) => (sameLiveGameSnapshot(prev, nextLive) ? prev : nextLive));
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
            case "mayhem_overlay_state": {
              const nextOverlay = msg.payload as MayhemOverlayState;
              setOverlayState((prev) => (sameOverlaySnapshot(prev, nextOverlay) ? prev : nextOverlay));
              break;
            }
            case "recommendation_loading":
              setRefiningAi(true);
              if (!latestRecRef.current) {
                setLoadingRec(true);
              }
              break;
            case "recommendation_cleared":
              lastTurnIdRef.current = "";
              commitRecommendation(null);
              setLoadingRec(false);
              setRefiningAi(false);
              setExpandedCards({});
              setRecFilter("all");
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
            case "ai_refinement_stopped": {
              setLoadingRec(false);
              setRefiningAi(false);
              const stopReason = String(
                (msg.payload as { reason?: string } | undefined)?.reason || ""
              );
              if (stopReason && stopReason !== "superseded") {
                pushToast(`AI background skipped: ${stopReason.slice(0, 120)}`, "warn");
              }
              break;
            }
            case "recommendation_pushed": {
              const rec = msg.payload as DraftRecommendationResponse;
              const prev = latestRecRef.current;
              if (
                prev &&
                !prev.is_preliminary &&
                rec.is_preliminary &&
                prev.generated_at >= rec.generated_at
              ) {
                break;
              }
              const isPrelim = Boolean(rec.is_preliminary);
              const isAgenticAi = isAgenticRecommendation(rec);
              const turnKey = `${rec.game_mode}:${rec.turn_type}:${rec.role}`;
              const isSameTurn = lastTurnIdRef.current === turnKey;
              lastTurnIdRef.current = turnKey;
              commitRecommendation(rec);
              setLoadingRec(false);
              setRefiningAi(isPrelim);
              setErrorMsg("");
              if (!isSameTurn) {
                setExpandedCards({});
                setRecFilter("all");
              }
              if (isPrelim) {
                clearAiPushNotice();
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
                evt.reason === "soft_budget_exceeded"
              ) {
                setFailoverAlert(evt);
                pushToast(`LLM Failover: ${evt.from_provider} → ${evt.to_provider}`, "warn");
              } else if (
                evt.from_provider !== "statistical_fallback" &&
                evt.to_provider === "statistical_fallback"
              ) {
                const detail = evt.detail || evt.reason || "unavailable";
                pushToast(
                  `${formatProviderLabel(evt.from_provider)} fallback → Statistical (${detail.slice(0, 100)})`,
                  "warn"
                );
              }
              break;
            }
            case "provider_status":
              setProviders(msg.payload as ProviderHealth[]);
              break;
            case "player_profile":
              setProfile(msg.payload as PlayerProfile);
              break;
            case "update_status": {
              const nextUpd = msg.payload as UpdateStatus;
              const prevVersion = lastSeenUpdateVersionRef.current;
              const nextVersion = nextUpd.latest_version || "";
              const versionChanged = Boolean(nextVersion && nextVersion !== prevVersion);
              if (nextVersion) lastSeenUpdateVersionRef.current = nextVersion;
              setUpdateStatus(nextUpd);
              if (
                nextUpd.state === "downloading" ||
                nextUpd.state === "installing" ||
                (nextUpd.state === "ready_to_install" && (!nextUpd.deferred_reason || versionChanged))
              ) {
                setUpdateBannerDismissed(false);
              }
              break;
            }
          }
        } catch {
          // ignore malformed event
        }
      };
    };

    connect();
    return () => {
      disposed = true;
      document.removeEventListener("visibilitychange", onVisibility);
      if (reconnectTimer) window.clearTimeout(reconnectTimer);
      if (pingTimer) window.clearInterval(pingTimer);
      ws?.close();
    };
  }, [clearAiPushNotice, commitRecommendation, pushToast, triggerAgenticAiNotice]);

  const applyRestRecommendation = useCallback(
    (rec: DraftRecommendationResponse | null) => {
      if (!rec) {
        lastTurnIdRef.current = "";
        clearAiPushNotice();
        commitRecommendation(null);
        setRefiningAi(false);
        setExpandedCards({});
        setRecFilter("all");
        return;
      }
      const prev = latestRecRef.current;
      if (prev && prev.generated_at > rec.generated_at) {
        return;
      }
      // Never let an earlier preliminary HTTP response overwrite a finalized AI answer already pushed via WS
      if (
        prev &&
        !prev.is_preliminary &&
        rec.is_preliminary &&
        prev.generated_at >= rec.generated_at
      ) {
        return;
      }
      const turnKey = `${rec.game_mode}:${rec.turn_type}:${rec.role}`;
      if (lastTurnIdRef.current !== turnKey) {
        lastTurnIdRef.current = turnKey;
        setExpandedCards({});
        setRecFilter("all");
      }
      if (rec.is_preliminary) {
        clearAiPushNotice();
      } else if (isAgenticRecommendation(rec) && rec.generated_at !== lastAiNotifiedAtRef.current) {
        lastAiNotifiedAtRef.current = rec.generated_at;
        triggerAgenticAiNotice(rec);
      }
      commitRecommendation(rec);
      setRefiningAi(Boolean(rec.is_preliminary));
    },
    [clearAiPushNotice, commitRecommendation, triggerAgenticAiNotice]
  );

  const simulatorTurnType =
    draft?.source === "simulator" &&
    (draft.turn_action_type === "ban" || draft.turn_action_type === "pick")
      ? draft.turn_action_type
      : undefined;

  const handleRefreshAdvice = useCallback(
    async (turnOverride?: "ban" | "pick") => {
      const reqId = ++navReqIdRef.current;
      const effectiveTurnType = turnOverride ?? simulatorTurnType;
      setLoadingRec(true);
      setErrorMsg("");
      try {
        const rec = await api.recommend(effectiveTurnType);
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
    [applyRestRecommendation, pushToast, simulatorTurnType]
  );

  const handleInlineRoleSwitch = useCallback(
    async (nextRole: RoleName) => {
      if (switchingRole) return;
      setSwitchingRole(true);
      const reqId = ++navReqIdRef.current;
      try {
        const autoRec = Boolean(draft?.is_my_turn);
        const res = await api.switchRole(nextRole, autoRec);
        if (reqId !== navReqIdRef.current) return;
        setDraft(res.draft_state);
        applyRestRecommendation(res.latest_recommendation);
        pushToast(`Switched lane focus to ${nextRole}`, "info");
      } catch (err) {
        if (reqId !== navReqIdRef.current) return;
        const msg = err instanceof Error ? err.message : "Failed to switch lane role.";
        pushToast(msg, "warn");
      } finally {
        if (reqId === navReqIdRef.current) setSwitchingRole(false);
      }
    },
    [switchingRole, draft, applyRestRecommendation, pushToast]
  );

  const handleSyncLiveClient = useCallback(async () => {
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

  const refreshLiveGame = useCallback(
    async (forceFresh = false) => {
      const reqId = ++liveGameReqRef.current;
      setIsRefreshingLiveGame(true);
      try {
        const res = await api.getMayhemLiveGame();
        if (reqId !== liveGameReqRef.current) return;
        if (res?.live_game) {
          setLiveGame((prev) =>
            sameLiveGameSnapshot(prev, res.live_game, !forceFresh) ? prev : res.live_game
          );
        }
        if (res?.suggested_champion) {
          setSuggestedMayhemChamp(res.suggested_champion);
        }
      } catch (err) {
        if (reqId !== liveGameReqRef.current) return;
        pushToast(
          err instanceof Error ? err.message : "Could not refresh live match stats.",
          "warn"
        );
      } finally {
        if (reqId === liveGameReqRef.current) {
          setIsRefreshingLiveGame(false);
        }
      }
    },
    [pushToast]
  );

  useEffect(() => {
    if (appView !== "live_stats") return;
    let cancelled = false;
    const reqId = ++liveGameReqRef.current;
    api
      .getMayhemLiveGame()
      .then((res) => {
        if (cancelled || reqId !== liveGameReqRef.current) return;
        if (res?.live_game) {
          setLiveGame((prev) => (sameLiveGameSnapshot(prev, res.live_game) ? prev : res.live_game));
        }
        if (res?.suggested_champion) {
          setSuggestedMayhemChamp(res.suggested_champion);
        }
      })
      .catch(() => {
        // ignore transient offline live-game refresh failures
      });
    return () => {
      cancelled = true;
    };
  }, [appView]);

  const handleOpenMayhemInGame = useCallback(() => {
    const selfChamp = draft?.my_team.find((s) => s.is_self && s.champion_name)?.champion_name;
    if (selfChamp) setSuggestedMayhemChamp(selfChamp);
    setAppView("mayhem_ingame");
  }, [draft]);

  const handleInspectMayhemAugments = useCallback((championName: string) => {
    setSuggestedMayhemChamp(championName);
    setAppView("mayhem_ingame");
  }, []);

  const handleSelectScenario = useCallback(
    async (scenarioId: string, stepIndex = 0) => {
      const reqId = ++navReqIdRef.current;
      setSwitchingScenario(true);
      setLoadingRec(true);
      setErrorMsg("");
      try {
        const res = await api.selectSimulatorScenario(scenarioId, stepIndex, true);
        if (reqId !== navReqIdRef.current) return;
        setActiveScenarioId(scenarioId);
        setScenarioStepIndex(stepIndex);
        setDraft(res.draft_state);
        applyRestRecommendation(res.latest_recommendation);
        setAppView("draft");
        setCenterTab("advice");
      } catch (err) {
        if (reqId !== navReqIdRef.current) return;
        const msg = err instanceof Error ? err.message : "Could not load practice scenario.";
        setErrorMsg(msg);
        pushToast(msg, "warn");
      } finally {
        if (reqId === navReqIdRef.current) {
          setSwitchingScenario(false);
          setLoadingRec(false);
        }
      }
    },
    [applyRestRecommendation, pushToast]
  );

  const handleEnterPractice = useCallback(async () => {
    if (scenarios.length === 0) {
      try {
        const meta = await api.listSimulatorScenarios();
        setScenarios(meta.scenarios);
      } catch {
        // Proceed with default scenario even if list request fails
      }
    }
    await handleSelectScenario("mid_ranked_draft", 2);
    pushToast("Practice Sandbox loaded — try switching scenarios or stepping turns", "info");
  }, [scenarios.length, handleSelectScenario, pushToast]);

  const handleStepScenario = useCallback(
    async (direction: "prev" | "next") => {
      const reqId = ++navReqIdRef.current;
      setSwitchingScenario(true);
      setLoadingRec(true);
      setErrorMsg("");
      try {
        const res = await api.stepSimulator(direction);
        if (reqId !== navReqIdRef.current) return;
        const curSc = scenarios.find((s) => s.scenario_id === activeScenarioId);
        const count = curSc?.step_count ?? 1;
        setScenarioStepIndex((prev) =>
          count > 1 ? (prev + (direction === "next" ? 1 : -1) + count) % count : 0
        );
        setDraft(res.draft_state);
        applyRestRecommendation(res.latest_recommendation);
      } catch (err) {
        if (reqId !== navReqIdRef.current) return;
        const msg = err instanceof Error ? err.message : "Could not step practice scenario.";
        setErrorMsg(msg);
        pushToast(msg, "warn");
      } finally {
        if (reqId === navReqIdRef.current) {
          setSwitchingScenario(false);
          setLoadingRec(false);
        }
      }
    },
    [scenarios, activeScenarioId, applyRestRecommendation, pushToast]
  );

  const handleEditSlot = useCallback((team: "my" | "their", slot: DraftSlot) => {
    setPickerTarget({
      kind: "slot",
      team,
      cellId: slot.cell_id,
      label: slot.display_label,
      currentName: slot.champion_name || slot.intent_champion_name || "",
    });
  }, []);

  const handleEditBan = useCallback((team: "my" | "their", existingBan: BanEntry | null) => {
    setPickerTarget({
      kind: "ban",
      team,
      existingName: existingBan?.champion_name || "",
    });
  }, []);

  const handlePickerSelect = useCallback(
    async (championName: string) => {
      const target = pickerTarget;
      if (!target) return;
      setPickerTarget(null);
      const reqId = ++navReqIdRef.current;
      setLoadingRec(true);
      setErrorMsg("");
      try {
        if (target.kind === "slot") {
          const res = await api.editBoardSlot({
            team: target.team,
            cell_id: target.cellId,
            champion_name: championName,
            auto_recommend: Boolean(draft?.is_my_turn),
          });
          if (reqId !== navReqIdRef.current) return;
          setDraft(res.draft_state);
          applyRestRecommendation(res.latest_recommendation);
          pushToast(`Set ${target.label} → ${championName}`, "info");
        } else if (target.kind === "ban") {
          if (target.existingName) {
            await api.editBoardBan({
              team: target.team,
              champion_name: target.existingName,
              action: "remove",
              auto_recommend: false,
            });
          }
          const res = await api.editBoardBan({
            team: target.team,
            champion_name: championName,
            action: "add",
            auto_recommend: Boolean(draft?.is_my_turn),
          });
          if (reqId !== navReqIdRef.current) return;
          setDraft(res.draft_state);
          applyRestRecommendation(res.latest_recommendation);
          pushToast(`Updated ban → ${championName}`, "info");
        } else {
          const res = await api.editBoardBench({
            champion_name: championName,
            action: "add",
            auto_recommend: true,
          });
          if (reqId !== navReqIdRef.current) return;
          setDraft(res.draft_state);
          applyRestRecommendation(res.latest_recommendation);
          pushToast(`Added ${championName} to ARAM bench`, "info");
        }
      } catch (err) {
        if (reqId !== navReqIdRef.current) return;
        const msg = err instanceof Error ? err.message : "Could not update sandbox board.";
        pushToast(msg, "warn");
      } finally {
        if (reqId === navReqIdRef.current) setLoadingRec(false);
      }
    },
    [pickerTarget, draft, applyRestRecommendation, pushToast]
  );

  const handlePickerClear = useCallback(async () => {
    const target = pickerTarget;
    if (!target || target.kind === "bench") return;
    setPickerTarget(null);
    const reqId = ++navReqIdRef.current;
    setLoadingRec(true);
    try {
      const res =
        target.kind === "slot"
          ? await api.editBoardSlot({
              team: target.team,
              cell_id: target.cellId,
              champion_name: "",
              auto_recommend: Boolean(draft?.is_my_turn),
            })
          : await api.editBoardBan({
              team: target.team,
              champion_name: target.existingName,
              action: "remove",
              auto_recommend: Boolean(draft?.is_my_turn),
            });
      if (reqId !== navReqIdRef.current) return;
      setDraft(res.draft_state);
      applyRestRecommendation(res.latest_recommendation);
      pushToast(
        target.kind === "slot" ? `Cleared ${target.label}` : `Removed ban ${target.existingName}`,
        "info"
      );
    } catch (err) {
      if (reqId !== navReqIdRef.current) return;
      pushToast(err instanceof Error ? err.message : "Could not clear entry.", "warn");
    } finally {
      if (reqId === navReqIdRef.current) setLoadingRec(false);
    }
  }, [pickerTarget, draft, applyRestRecommendation, pushToast]);

  const handleBenchSwap = useCallback(
    async (championName: string) => {
      const reqId = ++navReqIdRef.current;
      setLoadingRec(true);
      try {
        const res = await api.editBoardBench({
          champion_name: championName,
          action: "swap_self",
          auto_recommend: true,
        });
        if (reqId !== navReqIdRef.current) return;
        setDraft(res.draft_state);
        applyRestRecommendation(res.latest_recommendation);
        pushToast(`Swapped roll → ${championName}`, "success");
      } catch (err) {
        if (reqId !== navReqIdRef.current) return;
        pushToast(err instanceof Error ? err.message : "Could not swap bench champion.", "warn");
      } finally {
        if (reqId === navReqIdRef.current) setLoadingRec(false);
      }
    },
    [applyRestRecommendation, pushToast]
  );

  const handleBenchRemove = useCallback(
    async (championName: string) => {
      const reqId = ++navReqIdRef.current;
      setLoadingRec(true);
      try {
        const res = await api.editBoardBench({
          champion_name: championName,
          action: "remove",
          auto_recommend: true,
        });
        if (reqId !== navReqIdRef.current) return;
        setDraft(res.draft_state);
        applyRestRecommendation(res.latest_recommendation);
      } catch (err) {
        if (reqId !== navReqIdRef.current) return;
        pushToast(err instanceof Error ? err.message : "Could not remove bench champion.", "warn");
      } finally {
        if (reqId === navReqIdRef.current) setLoadingRec(false);
      }
    },
    [applyRestRecommendation, pushToast]
  );

  const handlePracticeTurnToggle = useCallback(
    async (turnType: "ban" | "pick") => {
      setDraft((prev) => (prev ? { ...prev, turn_action_type: turnType, is_my_turn: true } : prev));
      await handleRefreshAdvice(turnType);
    },
    [handleRefreshAdvice]
  );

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
    if (res.config.riot.preferred_role) {
      setMetaRole(res.config.riot.preferred_role);
    }
    pushToast("Settings saved locally", "success");

    const opggChanged =
      Boolean(patch.opgg) &&
      (!prevOpgg ||
        prevOpgg.ranking_priority !== res.config.opgg.ranking_priority ||
        prevOpgg.min_pick_rate !== res.config.opgg.min_pick_rate ||
        prevOpgg.tier !== res.config.opgg.tier);
    if (opggChanged && inActiveDraft && draft?.is_my_turn) {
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

  const handleCheckUpdates = async () => {
    try {
      const st = await api.checkForUpdates(true, Boolean(config?.updates?.auto_install));
      if (st.latest_version) lastSeenUpdateVersionRef.current = st.latest_version;
      setUpdateStatus(st);
      if (st.update_available) {
        setUpdateBannerDismissed(false);
        pushToast(`DraftSage v${st.latest_version} is available!`, "success");
      } else if (st.state === "up_to_date") {
        pushToast(`DraftSage v${st.current_version} is up to date`, "info");
      } else if (st.error) {
        pushToast(st.error, "warn");
      }
    } catch (err) {
      pushToast(err instanceof Error ? err.message : "Could not check for updates", "warn");
    }
  };

  const handleInstallUpdate = async () => {
    try {
      setUpdateBannerDismissed(false);
      const st = await api.installUpdate();
      if (st.latest_version) lastSeenUpdateVersionRef.current = st.latest_version;
      setUpdateStatus(st);
      if (st.state === "installing") {
        pushToast(`Installing DraftSage v${st.latest_version} — relaunching automatically...`, "success");
      } else if (st.state === "downloading" || st.state === "verifying") {
        pushToast(`Downloading DraftSage v${st.latest_version} — will install & relaunch automatically`, "info");
      } else if (st.error) {
        pushToast(st.error, "warn");
      }
    } catch (err) {
      pushToast(err instanceof Error ? err.message : "Update install failed", "warn");
    }
  };

  const handleDeferUpdate = async () => {
    try {
      const st = await api.deferUpdate();
      if (st.latest_version) lastSeenUpdateVersionRef.current = st.latest_version;
      setUpdateStatus(st);
    } catch {
      // ignore
    }
    setUpdateBannerDismissed(true);
  };

  const filteredRecommendations = useMemo(() => {
    const recs = recommendation?.recommendations ?? [];
    const isBanTurn = recommendation?.turn_type === "ban";
    if (recFilter === "all") return recs;
    if (recFilter === "winrate") {
      return [...recs].sort((a, b) => b.meta_win_rate - a.meta_win_rate || a.rank - b.rank);
    }
    if (recFilter === "comfort") {
      if (isBanTurn) {
        const protectScore = (r: (typeof recs)[number]) => {
          const badges = r.signal_badges ?? [];
          const notes = r.counter_notes.join(" ").toLowerCase();
          let sc = 0;
          if (badges.some((b) => b.includes("Hover Counter"))) sc += 40;
          if (badges.some((b) => b.includes("Ally Shield"))) sc += 30;
          if (badges.some((b) => b.includes("Pool Shield"))) sc += 20;
          if (badges.some((b) => b.includes("Comp Threat") || b.includes("B1 Power Ban") || b.includes("Flex Threat"))) sc += 15;
          if (notes.includes("hover")) sc += 20;
          if (notes.includes("ally")) sc += 12;
          return sc;
        };
        return [...recs].sort((a, b) => protectScore(b) - protectScore(a) || a.rank - b.rank);
      }
      const comfortTier = (r: (typeof recs)[number]): number => {
        const badges = r.signal_badges ?? [];
        const isColdForm = badges.some((b) => /cold form/i.test(b));
        const isRusty = badges.some((b) => /^rusty$/i.test(b.trim()));
        if (isColdForm) return 0;
        if (isRusty) return 1;
        const rTag = r.tag.toLowerCase();
        const hasComfort =
          r.personal_games > 0 ||
          r.mastery_points >= 10_000 ||
          rTag.includes("mastery") ||
          rTag.includes("comfort");
        return hasComfort ? 3 : 2;
      };
      return [...recs].sort((a, b) => {
        const aTier = comfortTier(a);
        const bTier = comfortTier(b);
        if (bTier !== aTier) return bTier - aTier;
        if (aTier === 3) {
          const wrDiff = (b.personal_win_rate ?? 0) - (a.personal_win_rate ?? 0);
          if (wrDiff !== 0) return wrDiff;
        }
        return (
          b.personal_games - a.personal_games ||
          b.mastery_points - a.mastery_points ||
          a.rank - b.rank
        );
      });
    }
    if (recFilter === "counter") {
      return [...recs].sort((a, b) => b.matchup_delta - a.matchup_delta || a.rank - b.rank);
    }
    if (recFilter === "synergy") {
      const synScore = (r: (typeof recs)[number]) => {
        const badges = r.signal_badges ?? [];
        const notesText = r.synergy_notes.join(" ").toLowerCase();
        let sc = 0;
        if (badges.some((b) => b.includes("Duo") && !b.startsWith("⚠"))) sc += 30;
        if (badges.some((b) => /Mid\+Jgl|Top\+Jgl|Wombo/i.test(b))) sc += 26;
        if (
          badges.some((b) =>
            /Balance|Frontline|Engage|Hard CC|Blind-Safe|Tempo|Combo Deny|Comp Threat|Win-Con Fit|Gank Synergy|Flex Blind|Gank-Safe/i.test(
              b
            )
          )
        ) {
          sc += 16;
        }
        if (badges.some((b) => b.includes("Weak Duo"))) sc -= 25;
        if (
          r.tag.toLowerCase().includes("synergy") ||
          r.tag.toLowerCase().includes("comp") ||
          r.tag.toLowerCase().includes("combo")
        ) {
          sc += 12;
        }
        if (
          notesText.includes("bot+sup") ||
          notesText.includes("duo wr") ||
          notesText.includes("denies")
        ) {
          sc += 10;
        }
        return sc;
      };
      return [...recs].sort((a, b) => synScore(b) - synScore(a) || a.rank - b.rank);
    }
    return recs;
  }, [recommendation, recFilter]);

  // Global keyboard shortcuts for fast 30-second live draft execution
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      const tag = target?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || target?.isContentEditable) {
        if (e.key === "Escape") {
          setSettingsOpen(false);
          setWizardOpen(false);
          setComplianceOpen(false);
          setShortcutsOpen(false);
          setPickerTarget(null);
        }
        return;
      }
      if (e.metaKey || e.ctrlKey || e.altKey) return;

      if (e.key === "Escape") {
        setSettingsOpen(false);
        setWizardOpen(false);
        setComplianceOpen(false);
        setShortcutsOpen(false);
        setPickerTarget(null);
      } else if (e.key === "?" && !settingsOpen && !wizardOpen && !complianceOpen && !pickerTarget) {
        e.preventDefault();
        setShortcutsOpen((v) => !v);
      } else if (settingsOpen || wizardOpen || complianceOpen || shortcutsOpen || pickerTarget) {
        return;
      } else if (e.key === ",") {
        e.preventDefault();
        setSettingsOpen(true);
      } else if (appView !== "draft") {
        return;
      } else if ((e.key === "r" || e.key === "R") && inActiveDraft && draft?.is_my_turn) {
        e.preventDefault();
        handleRefreshAdvice();
      } else if (
        ["1", "2", "3", "4"].includes(e.key) &&
        centerTab === "advice" &&
        inActiveDraft &&
        filteredRecommendations.length > 0
      ) {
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
  }, [
    appView,
    centerTab,
    inActiveDraft,
    draft?.is_my_turn,
    filteredRecommendations,
    handleRefreshAdvice,
    copyChampionName,
    settingsOpen,
    wizardOpen,
    complianceOpen,
    shortcutsOpen,
    pickerTarget,
  ]);

  const activeProvider = useMemo(
    () =>
      providers.find((p) => p.provider_id === recommendation?.provider_used) ||
      providers.find((p) => p.status === "active") ||
      providers.find((p) => p.status === "ready"),
    [providers, recommendation]
  );

  const unavailableNames = useMemo(() => {
    const set = new Set<string>();
    if (!draft || !inActiveDraft) return set;
    draft.my_bans.forEach((b) => b.champion_name && set.add(b.champion_name.toLowerCase()));
    draft.their_bans.forEach((b) => b.champion_name && set.add(b.champion_name.toLowerCase()));
    draft.my_team.forEach((s) => {
      if (s.is_self && (isAramMode || !s.locked_in)) return;
      if (s.champion_name) set.add(s.champion_name.toLowerCase());
    });
    draft.their_team.forEach((s) => s.champion_name && set.add(s.champion_name.toLowerCase()));
    return set;
  }, [draft, inActiveDraft, isAramMode]);

  const handleOpenSettings = useCallback(() => setSettingsOpen(true), []);
  const handleRefreshExplorerMeta = useCallback(() => {
    void loadOpggMeta(activeMetaRole, true, activeMetaGameMode);
  }, [loadOpggMeta, activeMetaRole, activeMetaGameMode]);
  const handleRefreshDraftMeta = useCallback(() => {
    void loadOpggMeta(draft?.local_role, true, draft?.game_mode);
  }, [loadOpggMeta, draft?.local_role, draft?.game_mode]);

  const turnBannerClass = draft?.is_my_turn
    ? draft.turn_action_type === "ban"
      ? "panel turn-banner turn-banner--ban"
      : "panel turn-banner turn-banner--pick"
    : "panel turn-banner";

  const alliesConsidered =
    (recommendation?.board_picks_considered.allies_locked?.length ?? 0) +
    (recommendation?.board_picks_considered.allies_hovered?.length ?? 0);
  const enemiesConsidered = recommendation?.board_picks_considered.enemies_revealed?.length ?? 0;
  const bansConsidered = recommendation?.board_picks_considered.bans?.length ?? 0;
  const benchConsidered = recommendation?.board_picks_considered.bench?.length ?? benchChampions.length;
  const laneRead = recommendation?.lane_matchup_read;

  const liveStatus = formatGameflowStatus(draft?.gameflow_phase, Boolean(draft?.lcu_connected));

  // Reusable sidebar panels (LLM Failover Chain + Live Data Provenance)
  const sidebarPanels = (
    <>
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
              {profile && profile.data_source !== "demo_profile"
                ? recommendation?.data_sources.riot_profile || profile.data_source
                : "Optional (Unlinked)"}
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
            <span className="kv-val">
              Patch {recommendation?.data_sources.ddragon_patch || ddragonPatch || "latest"}
            </span>
          </div>
          <div className="kv-row">
            <span className="kv-key">Compliance</span>
            <span className="kv-val" style={{ color: "var(--emerald)" }}>
              Read-Only · Anon
            </span>
          </div>
        </div>
      </section>
    </>
  );

  // Reusable personal Riot champion pool strip (only shows real synced Riot profile; clean connect prompt when unlinked)
  const hasLinkedRiotProfile = Boolean(profile && profile.data_source !== "demo_profile");
  const riotPoolPanel = hasLinkedRiotProfile && profile ? (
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
  ) : (
    <section className="panel" aria-label="Link Riot Account">
      <div className="riot-link-strip">
        <div>
          <h2 className="panel-title">Personal Match History &amp; Mastery (Optional)</h2>
          <p>
            DraftSage already ranks picks using live OP.GG counters, win rates &amp; team synergy. Link your Riot ID to
            add personal comfort &amp; mastery tie-breakers.
          </p>
        </div>
        <button
          id="connect-riot-id-btn"
          type="button"
          className="btn btn--ghost"
          onClick={() => setWizardOpen(true)}
        >
          <Sparkles size={13} /> Connect Riot ID
        </button>
      </div>
    </section>
  );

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

        {/* Clean 4-Tab Real-Player Navigation */}
        <nav className="mode-nav-group" aria-label="Primary Navigation">
          <button
            id="nav-live-draft-btn"
            type="button"
            className={`mode-nav-btn ${
              appView === "draft" ? "mode-nav-btn--active mode-nav-btn--live" : ""
            }`}
            onClick={() => {
              setAppView("draft");
              setCenterTab("advice");
            }}
            title={
              draft?.source === "simulator"
                ? "Active Draft Practice Sandbox — click Exit Practice to return to live sync"
                : draft?.lcu_connected
                ? `Connected to League Client (${draft.gameflow_phase})`
                : "Live League of Legends Draft, ARAM & Mayhem Companion"
            }
          >
            <span className="status-dot" />
            {draft?.source === "simulator"
              ? `Practice · ${modeLabel}`
              : draft?.lcu_connected
              ? `Live · ${liveStatus.short}`
              : "Draft"}
          </button>

          <button
            id="nav-live-stats-btn"
            type="button"
            className={`mode-nav-btn ${
              appView === "live_stats" ? "mode-nav-btn--active mode-nav-btn--live" : ""
            }`}
            onClick={() => setAppView("live_stats")}
            title="Live match stats, items, enemy comp counts & Mayhem augment milestones"
          >
            {liveGame?.in_game && <span className="status-dot" />}
            <Activity size={13} />
            Stats
          </button>

          <button
            id="nav-opgg-meta-btn"
            type="button"
            className={`mode-nav-btn ${appView === "opgg_meta" ? "mode-nav-btn--active" : ""}`}
            onClick={() => setAppView("opgg_meta")}
            title="Live OP.GG Win-Rate Meta Leaderboard (WR > Tier) for Ranked, ARAM & Mayhem"
          >
            <TrendingUp size={13} />
            Meta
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
            <Sparkles size={13} />
            Augments
          </button>

          {(appView === "mayhem_ingame" || liveGame?.is_mayhem || overlayState?.visible) && (
            <button
              id="nav-hud-toggle-btn"
              type="button"
              className={`mode-nav-btn ${
                overlayState?.visible ? "mode-nav-btn--active mode-nav-btn--live" : ""
              }`}
              onClick={() => {
                void api
                  .toggleOverlay()
                  .then((next) => {
                    setOverlayState(next);
                    if (next.visible && !next.native_overlay_supported) {
                      window.open(
                        "/?mode=overlay",
                        "draftsage_augment_hud",
                        "width=860,height=320,menubar=no,toolbar=no,location=no,status=no"
                      );
                    }
                  })
                  .catch(() => {});
              }}
              title="Toggle embedded in-game Augment HUD overlay"
            >
              <Eye size={13} />
              {overlayState?.visible ? "HUD On" : "HUD"}
            </button>
          )}
        </nav>

        <div className="header-controls">
          <button
            id="provider-status-pill"
            className={`status-chip ${failoverAlert ? "status-chip--failover" : ""}`}
            onClick={() => setSettingsOpen(true)}
            title="Configure LLM provider priority and Antigravity -> Gemini API failover"
          >
            <Cpu size={13} />
            <span>{activeProvider?.display_name.split(" (")[0] ?? "Instant Engine"}</span>
            {wsConnected ? (
              <span className="mono" style={{ opacity: 0.65 }}>· WS</span>
            ) : (
              <span className="ws-reconnecting-tag" title="Reconnecting live sync to local backend...">
                · Reconnecting
              </span>
            )}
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
              type="button"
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

            <button
              id="open-shortcuts-btn"
              type="button"
              className="btn btn--ghost btn--icon"
              onClick={() => setShortcutsOpen(true)}
              title="Keyboard Shortcuts Guide (Shortcut: ?)"
              aria-label="Keyboard shortcuts"
            >
              <Keyboard size={14} />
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

      {/* Non-Intrusive Auto-Update Banner (Hidden when up to date) */}
      {updateStatus &&
        !updateBannerDismissed &&
        (["available", "downloading", "verifying", "ready_to_install", "installing"].includes(
          updateStatus.state
        ) ||
          (updateStatus.state === "error" && Boolean(updateStatus.error))) && (
          <div
            id="app-update-banner"
            className={`update-banner ${
              updateStatus.state === "ready_to_install" || updateStatus.state === "installing"
                ? "update-banner--ready"
                : ""
            }`}
            role="status"
            aria-live="polite"
          >
            <div className="update-banner-left">
              <Download size={16} color="var(--gold-bright)" style={{ flexShrink: 0 }} />
              <div className="update-banner-text">
                <div className="update-banner-title">
                  {updateStatus.state === "downloading" ? (
                    <span>
                      Downloading v{updateStatus.latest_version} ({Math.round(updateStatus.progress_pct)}%)
                    </span>
                  ) : updateStatus.state === "verifying" ? (
                    <span>Verifying v{updateStatus.latest_version}...</span>
                  ) : updateStatus.state === "installing" ? (
                    <span>Installing v{updateStatus.latest_version}...</span>
                  ) : updateStatus.state === "ready_to_install" ? (
                    <span>
                      v{updateStatus.latest_version} ready
                      {updateStatus.auto_install_countdown > 0
                        ? ` (${updateStatus.auto_install_countdown}s)`
                        : ""}
                    </span>
                  ) : updateStatus.state === "error" ? (
                    <span>Update error</span>
                  ) : (
                    <span>v{updateStatus.latest_version} available</span>
                  )}
                  {updateStatus.sha256_verified && (
                    <span className="meta-pill meta-pill--emerald">SHA-256 Verified</span>
                  )}
                </div>

                {updateStatus.state === "downloading" ? (
                  <div className="update-progress-track">
                    <div
                      className="update-progress-fill"
                      style={{ width: `${Math.min(100, Math.max(4, updateStatus.progress_pct))}%` }}
                    />
                  </div>
                ) : (
                  <div className="update-banner-sub">
                    {updateStatus.state === "error"
                      ? updateStatus.error
                      : updateStatus.deferred_reason ||
                        (updateStatus.state === "ready_to_install"
                          ? "Ready to install"
                          : updateStatus.state === "verifying"
                          ? "Checking SHA-256"
                          : updateStatus.state === "installing"
                          ? "Relaunching..."
                          : updateStatus.can_auto_install
                          ? "Auto-updates when idle"
                          : "Source build")}
                  </div>
                )}
              </div>
            </div>

            <div className="update-banner-actions">
              {updateStatus.can_auto_install &&
                (updateStatus.state === "available" ||
                  updateStatus.state === "ready_to_install" ||
                  updateStatus.state === "error") && (
                  <button
                    id="banner-install-update-btn"
                    type="button"
                    className="btn btn--primary"
                    style={{ padding: "5px 11px", fontSize: 12 }}
                    onClick={
                      updateStatus.state === "error" && !updateStatus.update_available
                        ? handleCheckUpdates
                        : handleInstallUpdate
                    }
                  >
                    {updateStatus.state === "error" && !updateStatus.update_available ? (
                      <RefreshCw size={13} />
                    ) : (
                      <Download size={13} />
                    )}
                    {updateStatus.state === "ready_to_install"
                      ? "Restart & Update Now"
                      : updateStatus.state === "error"
                      ? "Retry Update"
                      : "Download & Install"}
                  </button>
                )}

              {(!updateStatus.can_auto_install || updateStatus.state === "error") && updateStatus.release_url && (
                <a
                  href={updateStatus.release_url}
                  target="_blank"
                  rel="noreferrer"
                  className={updateStatus.can_auto_install ? "btn btn--ghost" : "btn btn--primary"}
                  style={{ padding: "5px 11px", fontSize: 12 }}
                >
                  <ExternalLink size={13} /> {updateStatus.state === "error" ? "Manual Download" : "View Release"}
                </a>
              )}

              {updateStatus.state !== "installing" && (
                <button
                  id="banner-defer-update-btn"
                  type="button"
                  className="btn btn--ghost"
                  style={{ padding: "5px 9px", fontSize: 12 }}
                  onClick={handleDeferUpdate}
                >
                  Later
                </button>
              )}
            </div>
          </div>
        )}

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
              overlayState={overlayState}
              onOverlayStateChange={setOverlayState}
              overlayConfig={config?.overlay}
              onOpenSettings={handleOpenSettings}
            />
          </Suspense>
        </main>
      ) : appView === "live_stats" ? (
        <main className="live-stats-shell">
          <Suspense
            fallback={
              <div className="loading-state" style={{ minHeight: 240 }}>
                <div className="spinner" />
                <span>Loading stats...</span>
              </div>
            }
          >
            <LiveStatsView
              liveGame={liveGame}
              isRefreshing={isRefreshingLiveGame}
              onOpenMayhem={handleOpenMayhemInGame}
              onRefresh={() => void refreshLiveGame(true)}
            />
          </Suspense>
        </main>
      ) : appView === "opgg_meta" ? (
        <main className="meta-shell">
          <section className="panel meta-explorer-panel" aria-label="OP.GG Win-Rate Meta Explorer">
            <div className="meta-explorer-toolbar">
              <div className="meta-explorer-filters">
                <span className="kpi-label">Summoner&apos;s Rift:</span>
                <div className="filter-pills">
                  {META_ROLES.map((r) => (
                    <button
                      key={r.id}
                      id={`meta-role-${r.id.toLowerCase()}`}
                      type="button"
                      className={`pill-btn ${
                        metaMode === "draft" && metaRole === r.id ? "pill-btn--gold" : ""
                      }`}
                      onClick={() => {
                        setMetaMode("draft");
                        setMetaRole(r.id);
                      }}
                    >
                      {r.short}
                    </button>
                  ))}
                </div>
                <span className="meta-filter-divider" aria-hidden="true" />
                <span className="kpi-label">Howling Abyss:</span>
                <div className="filter-pills">
                  <button
                    id="meta-mode-aram"
                    type="button"
                    className={`pill-btn ${metaMode === "aram" ? "pill-btn--gold" : ""}`}
                    onClick={() => setMetaMode("aram")}
                  >
                    ARAM
                  </button>
                  <button
                    id="meta-mode-mayhem"
                    type="button"
                    className={`pill-btn ${metaMode === "aram_mayhem" ? "pill-btn--gold" : ""}`}
                    onClick={() => setMetaMode("aram_mayhem")}
                  >
                    ARAM: Mayhem
                  </button>
                </div>
              </div>
            </div>

            <Suspense
              fallback={
                <div className="loading-state" style={{ minHeight: 320 }}>
                  <div className="spinner" />
                  <span>Loading OP.GG Win-Rate Meta...</span>
                </div>
              }
            >
              <OpggMetaView
                meta={opggMeta}
                loading={loadingOpggMeta}
                error={opggMetaError}
                unavailableNames={unavailableNames}
                hidePersonalForm={!hasLinkedRiotProfile}
                onRefresh={handleRefreshExplorerMeta}
                onCopyChampion={copyChampionName}
                onInspectAugments={handleInspectMayhemAugments}
              />
            </Suspense>
          </section>
        </main>
      ) : !inActiveDraft ? (
        /* Clean 2-Column Live Standby Dashboard (No empty draft rails when not in Champ Select) */
        <main className="standby-layout">
          <div className="center-stage">
            {errorMsg && (
              <div
                className="failover-banner"
                role="alert"
                style={{ borderColor: "var(--red-border)", background: "var(--red-soft)", color: "#fecaca" }}
              >
                <div className="failover-banner-content">
                  <AlertTriangle size={16} style={{ flexShrink: 0, marginTop: 2 }} />
                  <div>
                    <strong>Connection Notice</strong>
                    <p style={{ color: "#fecaca" }}>{errorMsg}</p>
                  </div>
                </div>
                <button
                  type="button"
                  className="btn btn--ghost btn--icon"
                  style={{ color: "#fecaca" }}
                  onClick={() => setErrorMsg("")}
                  title="Dismiss notice"
                  aria-label="Dismiss notice"
                >
                  <X size={14} />
                </button>
              </div>
            )}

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

            <section className="panel" aria-label="DraftSage Readiness Hub" aria-live="polite">
              <div className="standby-hub">
                <div className="standby-panel-header">
                  <div className="turn-headline-group">
                    <div className="turn-eyebrow">
                      <span>{draft?.lcu_connected ? "LEAGUE CLIENT SYNCED" : "LIVE CLIENT STANDBY"}</span>
                      <span>·</span>
                      <span>{liveStatus.short.toUpperCase()}</span>
                      <span>·</span>
                      <span>DRAFT · ARAM · MAYHEM AUTO-DETECT</span>
                    </div>
                    <h2 className="turn-headline">{liveStatus.headline}</h2>
                    <p className="standby-desc" style={{ maxWidth: 640, marginTop: 4 }}>
                      {liveStatus.detail}
                    </p>
                  </div>

                  <div className="turn-actions">
                    <button
                      id="open-draft-practice-btn"
                      type="button"
                      className="btn btn--primary"
                      onClick={() => void handleEnterPractice()}
                      disabled={switchingScenario}
                      title="Try interactive Ranked Draft, ARAM & Mayhem scenarios without launching League"
                    >
                      <Play size={13} /> Try Draft Practice
                    </button>
                    <button
                      id="sync-live-status-btn"
                      type="button"
                      className="btn btn--ghost"
                      onClick={handleSyncLiveClient}
                      disabled={loadingRec}
                      title="Re-check local League of Legends Client status right now"
                    >
                      <RefreshCw size={13} /> Sync Client
                    </button>
                    <button
                      id="open-mayhem-ingame-cta"
                      type="button"
                      className={`btn ${
                        draft?.gameflow_phase === "InProgress" ? "btn--primary" : "btn--ghost"
                      }`}
                      onClick={handleOpenMayhemInGame}
                      title="Live OP.GG ARAM: Mayhem Augment & Refresh Advisor (Zero-LLM)"
                    >
                      <Sparkles size={13} /> In-Game Augments
                    </button>
                  </div>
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
                    id="standby-open-practice-card"
                    type="button"
                    className="standby-quick-card standby-quick-card--practice"
                    onClick={() => void handleEnterPractice()}
                    disabled={switchingScenario}
                  >
                    <strong>Interactive Draft Practice</strong>
                    <span>Try Ranked Draft, counter-picks, ARAM bench swaps &amp; Mayhem — no game needed</span>
                  </button>
                  <button
                    id="standby-open-meta-card"
                    type="button"
                    className="standby-quick-card standby-quick-card--gold"
                    onClick={() => setAppView("opgg_meta")}
                  >
                    <strong>OP.GG Win-Rate Meta</strong>
                    <span>Live patch leaderboard (WR &gt; Tier) for SR lanes, ARAM &amp; Mayhem</span>
                  </button>
                  <button
                    id="standby-open-mayhem-card"
                    type="button"
                    className="standby-quick-card standby-quick-card--mayhem"
                    onClick={handleOpenMayhemInGame}
                  >
                    <strong>In-Game Mayhem Augments</strong>
                    <span>Zero-LLM live OP.GG augment tiers, random deal practice &amp; refresh odds</span>
                  </button>
                  <button
                    id="standby-open-setup-card"
                    type="button"
                    className="standby-quick-card"
                    onClick={() => setWizardOpen(true)}
                  >
                    <strong>Quick Setup &amp; AI Keys</strong>
                    <span>Configure Gemini Helium, Riot ID, and desktop turn notifications</span>
                  </button>
                </div>
              </div>
            </section>

            {riotPoolPanel}
          </div>

          <div className="rail-column">{sidebarPanels}</div>
        </main>
      ) : (
        /* Active Champion Select 3-Column Live Draft War Room */
        <main className="war-room">
          {/* Left Column: Allied Team */}
          <div className="rail-column">
            {draft && (
              <TeamRail
                side={draft.my_side}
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
                editable={isPracticeActive}
                teamKey="my"
                onEditSlot={handleEditSlot}
                onEditBan={handleEditBan}
              />
            )}
          </div>

          {/* Center Stage: Live Turn Banner + Recommendations / OP.GG Win-Rate Meta + Pool */}
          <div className="center-stage">
            {errorMsg && (
              <div
                className="failover-banner"
                role="alert"
                style={{ borderColor: "var(--red-border)", background: "var(--red-soft)", color: "#fecaca" }}
              >
                <div className="failover-banner-content">
                  <AlertTriangle size={16} style={{ flexShrink: 0, marginTop: 2 }} />
                  <div>
                    <strong>Connection Notice</strong>
                    <p style={{ color: "#fecaca" }}>{errorMsg}</p>
                  </div>
                </div>
                <button
                  type="button"
                  className="btn btn--ghost btn--icon"
                  style={{ color: "#fecaca" }}
                  onClick={() => setErrorMsg("")}
                  title="Dismiss notice"
                  aria-label="Dismiss notice"
                >
                  <X size={14} />
                </button>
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

            {/* Interactive Practice Sandbox Controls (Simulator mode only — never shown in live LCU games) */}
            {draft?.source === "simulator" && (() => {
              const curScenario = scenarios.find((s) => s.scenario_id === activeScenarioId);
              const totalSteps = curScenario?.step_count ?? 1;
              return (
                <section
                  id="practice-sandbox-bar"
                  className="panel practice-bar"
                  aria-label="Practice Sandbox Controls"
                >
                  <div className="practice-bar-left">
                    <span className="practice-bar-badge">
                      <Play size={11} /> PRACTICE SANDBOX
                    </span>
                    <select
                      id="practice-scenario-select"
                      className="practice-scenario-select"
                      aria-label="Practice scenario"
                      title={curScenario?.title || ""}
                      value={activeScenarioId}
                      disabled={switchingScenario}
                      onChange={(e) => {
                        const nextId = e.target.value;
                        const nextSc = scenarios.find((s) => s.scenario_id === nextId);
                        const defaultStep = nextId === "mid_ranked_draft" ? 2 : (nextSc?.step_count ?? 1) - 1;
                        void handleSelectScenario(nextId, Math.max(0, defaultStep));
                      }}
                    >
                      {scenarios.length > 0 ? (
                        scenarios.map((sc) => (
                          <option key={sc.scenario_id} value={sc.scenario_id}>
                            {sc.title}
                          </option>
                        ))
                      ) : (
                        <option value={activeScenarioId}>Loading scenarios...</option>
                      )}
                    </select>
                    {totalSteps > 1 && (
                      <span className="practice-step-pill">
                        Step {Math.min(scenarioStepIndex + 1, totalSteps)} / {totalSteps}
                      </span>
                    )}
                    {!isAramMode && (
                      <div className="filter-pills" role="group" aria-label="Practice turn type">
                        <button
                          id="practice-turn-pick-btn"
                          type="button"
                          className={`pill-btn ${draft.turn_action_type === "pick" ? "pill-btn--gold" : ""}`}
                          onClick={() => void handlePracticeTurnToggle("pick")}
                          disabled={switchingScenario || loadingRec}
                        >
                          Pick
                        </button>
                        <button
                          id="practice-turn-ban-btn"
                          type="button"
                          className={`pill-btn ${draft.turn_action_type === "ban" ? "pill-btn--gold" : ""}`}
                          onClick={() => void handlePracticeTurnToggle("ban")}
                          disabled={switchingScenario || loadingRec}
                        >
                          Ban
                        </button>
                      </div>
                    )}
                    <span className="field-hint" style={{ whiteSpace: "nowrap" }}>
                      Click any slot or ban to edit
                    </span>
                  </div>
                  <div className="practice-bar-actions">
                    {totalSteps > 1 && (
                      <>
                        <button
                          id="practice-prev-step-btn"
                          type="button"
                          className="btn btn--ghost"
                          style={{ padding: "4px 9px", fontSize: 12 }}
                          onClick={() => void handleStepScenario("prev")}
                          disabled={switchingScenario}
                          title="Previous turn in this scenario"
                        >
                          <ChevronLeft size={13} /> Prev Turn
                        </button>
                        <button
                          id="practice-next-step-btn"
                          type="button"
                          className="btn btn--ghost"
                          style={{ padding: "4px 9px", fontSize: 12 }}
                          onClick={() => void handleStepScenario("next")}
                          disabled={switchingScenario}
                          title="Next turn in this scenario"
                        >
                          Next Turn <ChevronRight size={13} />
                        </button>
                      </>
                    )}
                    <button
                      id="practice-exit-btn"
                      type="button"
                      className="btn btn--ghost"
                      style={{ padding: "4px 10px", fontSize: 12 }}
                      onClick={handleSyncLiveClient}
                      disabled={switchingScenario || loadingRec}
                      title="Exit Practice Sandbox and return to live League Client monitoring"
                    >
                      Exit Practice → Live Sync
                    </button>
                  </div>
                </section>
              );
            })()}

            {/* Live Turn Banner */}
            <section className={turnBannerClass} aria-live="polite">
              <div className="turn-banner-top">
                <div className="turn-headline-group">
                  <div className="turn-eyebrow">
                    {isAramMode ? (
                      <span className={`mode-badge ${isMayhemMode ? "mode-badge--mayhem" : "mode-badge--aram"}`}>
                        {isMayhemMode ? "ARAM: MAYHEM · AUGMENTS" : "ARAM · HOWLING ABYSS"}
                      </span>
                    ) : draft ? (
                      <select
                        className="inline-role-select"
                        aria-label="Active lane role"
                        value={(draft.local_role || "MIDDLE").toUpperCase()}
                        disabled={switchingRole}
                        onChange={(e) => void handleInlineRoleSwitch(e.target.value as RoleName)}
                        title="Switch analyzed lane role (persists across live polling)"
                      >
                        {META_ROLES.map((r) => (
                          <option key={r.id} value={r.id}>
                            {r.id === "MIDDLE"
                              ? "MID LANE"
                              : r.id === "UTILITY"
                              ? "SUP LANE"
                              : r.id === "BOTTOM"
                              ? "BOT LANE"
                              : `${r.id} LANE`}
                          </option>
                        ))}
                      </select>
                    ) : (
                      <span>MIDDLE LANE</span>
                    )}
                    <span>·</span>
                    <span>
                      {isAramMode
                        ? `${benchChampions.length} ON BENCH · AUTO-PUSH ARMED`
                        : draft?.is_my_turn
                        ? "AUTO-PUSH ARMED"
                        : draft?.phase === "PLANNING"
                        ? "DECLARE INTENT · STANDING BY"
                        : draft?.phase === "FINALIZATION"
                        ? "ALL PICKS LOCKED"
                        : "WAITING FOR TURN · PRE-WARMING OP.GG"}
                    </span>
                    <TurnCountdownPill
                      isMyTurn={Boolean(draft?.is_my_turn)}
                      timeLeftMs={draft?.time_left_ms ?? 0}
                      draftFingerprint={draft?.draft_fingerprint ?? ""}
                    />
                  </div>
                  <h2 className="turn-headline">
                    {isMayhemMode
                      ? "ARAM: Mayhem — Keep vs Bench Swap + Target Augments"
                      : isAramMode
                      ? "ARAM Champ Select — Best Keep vs Bench Swap for Your 5v5 Comp"
                      : draft?.is_my_turn
                      ? draft.turn_action_type === "ban"
                        ? "Your Turn to Ban — Highest-WR Threats & Pool Protectors"
                        : "Your Turn to Pick — Lane Counters, Duo Synergy & Top OP.GG WR"
                      : draft?.phase === "PLANNING"
                      ? "Declare Intent Phase — Standing By for Your Ban Turn"
                      : draft?.phase === "FINALIZATION"
                      ? "All Picks Locked — Finalize Runes & Summoner Spells"
                      : draft?.phase === "GAME_STARTING"
                      ? "Match Starting — Entering Loading Screen"
                      : "Waiting for Your Turn — Standing By"}
                  </h2>
                </div>

                <div className="turn-actions">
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
                  {draft?.is_my_turn && (
                    <button
                      id="refresh-advice-btn"
                      className="btn btn--primary"
                      onClick={() => handleRefreshAdvice()}
                      disabled={loadingRec}
                      title="Re-analyze your current Ban or Pick turn (Shortcut: R)"
                    >
                      <RefreshCw size={13} /> {loadingRec ? "Analyzing..." : "Re-Analyze"}
                    </button>
                  )}
                </div>
              </div>

              <TurnTimerProgressBar
                isMyTurn={Boolean(draft?.is_my_turn)}
                timeLeftMs={draft?.time_left_ms ?? 0}
                draftFingerprint={draft?.draft_fingerprint ?? ""}
                isAramMode={isAramMode}
                isBanTurn={draft?.turn_action_type === "ban"}
              />
            </section>

            {/* Shared Team Bench Strip (ARAM & ARAM: Mayhem — Read-Only Live Sync, Interactive in Practice) */}
            {isAramMode && (
              <section id="aram-bench-bar" className="panel bench-panel" aria-label="Shared Team Bench">
                <div className="bench-header">
                  <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                    <ArrowLeftRight size={14} color="var(--gold-bright)" />
                    <span className="panel-title">
                      Shared Team Bench ({benchChampions.length})
                    </span>
                    {isMayhemMode && (
                      <span className="meta-pill meta-pill--mayhem">Augments Active · Runes &amp; Exhaust Off</span>
                    )}
                    {isPracticeActive && (
                      <span className="field-hint">Click any bench champion to swap into your roll</span>
                    )}
                  </div>
                  {isPracticeActive && (
                    <button
                      id="bench-add-champ-btn"
                      type="button"
                      className="btn btn--ghost"
                      style={{ padding: "4px 9px", fontSize: 11.5 }}
                      onClick={() => setPickerTarget({ kind: "bench" })}
                      disabled={loadingRec}
                    >
                      <Plus size={12} /> Add Bench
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
                            isPracticeActive
                              ? void handleBenchSwap(bc.champion_name)
                              : copyChampionName(bc.champion_name)
                          }
                          title={
                            isPracticeActive
                              ? `Swap your roll to ${bc.champion_name}`
                              : `Click to copy ${bc.champion_name}`
                          }
                        >
                          <ChampionPortrait name={bc.champion_name} iconUrl={bc.icon_url} size="sm" />
                          <span>{bc.champion_name}</span>
                        </button>
                        {isPracticeActive && (
                          <button
                            type="button"
                            className="bench-chip-remove"
                            onClick={() => void handleBenchRemove(bc.champion_name)}
                            aria-label={`Remove ${bc.champion_name} from bench`}
                            title={`Remove ${bc.champion_name} from bench`}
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
                      : draft?.is_my_turn
                      ? (recommendation?.turn_type ?? draft.turn_action_type) === "ban"
                        ? "Recommended Bans"
                        : "Recommended Picks"
                      : "Turn Advice (Waiting)"}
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
                      <AiRefiningPill
                        active={refiningAi}
                        resetKey={String(recommendation?.generated_at ?? "")}
                      />
                    ) : (
                      <>
                        <span className="meta-pill meta-pill--emerald">
                          OP.GG: {recommendation.opgg_ranking_priority === "win_rate" ? "WR > Tier" : "Tier"}
                        </span>
                        <span
                          className="meta-pill meta-pill--gold"
                          title={
                            recommendation.failover_events && recommendation.failover_events.length > 0
                              ? recommendation.failover_events
                                  .map(
                                    (f) =>
                                      `${formatProviderLabel(f.from_provider)} → ${formatProviderLabel(f.to_provider)}: ${f.detail || f.reason}`
                                  )
                                  .join(" | ")
                              : undefined
                          }
                        >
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
                    error={opggMetaError}
                    unavailableNames={unavailableNames}
                    hidePersonalForm={!hasLinkedRiotProfile}
                    onRefresh={handleRefreshDraftMeta}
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

                        {recommendation.team_comp_gap && (() => {
                          const isCriticalCompGap = recommendation.team_comp_gap
                            .toUpperCase()
                            .includes("CRITICAL");
                          return (
                            <div
                              id="team-comp-gap-banner"
                              className={`comp-gap-banner ${isCriticalCompGap ? "comp-gap-banner--critical" : ""}`}
                              role="status"
                            >
                              {isCriticalCompGap ? (
                                <AlertTriangle size={13} style={{ flexShrink: 0, marginTop: 1 }} />
                              ) : (
                                <ShieldCheck size={13} style={{ flexShrink: 0, marginTop: 1 }} />
                              )}
                              <span>
                                <strong>Comp Read:</strong> {recommendation.team_comp_gap}
                              </span>
                            </div>
                          );
                        })()}

                        {/* Summoner's Rift Lane Matchup & Predicted Opponent Read */}
                        {!isAramMode &&
                          laneRead &&
                          (laneRead.enemy_lane_opponent ||
                            (laneRead.predicted_lane_opponents?.length ?? 0) > 0 ||
                            laneRead.ally_lane_partner ||
                            laneRead.enemy_lane_partner ||
                            laneRead.pick_position_mode ||
                            laneRead.self_intent_champion ||
                            laneRead.ally_comp_archetype ||
                            laneRead.enemy_comp_archetype) && (() => {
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
                                  {laneRead.pick_position_mode && (
                                    <span
                                      className={`lane-read-chip ${
                                        laneRead.pick_position_mode === "blind_pick"
                                          ? "lane-read-chip--blind"
                                          : "lane-read-chip--counter"
                                      }`}
                                      title="Pick-order context for Summoner's Rift Solo Queue"
                                    >
                                      {laneRead.pick_position_mode === "blind_pick"
                                        ? "Pick Order: Blind Pick"
                                        : laneRead.pick_position_mode === "last_pick"
                                        ? "Pick Order: Last Pick"
                                        : laneRead.pick_position_mode === "counter_pick"
                                        ? "Pick Order: Counter Pick"
                                        : `Pick Order: ${laneRead.pick_position_mode}`}
                                    </span>
                                  )}

                                  {laneRead.self_intent_champion && (
                                    <span
                                      className="lane-read-chip lane-read-chip--hover"
                                      title="Ban targets & checks actively protect your hovered champion"
                                    >
                                      Protecting Hover: <strong>{laneRead.self_intent_champion}</strong>
                                    </span>
                                  )}

                                  {(laneRead.ally_comp_archetype || laneRead.enemy_comp_archetype) && (
                                    <span
                                      className="lane-read-chip lane-read-chip--wincon"
                                      title="Detected 5v5 Win-Condition Archetype Matchup"
                                    >
                                      Win-Con:{" "}
                                      {laneRead.ally_comp_archetype && laneRead.enemy_comp_archetype ? (
                                        <>
                                          <strong>{laneRead.ally_comp_archetype}</strong> vs{" "}
                                          <strong>{laneRead.enemy_comp_archetype}</strong>
                                        </>
                                      ) : laneRead.ally_comp_archetype ? (
                                        <strong>{laneRead.ally_comp_archetype}</strong>
                                      ) : (
                                        <>
                                          vs <strong>{laneRead.enemy_comp_archetype}</strong>
                                        </>
                                      )}
                                    </span>
                                  )}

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
                                    <span
                                      className="lane-read-chip lane-read-chip--enemy"
                                      title={laneRead.enemy_lane_reason || "Inferred enemy lane opponent"}
                                    >
                                      {laneRead.enemy_lane_status === "revealed_inferred"
                                        ? `Inferred Enemy ${laneRead.my_role || recommendation.role}:`
                                        : `Enemy ${laneRead.my_role || recommendation.role}:`}{" "}
                                      <strong>{laneRead.enemy_lane_opponent}</strong>
                                    </span>
                                  ) : null}

                                  {laneRead.enemy_lane_ban_clue?.banned_champion && (
                                    <span
                                      className="lane-read-chip"
                                      title={
                                        laneRead.enemy_lane_ban_clue.reason ||
                                        `Enemy ${shortRole(laneRead.my_role)} banned ${laneRead.enemy_lane_ban_clue.banned_champion}`
                                      }
                                    >
                                      Enemy {shortRole(laneRead.my_role || recommendation.role)} Ban:{" "}
                                      <strong>{laneRead.enemy_lane_ban_clue.banned_champion}</strong>
                                    </span>
                                  )}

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
                        {(() => {
                          const isBanTurn = recommendation.turn_type === "ban";
                          return (
                            [
                              ["all", "All"],
                              ["winrate", "Sort: WR%"],
                              ["comfort", isBanTurn ? "Protect" : "Comfort"],
                              ["counter", isAramMode ? "Comp Fit" : isBanTurn ? "Threat Δ" : "Counters"],
                              ["synergy", isBanTurn ? "Combo/Comp" : "Synergy"],
                            ] as [RecFilter, string][]
                          ).map(([fid, label]) => (
                            <button
                              key={fid}
                              className={`pill-btn ${recFilter === fid ? "pill-btn--active" : ""}`}
                              onClick={() => setRecFilter(fid)}
                            >
                              {label}
                            </button>
                          ));
                        })()}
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
                      {filteredRecommendations.map((rec, idx) => {
                        const isBan = recommendation.turn_type === "ban";
                        const isCompFix = rec.tag.toLowerCase().includes("comp");
                        const isComfort =
                          rec.tag.toLowerCase().includes("comfort") ||
                          rec.tag.toLowerCase().includes("mastery");
                        const isTopWr = rec.tag.toLowerCase().includes("win");
                        const tagCls = isBan
                          ? "archetype-tag archetype-tag--ban"
                          : isCompFix
                          ? "archetype-tag archetype-tag--comp"
                          : isComfort
                          ? "archetype-tag archetype-tag--comfort"
                          : isTopWr
                          ? "archetype-tag archetype-tag--wr"
                          : "archetype-tag";

                        const cardKey = rec.champion_name;
                        const isExpanded = expandedCards[cardKey] ?? rec.rank <= 2;
                        const wrBarPct = Math.max(8, Math.min(100, ((rec.meta_win_rate - 46) / 9) * 100));
                        const poolStatus = rec.pool_status || "";
                        const augments = rec.recommended_augments ?? [];
                        const dmgUpper = (rec.damage_type || "").toUpperCase();
                        const signalBadges = rec.signal_badges ?? [];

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
                                    {dmgUpper && (
                                      <span
                                        className={`dmg-pill dmg-pill--${dmgUpper.toLowerCase()}`}
                                        title={`Primary damage profile: ${dmgUpper}`}
                                      >
                                        {dmgUpper}
                                      </span>
                                    )}
                                    {poolStatus === "current" && (
                                      <span className="pool-badge pool-badge--current">KEEP CURRENT</span>
                                    )}
                                    {poolStatus === "bench" && (
                                      <span className="pool-badge pool-badge--bench">SWAP FROM BENCH</span>
                                    )}
                                    {poolStatus === "trade_target" && (
                                      <span className="pool-badge pool-badge--trade">TRADE TARGET</span>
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
                                    ) : rec.mastery_points > 0 ? (
                                      <span style={{ color: "var(--gold-bright)" }}>Your Mastery Pool</span>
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
                                  title={
                                    idx < 4
                                      ? `Copy "${rec.champion_name}" to paste in League Client (Shortcut: ${idx + 1})`
                                      : `Copy "${rec.champion_name}" to paste in League Client`
                                  }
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

                            {signalBadges.length > 0 && (
                              <div className="signal-badge-row" aria-label="Draft intelligence signals">
                                {signalBadges.map((badge) => {
                                  const isWarn = badge.startsWith("⚠");
                                  const isMuted = !isWarn && /^rusty$/i.test(badge);
                                  const isMastery =
                                    !isWarn &&
                                    !isMuted &&
                                    /mastery|hot streak|proven main/i.test(badge);
                                  const isDuo =
                                    !isWarn &&
                                    !isMuted &&
                                    !isMastery &&
                                    /duo|2v2|wombo|gank synergy|win-con/i.test(badge);
                                  const isCounter =
                                    !isWarn &&
                                    !isMuted &&
                                    !isMastery &&
                                    !isDuo &&
                                    /counter|anti-|hard cc|shield|deny|threat|channel stop|projectile deny|b1 power ban|flex threat/i.test(
                                      badge
                                    );
                                  const badgeCls = isWarn
                                    ? "signal-badge signal-badge--warn"
                                    : isMuted
                                    ? "signal-badge signal-badge--muted"
                                    : isMastery
                                    ? "signal-badge signal-badge--mastery"
                                    : isDuo
                                    ? "signal-badge signal-badge--duo"
                                    : isCounter
                                    ? "signal-badge signal-badge--counter"
                                    : "signal-badge signal-badge--good";
                                  return (
                                    <span key={badge} className={badgeCls}>
                                      {badge}
                                    </span>
                                  );
                                })}
                              </div>
                            )}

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
                                  const rarityNorm = (aug.rarity || "").trim().toLowerCase();
                                  const hasKnownRarity =
                                    rarityNorm === "prismatic" ||
                                    rarityNorm === "gold" ||
                                    rarityNorm === "silver";
                                  const rarityLabel = hasKnownRarity
                                    ? `${rarityNorm[0].toUpperCase()}${rarityNorm.slice(1)}`
                                    : "";
                                  return (
                                    <span
                                      key={`${rec.champion_name}-${aug.name}`}
                                      className={`augment-chip ${
                                        hasKnownRarity ? `augment-chip--${rarityNorm}` : ""
                                      }`}
                                      title={
                                        aug.description
                                          ? `${aug.name}${rarityLabel ? ` [${rarityLabel}]` : ""} — ${aug.description}`
                                          : `${aug.name} (${aug.grade}${rarityLabel ? ` · ${rarityLabel}` : ""} Mayhem augment)`
                                      }
                                    >
                                      <span className={`augment-grade ${gradeCls}`}>{aug.grade}</span>
                                      {hasKnownRarity && (
                                        <span
                                          className={`augment-rarity-dot augment-rarity-dot--${rarityNorm}`}
                                          aria-hidden="true"
                                        />
                                      )}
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
                    <div className="empty-state" style={{ display: "grid", gap: 10, justifyItems: "center" }}>
                      <p style={{ margin: 0, maxWidth: 520 }}>
                        {draft?.phase === "PLANNING"
                          ? "Declare Intent phase — DraftSage only pushes recommendations when it's your active turn to Ban or Pick."
                          : draft?.phase === "FINALIZATION" || draft?.phase === "GAME_STARTING"
                          ? "Draft complete — all champions are locked in. Finalize your runes and summoner spells!"
                          : "Not your turn yet — DraftSage only pushes recommendations when it's your active turn to Ban or Pick. Pre-warming OP.GG matchups in the background so your advice arrives instantly."}
                      </p>
                      <button
                        type="button"
                        className="btn btn--ghost"
                        style={{ padding: "5px 11px", fontSize: 12 }}
                        onClick={() => setCenterTab("opgg_meta")}
                      >
                        <TrendingUp size={13} /> Browse OP.GG Win-Rate Meta While Waiting
                      </button>
                    </div>
                  )}

                  {/* Subtle Keyboard Shortcut Bar */}
                  <div className="shortcut-bar">
                    <Keyboard size={12} />
                    <span>
                      <kbd>1</kbd>–<kbd>4</kbd> Copy champion
                    </span>
                    {draft?.is_my_turn && (
                      <span>
                        <kbd>R</kbd> Re-Analyze
                      </span>
                    )}
                    <span>
                      <kbd>,</kbd> Settings
                    </span>
                  </div>
                </>
              )}
            </section>

            {riotPoolPanel}
          </div>

          {/* Right Column: Enemy Team + Live LLM Failover Chain + Provenance */}
          <div className="rail-column">
            {draft && (
              <TeamRail
                side={draft.my_side === "blue" ? "red" : "blue"}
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
                slotInferences={laneRead?.enemy_slot_inferences}
                editable={isPracticeActive && !isAramMode}
                teamKey="their"
                onEditSlot={handleEditSlot}
                onEditBan={handleEditBan}
              />
            )}

            {sidebarPanels}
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
        {/* Interactive Practice Sandbox Champion Picker */}
        {pickerTarget && (
          <ChampionPickerModal
            title={
              pickerTarget.kind === "slot"
                ? `Edit ${pickerTarget.label}`
                : pickerTarget.kind === "ban"
                ? pickerTarget.existingName
                  ? `Edit Ban (${pickerTarget.existingName})`
                  : `Add ${pickerTarget.team === "my" ? "Allied" : "Enemy"} Ban`
                : "Add Champion to ARAM Bench"
            }
            subtitle={
              pickerTarget.kind === "slot"
                ? "Pick any champion to recalculate counters, synergy & team comp immediately."
                : pickerTarget.kind === "ban"
                ? "Add or swap a ban to see how DraftSage adapts your recommendations."
                : "Adds a champion to the shared team bench for Keep vs Swap testing."
            }
            champions={championCatalog}
            unavailableNames={unavailableNames}
            currentChampionName={
              pickerTarget.kind === "slot"
                ? pickerTarget.currentName
                : pickerTarget.kind === "ban"
                ? pickerTarget.existingName
                : ""
            }
            clearLabel={
              pickerTarget.kind === "slot" && pickerTarget.currentName
                ? "Clear Slot"
                : pickerTarget.kind === "ban" && pickerTarget.existingName
                ? "Remove Ban"
                : undefined
            }
            onSelect={(name) => void handlePickerSelect(name)}
            onClear={
              (pickerTarget.kind === "slot" && pickerTarget.currentName) ||
              (pickerTarget.kind === "ban" && pickerTarget.existingName)
                ? () => void handlePickerClear()
                : undefined
            }
            onClose={() => setPickerTarget(null)}
          />
        )}

        {/* Settings Slide-Over Drawer */}
        {settingsOpen && config && (
          <SettingsDrawer
            config={config}
            secretsStatus={secretsStatus}
            providers={providers}
            updateStatus={updateStatus}
            onClose={() => setSettingsOpen(false)}
            onSaveConfig={handleSaveConfig}
            onSyncRiot={handleSyncRiot}
            onResetProviders={handleResetProviders}
            onCheckUpdates={handleCheckUpdates}
            onInstallUpdate={handleInstallUpdate}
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

      {/* Lightweight Keyboard Shortcuts Guide Modal */}
      {shortcutsOpen && (
        <div
          id="shortcuts-modal"
          className="backdrop backdrop--center"
          onClick={() => setShortcutsOpen(false)}
          role="dialog"
          aria-modal="true"
          aria-label="Keyboard Shortcuts"
        >
          <div className="modal shortcuts-modal" onClick={(e) => e.stopPropagation()}>
            <div className="modal-header">
              <h2 style={{ margin: 0, display: "inline-flex", alignItems: "center", gap: 8 }}>
                <Keyboard size={17} style={{ color: "var(--gold-bright)" }} /> Keyboard Shortcuts
              </h2>
              <button
                id="shortcuts-close-btn"
                type="button"
                className="btn btn--ghost btn--icon"
                onClick={() => setShortcutsOpen(false)}
                aria-label="Close shortcuts guide"
              >
                <X size={16} />
              </button>
            </div>
            <div className="shortcuts-grid">
              <div className="shortcuts-group">
                <h3>Global</h3>
                <div className="shortcut-row"><kbd>?</kbd><span>Toggle this shortcuts guide</span></div>
                <div className="shortcut-row"><kbd>,</kbd><span>Open Settings drawer</span></div>
                <div className="shortcut-row"><kbd>Esc</kbd><span>Close any modal, drawer, or popover</span></div>
              </div>
              <div className="shortcuts-group">
                <h3>Live Draft &amp; Practice</h3>
                <div className="shortcut-row"><kbd>1</kbd>–<kbd>4</kbd><span>Copy recommended champion to clipboard</span></div>
                <div className="shortcut-row"><kbd>R</kbd><span>Re-analyze your active Ban or Pick turn</span></div>
              </div>
              <div className="shortcuts-group">
                <h3>In-Game Mayhem Augments</h3>
                <div className="shortcut-row"><kbd>1</kbd>–<kbd>3</kbd><span>Focus augment offer slot 1, 2, or 3</span></div>
                <div className="shortcut-row"><kbd>Tab</kbd> / <kbd>Enter</kbd><span>Accept highlighted autocomplete augment</span></div>
                <div className="shortcut-row"><kbd>C</kbd><span>Clear all 3 augment offer slots</span></div>
              </div>
              <div className="shortcuts-group">
                <h3>Embedded Overlay HUD</h3>
                <div className="shortcut-row"><kbd>1</kbd>–<kbd>3</kbd><span>Mark offered card picked</span></div>
                <div className="shortcut-row"><kbd>R</kbd><span>Trigger screen OCR scan</span></div>
                <div className="shortcut-row"><kbd>Esc</kbd><span>Hide floating overlay HUD</span></div>
              </div>
            </div>
            <div className="modal-footer">
              <button type="button" className="btn btn--primary" onClick={() => setShortcutsOpen(false)}>
                Got It
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
