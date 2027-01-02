import {
  Activity,
  AlertTriangle,
  Check,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  ChevronUp,
  Copy,
  Cpu,
  Download,
  ExternalLink,
  Layers,
  Play,
  Plus,
  RefreshCw,
  Settings,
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
import { CompScoreCard } from "./components/CompScoreCard";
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

import {
  api,
  buildWsUrl,
  formatProviderLabel,
  playAiReadyChime,
  playTurnChime,
} from "./lib/api";
import type {
  AppConfig,
  BanEntry,
  BootstrapPayload,
  ChampionCatalogItem,
  ComplianceAuditReport,
  ConfigUpdate,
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

const EMPTY_NAMES = new Set<string>();

const META_ROLES: { id: RoleName; short: string }[] = [
  { id: "TOP", short: "TOP" },
  { id: "JUNGLE", short: "JGL" },
  { id: "MIDDLE", short: "MID" },
  { id: "BOTTOM", short: "BOT" },
  { id: "UTILITY", short: "SUP" },
];

type AppView = "draft" | "live_stats" | "opgg_meta" | "mayhem_ingame";
type MetaMode = "draft" | "aram" | "aram_mayhem";

interface ToastItem {
  id: number;
  message: string;
  tone: "info" | "success" | "warn";
}

function normalizeDelta(value: number): number {
  return Math.abs(value) < 0.05 ? 0 : value;
}

function augmentGradeClass(grade: string): string {
  switch ((grade || "").trim().toUpperCase()) {
    case "S+":
      return "aug-grade aug-grade--splus";
    case "S":
      return "aug-grade aug-grade--s";
    case "A":
      return "aug-grade aug-grade--a";
    case "B":
      return "aug-grade aug-grade--b";
    case "C":
      return "aug-grade aug-grade--c";
    default:
      return "aug-grade aug-grade--d";
  }
}

function getSignalBadgeClass(badge: string): string {
  if (/^rusty$/i.test(badge)) return "signal-badge signal-badge--muted";
  if (/^style fit$/i.test(badge)) return "signal-badge signal-badge--style-fit";
  if (/^style shield$/i.test(badge)) return "signal-badge signal-badge--style-shield";
  if (/mastery|hot streak|proven main/i.test(badge)) return "signal-badge signal-badge--mastery";
  if (/duo|2v2|wombo|gank synergy|win-con/i.test(badge)) return "signal-badge signal-badge--duo";
  if (/counter|anti-|hard cc|shield|deny|threat|channel stop|projectile deny|b1 power ban|flex threat/i.test(badge)) {
    return "signal-badge signal-badge--counter";
  }
  return "signal-badge signal-badge--good";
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

function shortProviderName(name?: string): string {
  const base = (name || "").split(" (")[0].trim();
  if (!base) return "Instant";
  const lower = base.toLowerCase();
  if (
    lower.includes("statistical") ||
    lower.includes("instant engine") ||
    lower === "instant"
  ) {
    return "Instant";
  }
  if (lower.includes("antigravity cli")) return "Antigravity";
  if (lower.includes("antigravity sdk")) return "AGY SDK";
  if (lower.includes("gemini api") || lower === "gemini") return "Gemini";
  if (lower.includes("openai")) return "OpenAI";
  return base.split(/\s+/)[0] || base;
}

function formatGameflowStatus(phase: string | undefined, lcuConnected: boolean): {
  short: string;
  headline: string;
  detail: string;
} {
  if (!lcuConnected) {
    return {
      short: "Offline",
      headline: "Waiting for League Client",
      detail: "Auto-attaches when League opens and Champion Select begins.",
    };
  }
  switch (phase) {
    case "ChampSelect":
      return {
        short: "Champ Select",
        headline: "Champion Select Active",
        detail: "Tracking picks, hovers, and bans live.",
      };
    case "Lobby":
      return {
        short: "In Lobby",
        headline: "Connected — In Lobby",
        detail: "Standing by for Champion Select.",
      };
    case "Matchmaking":
      return {
        short: "In Queue",
        headline: "Connected — In Queue",
        detail: "Attaches automatically when queue pops.",
      };
    case "ReadyCheck":
      return {
        short: "Match Found",
        headline: "Ready Check",
        detail: "Waiting for Champion Select to open.",
      };
    case "InProgress":
    case "Reconnect":
      return {
        short: "In Game",
        headline: "Match In Progress",
        detail: "Re-arms automatically after the game.",
      };
    case "WaitingForStats":
    case "PreEndOfGame":
    case "EndOfGame":
      return {
        short: "Post-Game",
        headline: "Post-Game",
        detail: "Standing by for the next queue.",
      };
    default:
      return {
        short: "Client Home",
        headline: "Connected to League Client",
        detail: "Join a lobby or queue to begin draft tracking.",
      };
  }
}

function sameDraftSnapshot(prev: DraftState | null, next: DraftState): boolean {
  if (!prev) return false;
  const pScore = prev.comp_scorecard;
  const nScore = next.comp_scorecard;
  const sameScore =
    (!pScore && !nScore) ||
    (Boolean(pScore && nScore) &&
      pScore?.my_team.score === nScore?.my_team.score &&
      pScore?.enemy_team.score === nScore?.enemy_team.score &&
      pScore?.personal_delta === nScore?.personal_delta);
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
    prev.game_mode === next.game_mode &&
    sameScore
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

function sameOverlayEvaluation(
  prev: MayhemOverlayState["evaluation"],
  next: MayhemOverlayState["evaluation"]
): boolean {
  if (prev === next) return true;
  if (!prev || !next) return false;
  if (
    prev.headline !== next.headline ||
    prev.verdict !== next.verdict ||
    prev.recommended_pick !== next.recommended_pick ||
    prev.upgrade_probability_pct !== next.upgrade_probability_pct ||
    prev.slots_to_refresh.join(",") !== next.slots_to_refresh.join(",") ||
    prev.ranked_options.length !== next.ranked_options.length
  ) {
    return false;
  }
  for (let i = 0; i < prev.ranked_options.length; i++) {
    const a = prev.ranked_options[i];
    const b = next.ranked_options[i];
    if (
      a.slot_index !== b.slot_index ||
      a.name !== b.name ||
      a.matched !== b.matched ||
      a.slot_action !== b.slot_action ||
      (a.effective_grade ?? a.grade) !== (b.effective_grade ?? b.grade) ||
      (a.effective_strength_score ?? a.strength_score) !==
        (b.effective_strength_score ?? b.strength_score) ||
      (a.context_delta ?? 0) !== (b.context_delta ?? 0)
    ) {
      return false;
    }
  }
  return true;
}

function sameOverlaySnapshot(prev: MayhemOverlayState | null, next: MayhemOverlayState): boolean {
  if (!prev) return false;
  return (
    prev.visible === next.visible &&
    prev.ocr_backend === next.ocr_backend &&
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
    sameOverlayEvaluation(prev.evaluation, next.evaluation)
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
  const [inspectedMayhem, setInspectedMayhem] = useState<{ name: string; seq: number } | null>(null);
  const [centerTab, setCenterTab] = useState<"advice" | "opgg_meta">("advice");
  const [metaMode, setMetaMode] = useState<MetaMode>("draft");
  const [metaRole, setMetaRole] = useState<RoleName>("MIDDLE");
  const [expandedCards, setExpandedCards] = useState<Record<string, boolean>>({});
  const [copiedChamp, setCopiedChamp] = useState<string>("");
  const [toasts, setToasts] = useState<ToastItem[]>([]);

  // OP.GG Win-Rate Meta Leaderboard & Champion Catalog (for Mayhem Champion Selector)
  const [opggMeta, setOpggMeta] = useState<OpggMetaResponse | null>(null);
  const [loadingOpggMeta, setLoadingOpggMeta] = useState(false);
  const [opggMetaError, setOpggMetaError] = useState<string>("");
  const [championCatalog, setChampionCatalog] = useState<ChampionCatalogItem[]>([]);
  const [catalogError, setCatalogError] = useState<string>("");

  const [wsConnected, setWsConnected] = useState(false);
  const [loadingRec, setLoadingRec] = useState(false);
  const [refiningAi, setRefiningAi] = useState(false);
  const [aiFlashActive, setAiFlashActive] = useState(false);
  const [failoverAlert, setFailoverAlert] = useState<FailoverEvent | null>(null);
  const [soundEnabled, setSoundEnabled] = useState(true);
  const [errorMsg, setErrorMsg] = useState<string>("");

  const [settingsOpen, setSettingsOpen] = useState(false);
  const [complianceOpen, setComplianceOpen] = useState(false);
  const [complianceReport, setComplianceReport] = useState<ComplianceAuditReport | null>(null);
  const [complianceError, setComplianceError] = useState<string>("");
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
  const latestRecRef = useRef<DraftRecommendationResponse | null>(null);
  const lastChimeKeyRef = useRef<string>("");
  const lastTurnIdRef = useRef<string>("");
  const lastAiNotifiedAtRef = useRef<number>(0);
  const lastAutoOpenedMatchRef = useRef<string>("");
  const lastUnlockedSlotsRef = useRef<number>(0);
  const lastSeenUpdateVersionRef = useRef<string>("");
  const aiFlashTimerRef = useRef<number | null>(null);
  const copyTimerRef = useRef<number | null>(null);
  const navReqIdRef = useRef<number>(0);
  const roleReqIdRef = useRef<number>(0);
  const scenarioReqIdRef = useRef<number>(0);
  const liveGameReqRef = useRef<number>(0);
  const opggMetaReqRef = useRef<number>(0);
  const prevChampSelectRef = useRef<boolean>(false);
  const prevMyTurnRef = useRef<boolean>(false);
  const bootstrappedRef = useRef<boolean>(false);
  const bootstrapInFlightRef = useRef<boolean>(false);
  const wsFreshRef = useRef<{
    draft: boolean;
    liveGame: boolean;
    overlay: boolean;
    providers: boolean;
    profile: boolean;
    update: boolean;
  }>({
    draft: false,
    liveGame: false,
    overlay: false,
    providers: false,
    profile: false,
    update: false,
  });

  const commitRecommendation = useCallback((next: DraftRecommendationResponse | null) => {
    latestRecRef.current = next;
    setRecommendation(next);
  }, []);

  useEffect(() => {
    soundRef.current = soundEnabled;
  }, [soundEnabled]);

  useEffect(() => {
    return () => {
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

  const triggerAgenticAiNotice = useCallback(() => {
    setAiFlashActive(true);
    if (aiFlashTimerRef.current) window.clearTimeout(aiFlashTimerRef.current);
    aiFlashTimerRef.current = window.setTimeout(() => {
      setAiFlashActive(false);
      aiFlashTimerRef.current = null;
    }, 1400);
    if (soundRef.current) playAiReadyChime();
  }, []);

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
        pushToast(`Copied "${name}"`, "success");
        if (copyTimerRef.current) window.clearTimeout(copyTimerRef.current);
        copyTimerRef.current = window.setTimeout(() => {
          setCopiedChamp((prev) => (prev === name ? "" : prev));
          copyTimerRef.current = null;
        }, 1500);
      } else {
        pushToast(`Could not copy "${name}"`, "warn");
      }
      return copiedOk;
    },
    [pushToast]
  );

  const opggMetaCacheRef = useRef<Map<string, { expiresAt: number; data: OpggMetaResponse }>>(
    new Map()
  );
  const champCatalogFetchedRef = useRef<boolean>(false);
  const mountedRef = useRef<boolean>(true);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  const runBootstrap = useCallback(async () => {
    if (bootstrappedRef.current || bootstrapInFlightRef.current) return;
    bootstrapInFlightRef.current = true;
    try {
      const data = await api.bootstrap();
      if (!mountedRef.current) return;
      bootstrappedRef.current = true;
      setConfig(data.config);
      setSecretsStatus(data.secrets_status);
      if (!wsFreshRef.current.providers) setProviders(data.providers);
      if (!wsFreshRef.current.profile) setProfile(data.player_profile);
      if (!wsFreshRef.current.draft) {
        setDraft(data.draft_state);
        const initLiveCS =
          data.draft_state.source === "lcu" && data.draft_state.gameflow_phase === "ChampSelect";
        prevChampSelectRef.current = initLiveCS;
        prevMyTurnRef.current = initLiveCS && Boolean(data.draft_state.is_my_turn);
      }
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
            if (!mountedRef.current) return;
            if (meta.scenarios.length > 0) setScenarios(meta.scenarios);
            if (meta.active_scenario_id) setActiveScenarioId(meta.active_scenario_id);
            setScenarioStepIndex(meta.step_index ?? 0);
          })
          .catch(() => {
            // Scenarios were already populated from bootstrap payload
          });
      }
      setMetaRole(data.config.riot.preferred_role || "MIDDLE");
      if (data.live_game && !wsFreshRef.current.liveGame) {
        setLiveGame(data.live_game);
        if (data.live_game.in_game && data.live_game.is_mayhem) {
          setAppView("mayhem_ingame");
        }
      }
      if (data.overlay_state && !wsFreshRef.current.overlay) {
        setOverlayState(data.overlay_state);
      }
      if (data.suggested_mayhem_champion && !wsFreshRef.current.liveGame) {
        setSuggestedMayhemChamp(data.suggested_mayhem_champion);
      }
      if (data.update_status && !wsFreshRef.current.update) {
        lastSeenUpdateVersionRef.current = data.update_status.latest_version || "";
        setUpdateStatus(data.update_status);
      }
      setSoundEnabled(data.config.notifications.sound_alerts);
      if (data.legal_disclaimer) setLegalDisclaimer(data.legal_disclaimer);

      const initLiveCS =
        data.draft_state.source === "lcu" && data.draft_state.gameflow_phase === "ChampSelect";
      if (
        !latestRecRef.current &&
        data.latest_recommendation &&
        (!initLiveCS || data.draft_state.is_my_turn)
      ) {
        if (isAgenticRecommendation(data.latest_recommendation)) {
          lastAiNotifiedAtRef.current = data.latest_recommendation.generated_at;
        }
        commitRecommendation(data.latest_recommendation);
        setRefiningAi(Boolean(data.latest_recommendation.is_preliminary));
      } else if (
        !latestRecRef.current &&
        !wsFreshRef.current.draft &&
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
          if (mountedRef.current) {
            const readLatestRec = (): DraftRecommendationResponse | null => latestRecRef.current;
            const prev = readLatestRec();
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
          if (mountedRef.current) setLoadingRec(false);
        }
      }
      setErrorMsg("");
    } catch (err) {
      if (mountedRef.current) {
        setErrorMsg(err instanceof Error ? err.message : "Unable to connect to DraftSage backend.");
      }
    } finally {
      bootstrapInFlightRef.current = false;
    }
  }, [commitRecommendation]);

  // Bootstrap initial state & first recommendation
  useEffect(() => {
    const id = window.setTimeout(() => {
      void runBootstrap();
    }, 0);
    return () => window.clearTimeout(id);
  }, [runBootstrap]);

  const loadChampionCatalog = useCallback(async () => {
    champCatalogFetchedRef.current = true;
    setCatalogError("");
    try {
      const res = await api.getChampions();
      if (!mountedRef.current) return;
      setChampionCatalog(res.champions);
    } catch (err) {
      champCatalogFetchedRef.current = false;
      if (!mountedRef.current) return;
      setCatalogError(err instanceof Error ? err.message : "Could not load champion catalog.");
    }
  }, []);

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
    const timer = window.setTimeout(() => {
      void loadChampionCatalog();
    }, 0);
    return () => window.clearTimeout(timer);
  }, [appView, isPracticeActive, championCatalog.length, loadChampionCatalog]);

  const inActiveDraft = Boolean(
    draft && (draft.gameflow_phase === "ChampSelect" || draft.source === "simulator")
  );
  const isLiveLcuDraft = Boolean(draft?.source === "lcu" && draft?.gameflow_phase === "ChampSelect");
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
            err instanceof Error ? err.message : "Could not load OP.GG leaderboard."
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

  // Live WebSocket subscription with online/visibility immediate reconnect & bootstrap recovery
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

    const connectNow = () => {
      if (disposed) return;
      if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) {
        return;
      }
      if (reconnectTimer) {
        window.clearTimeout(reconnectTimer);
        reconnectTimer = null;
      }
      reconnectDelayMs = 1500;
      connect();
    };

    const onVisibility = () => {
      if (!document.hidden) {
        if (ws && ws.readyState === WebSocket.OPEN) sendPing();
        else connectNow();
      }
    };
    const onOnline = () => {
      connectNow();
    };
    document.addEventListener("visibilitychange", onVisibility);
    window.addEventListener("online", onOnline);

    const connect = () => {
      if (disposed) return;
      ws = new WebSocket(buildWsUrl());
      ws.onopen = () => {
        setWsConnected(true);
        setErrorMsg("");
        reconnectDelayMs = 1500;
        if (!bootstrappedRef.current) {
          void runBootstrap();
        }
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
              wsFreshRef.current.draft = true;
              const nextDraft = msg.payload as DraftState;
              setDraft((prev) => (sameDraftSnapshot(prev, nextDraft) ? prev : nextDraft));
              const selfChamp = nextDraft.my_team.find((s) => s.is_self && s.champion_name)?.champion_name;
              if (selfChamp) setSuggestedMayhemChamp(selfChamp);
              const isLiveChampSelect =
                nextDraft.source === "lcu" && nextDraft.gameflow_phase === "ChampSelect";
              const isMyTurnNow = isLiveChampSelect && Boolean(nextDraft.is_my_turn);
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
              wsFreshRef.current.liveGame = true;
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
                    pushToast(`Live Mayhem detected (${nextLive.champion_name})`, "success");
                  } else if (
                    nextLive.unlocked_augment_slots > lastUnlockedSlotsRef.current &&
                    nextLive.current_augment_milestone > 0
                  ) {
                    lastUnlockedSlotsRef.current = nextLive.unlocked_augment_slots;
                    pushToast(
                      `Level ${nextLive.current_augment_milestone} augment unlocked (${nextLive.champion_name})`,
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
              wsFreshRef.current.overlay = true;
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
                pushToast(`AI skipped: ${stopReason.slice(0, 120)}`, "warn");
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
              }
              if (isAgenticAi) {
                if (rec.generated_at !== lastAiNotifiedAtRef.current) {
                  lastAiNotifiedAtRef.current = rec.generated_at;
                  triggerAgenticAiNotice();
                }
              } else if (rec.auto_pushed) {
                const chimeKey = `${rec.turn_type}:${rec.role}:${rec.board_picks_considered?.enemies_revealed?.join(",") || ""}:${rec.board_picks_considered?.bans?.join(",") || ""}`;
                if (lastChimeKeyRef.current !== chimeKey) {
                  lastChimeKeyRef.current = chimeKey;
                  if (soundRef.current) playTurnChime(rec.turn_type);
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
                pushToast(`Failover: ${evt.from_provider} → ${evt.to_provider}`, "warn");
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
              wsFreshRef.current.providers = true;
              setProviders(msg.payload as ProviderHealth[]);
              break;
            case "player_profile":
              wsFreshRef.current.profile = true;
              setProfile(msg.payload as PlayerProfile);
              break;
            case "update_status": {
              wsFreshRef.current.update = true;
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
      window.removeEventListener("online", onOnline);
      if (reconnectTimer) window.clearTimeout(reconnectTimer);
      if (pingTimer) window.clearInterval(pingTimer);
      ws?.close();
    };
  }, [commitRecommendation, pushToast, runBootstrap, triggerAgenticAiNotice]);

  const applyRestRecommendation = useCallback(
    (rec: DraftRecommendationResponse | null) => {
      if (!rec) {
        lastTurnIdRef.current = "";
        commitRecommendation(null);
        setRefiningAi(false);
        setExpandedCards({});
        return;
      }
      const prev = latestRecRef.current;
      if (prev && prev.generated_at > rec.generated_at) {
        return;
      }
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
      }
      if (!rec.is_preliminary && isAgenticRecommendation(rec) && rec.generated_at !== lastAiNotifiedAtRef.current) {
        lastAiNotifiedAtRef.current = rec.generated_at;
        triggerAgenticAiNotice();
      }
      commitRecommendation(rec);
      setRefiningAi(Boolean(rec.is_preliminary));
    },
    [commitRecommendation, triggerAgenticAiNotice]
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
      const reqId = ++roleReqIdRef.current;
      setSwitchingRole(true);
      try {
        const autoRec = Boolean(draft?.is_my_turn);
        const res = await api.switchRole(nextRole, autoRec);
        if (reqId !== roleReqIdRef.current) return;
        setDraft(res.draft_state);
        applyRestRecommendation(res.latest_recommendation);
        pushToast(`Switched lane to ${nextRole}`, "info");
      } catch (err) {
        if (reqId !== roleReqIdRef.current) return;
        const msg = err instanceof Error ? err.message : "Failed to switch lane role.";
        pushToast(msg, "warn");
      } finally {
        if (reqId === roleReqIdRef.current) setSwitchingRole(false);
      }
    },
    [draft, applyRestRecommendation, pushToast]
  );

  const handleSyncLiveClient = useCallback(async () => {
    const reqId = ++navReqIdRef.current;
    setAppView("draft");
    setLoadingRec(true);
    setErrorMsg("");
    try {
      const res = await api.returnToLive();
      if (reqId !== navReqIdRef.current) return;
      setDraft(res.draft_state);
      applyRestRecommendation(res.latest_recommendation);
      pushToast(
        res.draft_state.lcu_connected
          ? `Synced (${res.draft_state.gameflow_phase})`
          : "Waiting for League Client",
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
          err instanceof Error ? err.message : "Could not refresh live stats.",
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

  // Initial refresh when opening Stats tab + lightweight 5s polling while in game
  const inLiveMatch = Boolean(liveGame?.in_game);
  useEffect(() => {
    if (appView !== "live_stats") return;
    let cancelled = false;
    const poll = () => {
      if (cancelled || document.hidden) return;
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
    };
    poll();
    if (!inLiveMatch) {
      return () => {
        cancelled = true;
      };
    }
    const interval = window.setInterval(poll, 5_000);
    return () => {
      cancelled = true;
      window.clearInterval(interval);
    };
  }, [appView, inLiveMatch]);

  const handleOpenMayhemInGame = useCallback(() => {
    const selfChamp = draft?.my_team.find((s) => s.is_self && s.champion_name)?.champion_name;
    if (selfChamp) setSuggestedMayhemChamp(selfChamp);
    setAppView("mayhem_ingame");
  }, [draft]);

  const handleInspectMayhemAugments = useCallback((championName: string) => {
    setSuggestedMayhemChamp(championName);
    setInspectedMayhem((prev) => ({ name: championName, seq: (prev?.seq ?? 0) + 1 }));
    setAppView("mayhem_ingame");
  }, []);

  const handleSelectScenario = useCallback(
    async (scenarioId: string, stepIndex = 0): Promise<boolean> => {
      const reqId = ++scenarioReqIdRef.current;
      setSwitchingScenario(true);
      setLoadingRec(true);
      setErrorMsg("");
      try {
        const res = await api.selectSimulatorScenario(scenarioId, stepIndex, true);
        if (reqId !== scenarioReqIdRef.current) return false;
        setActiveScenarioId(scenarioId);
        setScenarioStepIndex(typeof res.step_index === "number" ? res.step_index : stepIndex);
        setDraft(res.draft_state);
        applyRestRecommendation(res.latest_recommendation);
        setAppView("draft");
        setCenterTab("advice");
        return true;
      } catch (err) {
        if (reqId !== scenarioReqIdRef.current) return false;
        const msg = err instanceof Error ? err.message : "Could not load practice scenario.";
        setErrorMsg(msg);
        pushToast(msg, "warn");
        return false;
      } finally {
        if (reqId === scenarioReqIdRef.current) {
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
    const loaded = await handleSelectScenario("mid_ranked_draft", 2);
    if (loaded) {
      pushToast("Practice Sandbox loaded", "info");
    }
  }, [scenarios.length, handleSelectScenario, pushToast]);

  const handleStepScenario = useCallback(
    async (direction: "prev" | "next") => {
      const reqId = ++scenarioReqIdRef.current;
      setSwitchingScenario(true);
      setLoadingRec(true);
      setErrorMsg("");
      try {
        const res = await api.stepSimulator(direction);
        if (reqId !== scenarioReqIdRef.current) return;
        const curSc = scenarios.find((s) => s.scenario_id === activeScenarioId);
        const count = curSc?.step_count ?? 1;
        if (typeof res.step_index === "number") {
          setScenarioStepIndex(res.step_index);
        } else {
          setScenarioStepIndex((prev) =>
            count > 1 ? (prev + (direction === "next" ? 1 : -1) + count) % count : 0
          );
        }
        setDraft(res.draft_state);
        applyRestRecommendation(res.latest_recommendation);
      } catch (err) {
        if (reqId !== scenarioReqIdRef.current) return;
        const msg = err instanceof Error ? err.message : "Could not step practice scenario.";
        setErrorMsg(msg);
        pushToast(msg, "warn");
      } finally {
        if (reqId === scenarioReqIdRef.current) {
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
      if (
        target.kind === "ban" &&
        target.existingName &&
        target.existingName.toLowerCase() === championName.toLowerCase()
      ) {
        return;
      }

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
          const currentBans = target.team === "my" ? draft?.my_bans ?? [] : draft?.their_bans ?? [];
          let res;
          if (!target.existingName) {
            res = await api.editBoardBan({
              team: target.team,
              champion_name: championName,
              action: "add",
              auto_recommend: Boolean(draft?.is_my_turn),
            });
          } else if (currentBans.length < 5) {
            await api.editBoardBan({
              team: target.team,
              champion_name: championName,
              action: "add",
              auto_recommend: false,
            });
            res = await api.editBoardBan({
              team: target.team,
              champion_name: target.existingName,
              action: "remove",
              auto_recommend: Boolean(draft?.is_my_turn),
            });
          } else {
            await api.editBoardBan({
              team: target.team,
              champion_name: target.existingName,
              action: "remove",
              auto_recommend: false,
            });
            try {
              res = await api.editBoardBan({
                team: target.team,
                champion_name: championName,
                action: "add",
                auto_recommend: Boolean(draft?.is_my_turn),
              });
            } catch (addErr) {
              await api
                .editBoardBan({
                  team: target.team,
                  champion_name: target.existingName,
                  action: "add",
                  auto_recommend: false,
                })
                .catch(() => {});
              throw addErr;
            }
          }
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
          pushToast(`Added ${championName} to bench`, "info");
        }
      } catch (err) {
        if (reqId !== navReqIdRef.current) return;
        const msg = err instanceof Error ? err.message : "Could not update board.";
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
        pushToast(`Swapped → ${championName}`, "success");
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
    setComplianceError("");
    try {
      const report = await api.getComplianceReport();
      setComplianceReport(report);
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Failed to run compliance check.";
      setComplianceError(msg);
      pushToast(msg, "warn");
    } finally {
      setLoadingCompliance(false);
    }
  };

  const handleSaveConfig = async (patch: ConfigUpdate) => {
    const prevOpgg = config?.opgg;
    const res = await api.updateConfig(patch);
    setConfig(res.config);
    setSecretsStatus(res.secrets_status);
    setProviders(res.providers);
    setSoundEnabled(res.config.notifications.sound_alerts);
    if (res.config.riot.preferred_role) {
      setMetaRole(res.config.riot.preferred_role);
    }
    pushToast("Settings saved", "success");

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

  const handleResetProviders = async (providerId?: string) => {
    const res = await api.resetProviders(providerId);
    setProviders(res.providers);
    pushToast("Provider session limits reset", "success");
  };

  const handleSyncRiot = async (gameName: string, tagLine: string, platform: string, role: RoleName) => {
    const synced = await api.syncPlayer({
      game_name: gameName,
      tag_line: tagLine,
      platform,
      preferred_role: role,
      force_refresh: true,
      persist: true,
    });
    if (synced.data_source === "demo_profile") {
      throw new Error("Could not fetch a live Riot profile for that Riot ID.");
    }
    setProfile(synced);
    opggMetaCacheRef.current.clear();
    const archetype = synced.playstyle?.archetype?.trim();
    pushToast(
      archetype ? `Synced ${synced.riot_id} · ${archetype}` : `Synced ${synced.riot_id}`,
      "success"
    );
    return synced;
  };

  const handleCheckUpdates = async () => {
    try {
      const st = await api.checkForUpdates(true, Boolean(config?.updates?.auto_install));
      if (st.latest_version) lastSeenUpdateVersionRef.current = st.latest_version;
      setUpdateStatus(st);
      if (st.update_available) {
        setUpdateBannerDismissed(false);
        pushToast(`v${st.latest_version} available`, "success");
      } else if (st.state === "up_to_date") {
        pushToast(`Up to date (v${st.current_version})`, "info");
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
        pushToast(`Installing v${st.latest_version}...`, "success");
      } else if (st.state === "downloading" || st.state === "verifying") {
        pushToast(`Downloading v${st.latest_version}...`, "info");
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

  const recommendations = useMemo(
    () => recommendation?.recommendations ?? [],
    [recommendation]
  );

  // Global keyboard shortcuts for fast 30-second live draft execution
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      const tag = target?.tagName;
      if (tag === "SELECT") {
        return;
      }
      if (tag === "INPUT" || tag === "TEXTAREA" || target?.isContentEditable) {
        if (e.key === "Escape") {
          setSettingsOpen(false);
          setComplianceOpen(false);
          setShortcutsOpen(false);
          setPickerTarget(null);
        }
        return;
      }
      if (e.metaKey || e.ctrlKey || e.altKey) return;

      if (e.key === "Escape") {
        setSettingsOpen(false);
        setComplianceOpen(false);
        setShortcutsOpen(false);
        setPickerTarget(null);
      } else if (e.key === "?" && !settingsOpen && !complianceOpen && !pickerTarget) {
        e.preventDefault();
        setShortcutsOpen((v) => !v);
      } else if (settingsOpen || complianceOpen || shortcutsOpen || pickerTarget) {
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
        recommendations.length > 0
      ) {
        const idx = Number(e.key) - 1;
        const targetRec = recommendations[idx];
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
    recommendations,
    handleRefreshAdvice,
    copyChampionName,
    settingsOpen,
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

  const benchUnavailableNames = useMemo(() => {
    const set = new Set<string>(unavailableNames);
    if (draft) {
      draft.my_team.forEach((s) => {
        if (s.champion_name) set.add(s.champion_name.toLowerCase());
      });
      benchChampions.forEach((bc) => {
        if (bc.champion_name) set.add(bc.champion_name.toLowerCase());
      });
    }
    return set;
  }, [unavailableNames, draft, benchChampions]);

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
  const compGapText = recommendation?.team_comp_gap || "";
  const isCriticalCompGap = compGapText.toUpperCase().includes("CRITICAL");
  const showCompGapBanner = Boolean(
    compGapText && (isCriticalCompGap || !/balanced damage profile/i.test(compGapText))
  );

  // Quiet single-line read showing ONLY non-obvious reads (pick order + lane opponent / predicted opponent)
  const laneReadText = useMemo(() => {
    if (isAramMode || !laneRead) return "";
    const parts: string[] = [];
    if (laneRead.pick_position_mode) {
      parts.push(
        laneRead.pick_position_mode === "blind_pick"
          ? "Blind pick"
          : laneRead.pick_position_mode === "last_pick"
          ? "Last pick"
          : laneRead.pick_position_mode === "counter_pick"
          ? "Counter pick"
          : laneRead.pick_position_mode.replace(/_/g, " ")
      );
    }
    if (
      laneRead.enemy_lane_status === "predicted" &&
      (laneRead.predicted_lane_opponents?.length ?? 0) > 0
    ) {
      const predicted = laneRead.predicted_lane_opponents!
        .slice(0, 2)
        .map((p) => p.champion)
        .join(" / ");
      parts.push(`~vs ${predicted}`);
    } else if (laneRead.enemy_lane_opponent) {
      parts.push(`vs ${laneRead.enemy_lane_opponent}`);
    }
    return parts.join(" · ");
  }, [isAramMode, laneRead]);

  const liveStatus = formatGameflowStatus(draft?.gameflow_phase, Boolean(draft?.lcu_connected));
  const hasLinkedRiotProfile = Boolean(profile && profile.data_source !== "demo_profile");

  // Full Riot Pool panel (shown on Standby)
  const riotPoolPanel = hasLinkedRiotProfile && profile ? (
    <section className="panel" aria-label="Your Champion Pool & Mastery">
      <div className="panel-header">
        <h2 className="panel-title">
          Riot Pool ·{" "}
          <span className="mono" style={{ textTransform: "none" }}>
            {profile.riot_id}
          </span>
        </h2>
        <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
          <span className="meta-pill">
            {profile.recent_win_rate}% WR ({profile.total_recent_games}g)
            {profile.account_streak ? ` · ${profile.account_streak}` : ""}
          </span>
          {profile.playstyle?.archetype && (
            <span className="meta-pill" title={`Source: ${profile.data_source}`}>
              {profile.playstyle.archetype}
            </span>
          )}
        </div>
      </div>
      <div className="pool-body">
        {profile.playstyle && profile.playstyle.confidence > 0 && (
          <div className="playstyle-strip" aria-label="Playstyle Summary">
            <span className="playstyle-summary" title={profile.playstyle.summary}>
              {profile.playstyle.summary}
            </span>
            <div className="playstyle-chips">
              {profile.playstyle.highlights.slice(0, 3).map((hl) => (
                <span key={hl} className="playstyle-chip">
                  {hl}
                </span>
              ))}
            </div>
          </div>
        )}
        <div className="pool-chips">
          {profile.recent_champions.slice(0, 6).map((c) => {
            const m = profile.masteries.find((x) => x.champion_id === c.champion_id);
            const recentTip =
              c.recent_games && c.recent_games < c.games
                ? ` · Last 30: ${c.recent_games}g (${c.recent_win_rate ?? c.win_rate}%) vs Season: ${c.games}g (${c.win_rate}%)`
                : "";
            return (
              <button
                key={c.champion_id}
                type="button"
                className="pool-chip pool-chip--interactive"
                onClick={() => copyChampionName(c.champion_name)}
                title={`Click to copy ${c.champion_name}${recentTip}`}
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
        <p style={{ margin: 0 }}>
          Link Riot ID (no API key needed) to learn your playstyle
        </p>
        <button
          id="connect-riot-id-btn"
          type="button"
          className="btn btn--ghost"
          onClick={() => setSettingsOpen(true)}
        >
          Connect
        </button>
      </div>
    </section>
  );

  // Slim 1-line Playstyle strip during active timed draft (hidden when unlinked)
  const draftPlaystyleStrip =
    hasLinkedRiotProfile && profile?.playstyle && profile.playstyle.confidence > 0 ? (
      <div className="panel playstyle-slim-bar" aria-label="Playstyle Summary">
        <span className="playstyle-summary" title={profile.playstyle.summary}>
          <strong>{profile.playstyle.archetype || profile.riot_id}</strong>
          {" · "}
          {profile.playstyle.summary}
        </span>
        {profile.playstyle.highlights.slice(0, 2).map((hl) => (
          <span key={hl} className="playstyle-chip">
            {hl}
          </span>
        ))}
      </div>
    ) : null;

  const currentRoleUpper = (draft?.local_role || "MIDDLE").toUpperCase();
  const isKnownRole = META_ROLES.some((r) => r.id === currentRoleUpper);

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
              appView === "mayhem_ingame" ? "mode-nav-btn--active" : ""
            }`}
            onClick={handleOpenMayhemInGame}
            title="ARAM: Mayhem Augment & Refresh Advisor"
          >
            {liveGame?.in_game && <span className="status-dot" />}
            <Layers size={13} />
            Augments
          </button>
        </nav>

        <div className="header-controls">
          <button
            id="provider-status-pill"
            type="button"
            className={`status-chip ${failoverAlert ? "status-chip--failover" : ""}`}
            onClick={() => setSettingsOpen(true)}
            title="Engine status & Settings"
          >
            <Cpu size={13} />
            <span>{shortProviderName(activeProvider?.display_name)}</span>
            {wsConnected ? (
              <span className="status-dot" aria-label="WebSocket connected" title="Connected" />
            ) : (
              <span className="ws-reconnecting-tag" title="Reconnecting...">
                · Reconnecting
              </span>
            )}
          </button>

          <button
            id="toggle-sound-btn"
            type="button"
            className={`btn btn--ghost btn--icon ${soundEnabled ? "btn--icon-active" : ""}`}
            onClick={handleToggleSoundAlerts}
            title={soundEnabled ? "Mute chimes" : "Enable chimes"}
            aria-label="Toggle audio alerts"
          >
            {soundEnabled ? <Volume2 size={14} /> : <VolumeX size={14} />}
          </button>

          <button
            id="open-settings-btn"
            type="button"
            className="btn btn--ghost btn--icon"
            onClick={() => setSettingsOpen(true)}
            title="Settings (,)"
            aria-label="Settings"
          >
            <Settings size={14} />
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
                      ? "Restart & Update"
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

      {/* Global Alerts (visible across Draft, Stats, Meta, Augments) */}
      {(errorMsg || failoverAlert) && (
        <div className="app-alert-stack">
          {errorMsg && (
            <div className="failover-banner failover-banner--error" role="alert">
              <div className="failover-banner-content">
                <AlertTriangle size={15} style={{ flexShrink: 0, marginTop: 1 }} />
                <div>
                  <strong>Connection Notice</strong>
                  <p>{errorMsg}</p>
                </div>
              </div>
              <button
                type="button"
                className="btn btn--ghost btn--icon"
                style={{ color: "#fecaca" }}
                onClick={() => setErrorMsg("")}
                title="Dismiss"
                aria-label="Dismiss notice"
              >
                <X size={14} />
              </button>
            </div>
          )}

          {failoverAlert && (
            <div id="failover-alert-banner" className="failover-banner" role="status">
              <div className="failover-banner-content">
                <Zap size={15} style={{ flexShrink: 0, marginTop: 1 }} />
                <div>
                  <strong>
                    Failover: {failoverAlert.from_provider} → {failoverAlert.to_provider}
                  </strong>
                  <p>{failoverAlert.detail}</p>
                </div>
              </div>
              <button
                type="button"
                className="btn btn--ghost"
                style={{ padding: "4px 8px", fontSize: 11.5 }}
                onClick={() => setFailoverAlert(null)}
              >
                Dismiss
              </button>
            </div>
          )}
        </div>
      )}

      {appView === "mayhem_ingame" ? (
        <main className="mayhem-shell">
          <Suspense
            fallback={
              <div className="loading-state" style={{ minHeight: 320 }}>
                <div className="spinner" />
                <span>Loading augments...</span>
              </div>
            }
          >
            <MayhemInGameView
              liveGame={liveGame}
              suggestedChampion={suggestedMayhemChamp}
              inspectedChampion={inspectedMayhem}
              championCatalog={championCatalog}
              onLiveGameUpdate={setLiveGame}
              onToast={pushToast}
              overlayState={overlayState}
              onOverlayStateChange={setOverlayState}
              overlayConfig={config?.overlay}
              onOpenSettings={() => setSettingsOpen(true)}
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
          <section className="panel meta-explorer-panel" aria-label="OP.GG Meta">
            <div className="meta-explorer-toolbar">
              <div className="meta-explorer-filters">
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
                    Mayhem
                  </button>
                </div>
              </div>
            </div>

            <Suspense
              fallback={
                <div className="loading-state" style={{ minHeight: 320 }}>
                  <div className="spinner" />
                  <span>Loading meta...</span>
                </div>
              }
            >
              <OpggMetaView
                meta={opggMeta}
                loading={loadingOpggMeta}
                error={opggMetaError}
                unavailableNames={isLiveLcuDraft ? unavailableNames : EMPTY_NAMES}
                hidePersonalForm={!hasLinkedRiotProfile}
                onRefresh={handleRefreshExplorerMeta}
                onCopyChampion={copyChampionName}
                onInspectAugments={handleInspectMayhemAugments}
              />
            </Suspense>
          </section>
        </main>
      ) : !inActiveDraft ? (
        /* Clean Single-Column Live Standby Dashboard */
        <main className="standby-layout">
          <div className="center-stage">
            <section className="panel" aria-label="DraftSage Readiness Hub" aria-live="polite">
              <div className="standby-hub">
                <div className="standby-panel-header">
                  <div className="turn-headline-group">
                    <div className="turn-eyebrow">
                      <span>{liveStatus.short.toUpperCase()}</span>
                    </div>
                    <h2 className="turn-headline">{liveStatus.headline}</h2>
                    <p className="standby-desc">{liveStatus.detail}</p>
                  </div>

                  <div className="turn-actions">
                    <button
                      id="open-draft-practice-btn"
                      type="button"
                      className="btn btn--primary"
                      onClick={() => void handleEnterPractice()}
                      disabled={switchingScenario}
                      title="Open Practice Sandbox"
                    >
                      <Play size={13} /> Draft Practice
                    </button>
                    <button
                      id="sync-live-status-btn"
                      type="button"
                      className="btn btn--ghost"
                      onClick={handleSyncLiveClient}
                      disabled={loadingRec}
                      title="Check League Client status"
                    >
                      <RefreshCw size={13} /> Sync
                    </button>
                  </div>
                </div>
              </div>
            </section>

            {riotPoolPanel}
          </div>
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
                    ? "Your Squad"
                    : draft.my_side === "blue"
                    ? "Blue Team"
                    : "Red Team"
                }
                slots={draft.my_team}
                bans={draft.my_bans}
                comp={draft.team_comp}
                compScore={draft.comp_scorecard?.my_team}
                isAram={isAramMode}
                anonymized={draft.anonymized}
                editable={isPracticeActive}
                teamKey="my"
                onEditSlot={handleEditSlot}
                onEditBan={handleEditBan}
              />
            )}
          </div>

          {/* Center Stage: Live Turn Banner + Recommendations / OP.GG Win-Rate Meta + Slim Playstyle */}
          <div className="center-stage">
            {/* Interactive Practice Sandbox Controls (Simulator mode only) */}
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
                    <span className="practice-bar-badge">PRACTICE</span>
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
                        {Math.min(scenarioStepIndex + 1, totalSteps)}/{totalSteps}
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
                  </div>
                  <div className="practice-bar-actions">
                    {totalSteps > 1 && (
                      <>
                        <button
                          id="practice-prev-step-btn"
                          type="button"
                          className="btn btn--ghost btn--icon"
                          onClick={() => void handleStepScenario("prev")}
                          disabled={switchingScenario}
                          aria-label="Previous turn"
                          title="Previous turn"
                        >
                          <ChevronLeft size={13} />
                        </button>
                        <button
                          id="practice-next-step-btn"
                          type="button"
                          className="btn btn--ghost btn--icon"
                          onClick={() => void handleStepScenario("next")}
                          disabled={switchingScenario}
                          aria-label="Next turn"
                          title="Next turn"
                        >
                          <ChevronRight size={13} />
                        </button>
                      </>
                    )}
                    <button
                      id="practice-exit-btn"
                      type="button"
                      className="btn btn--ghost"
                      style={{ padding: "4px 9px", fontSize: 11.5 }}
                      onClick={handleSyncLiveClient}
                      disabled={switchingScenario || loadingRec}
                      title="Exit Practice Sandbox and return to live League Client monitoring"
                    >
                      Exit
                    </button>
                  </div>
                </section>
              );
            })()}

            {/* Live Turn Banner */}
            <section className={turnBannerClass} aria-live="polite">
              <div className="turn-banner-top">
                <div
                  className="turn-headline-group"
                  style={{ display: "flex", flexDirection: "row", alignItems: "center", gap: 9, flexWrap: "nowrap", minWidth: 0 }}
                >
                  {isAramMode ? (
                    <span className={`mode-badge ${isMayhemMode ? "mode-badge--mayhem" : "mode-badge--aram"}`}>
                      {isMayhemMode ? "Mayhem" : "ARAM"}
                    </span>
                  ) : draft ? (
                    <select
                      className="inline-role-select"
                      aria-label="Active lane role"
                      value={currentRoleUpper}
                      disabled={switchingRole}
                      onChange={(e) => {
                        const val = e.target.value;
                        if (META_ROLES.some((r) => r.id === val)) {
                          void handleInlineRoleSwitch(val as RoleName);
                        }
                      }}
                      title="Switch lane role"
                    >
                      {!isKnownRole && (
                        <option value={currentRoleUpper} disabled>
                          {currentRoleUpper}
                        </option>
                      )}
                      {META_ROLES.map((r) => (
                        <option key={r.id} value={r.id}>
                          {r.short}
                        </option>
                      ))}
                    </select>
                  ) : (
                    <span className="mode-badge">MID</span>
                  )}
                  <h2 className="turn-headline">
                    {isAramMode
                      ? "Keep vs Bench"
                      : draft?.is_my_turn
                      ? draft.turn_action_type === "ban"
                        ? "Your Ban"
                        : "Your Pick"
                      : draft?.phase === "PLANNING"
                      ? "Declare Intent"
                      : draft?.phase === "FINALIZATION"
                      ? "All Picks Locked"
                      : draft?.phase === "GAME_STARTING"
                      ? "Match Starting"
                      : "Waiting for Turn"}
                  </h2>
                </div>

                <div className="turn-actions">
                  <TurnCountdownPill
                    isMyTurn={Boolean(draft?.is_my_turn)}
                    timeLeftMs={draft?.time_left_ms ?? 0}
                    draftFingerprint={draft?.draft_fingerprint ?? ""}
                  />
                  {draft?.is_my_turn && (
                    <button
                      id="refresh-advice-btn"
                      type="button"
                      className="btn btn--primary"
                      onClick={() => handleRefreshAdvice()}
                      disabled={loadingRec}
                      title="Re-analyze turn (R)"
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

            {/* Shared Team Bench Strip (ARAM & ARAM: Mayhem) */}
            {isAramMode && (
              <section id="aram-bench-bar" className="panel bench-panel" aria-label="Shared Team Bench">
                <div className="bench-header">
                  <span className="panel-title" style={{ flexShrink: 0 }}>Bench</span>
                  <div className="bench-chips">
                    {benchChampions.length === 0 ? (
                      <span className="field-hint">Empty</span>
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
                                ? `Swap roll to ${bc.champion_name}`
                                : `Copy ${bc.champion_name}`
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
                              title={`Remove ${bc.champion_name}`}
                            >
                              <X size={11} />
                            </button>
                          )}
                        </div>
                      ))
                    )}
                  </div>
                  {isPracticeActive && (
                    <button
                      id="bench-add-champ-btn"
                      type="button"
                      className="btn btn--ghost"
                      style={{ padding: "3px 8px", fontSize: 11.5, flexShrink: 0 }}
                      onClick={() => setPickerTarget({ kind: "bench" })}
                      disabled={loadingRec}
                    >
                      <Plus size={12} /> Add
                    </button>
                  )}
                </div>
              </section>
            )}

            {/* Main Center Panel: Tabs for Picks/Bans vs OP.GG Meta */}
            <section className="panel" aria-label="Draft Recommendations and OP.GG Meta">
              <div className="center-tabs-header">
                <div className="center-tabs" role="tablist">
                  <button
                    id="tab-ai-advice"
                    type="button"
                    role="tab"
                    aria-selected={centerTab === "advice"}
                    className={`center-tab ${centerTab === "advice" ? "center-tab--active" : ""}`}
                    onClick={() => setCenterTab("advice")}
                  >
                    {isAramMode
                      ? "Rankings"
                      : draft?.is_my_turn
                      ? (recommendation?.turn_type ?? draft.turn_action_type) === "ban"
                        ? "Bans"
                        : "Picks"
                      : "Advice"}
                  </button>
                  <button
                    id="tab-opgg-meta"
                    type="button"
                    role="tab"
                    aria-selected={centerTab === "opgg_meta"}
                    className={`center-tab ${centerTab === "opgg_meta" ? "center-tab--active" : ""}`}
                    onClick={() => setCenterTab("opgg_meta")}
                  >
                    <TrendingUp size={13} />
                    OP.GG Meta
                  </button>
                </div>

                {recommendation && centerTab === "advice" && (
                  <div className="rec-meta-pills">
                    {refiningAi ? (
                      <AiRefiningPill
                        active={refiningAi}
                        resetKey={String(recommendation?.generated_at ?? "")}
                      />
                    ) : (() => {
                      const priorityLabel =
                        recommendation.opgg_ranking_priority === "win_rate" ? "WR > Tier" : "Tier First";
                      const coverageDetail = isAramMode
                        ? `${recommendation.evaluated_candidates_count} options · ${alliesConsidered} squad, ${benchConsidered} bench`
                        : `${recommendation.evaluated_candidates_count} candidates · ${alliesConsidered} allies, ${enemiesConsidered} enemies, ${bansConsidered} bans`;
                      const failoverDetail =
                        recommendation.failover_events && recommendation.failover_events.length > 0
                          ? ` | Failover: ${recommendation.failover_events
                              .map(
                                (f) =>
                                  `${formatProviderLabel(f.from_provider)} → ${formatProviderLabel(f.to_provider)}: ${f.detail || f.reason}`
                              )
                              .join(" | ")}`
                          : "";
                      return (
                        <span
                          className="rec-engine-status"
                          title={`OP.GG: ${priorityLabel} · ${coverageDetail}${failoverDetail}`}
                        >
                          {recommendation.provider_used === "instant_opgg_engine"
                            ? "Instant"
                            : shortProviderName(formatProviderLabel(recommendation.provider_used))}{" "}
                          · {recommendation.latency_ms}ms
                        </span>
                      );
                    })()}
                  </div>
                )}
              </div>

              {centerTab === "opgg_meta" ? (
                <Suspense
                  fallback={
                    <div className="loading-state">
                      <div className="spinner" />
                      <span>Loading meta...</span>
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
                    onInspectAugments={handleInspectMayhemAugments}
                  />
                </Suspense>
              ) : (
                <>
                  {/* Actionable Comp Gap / Quiet Single-Line Lane Read */}
                  {recommendation && (showCompGapBanner || Boolean(laneReadText)) && (
                    <div className="coverage-strip">
                      {showCompGapBanner && (
                        <div
                          id="team-comp-gap-banner"
                          className={`comp-gap-banner ${isCriticalCompGap ? "comp-gap-banner--critical" : ""}`}
                          style={{ width: "100%" }}
                          role="status"
                        >
                          <AlertTriangle size={13} style={{ flexShrink: 0, marginTop: 1 }} />
                          <span>
                            <strong>Comp:</strong> {compGapText}
                          </span>
                        </div>
                      )}

                      {laneReadText && (
                        <div
                          id="lane-matchup-read"
                          className="lane-read-line"
                          title={laneRead?.enemy_lane_reason || "Lane matchup context"}
                        >
                          {laneReadText}
                        </div>
                      )}
                    </div>
                  )}

                  {loadingRec && !recommendation ? (
                    <div className="loading-state">
                      <div className="spinner" />
                      <span>
                        {isAramMode
                          ? `Scoring roll & ${benchChampions.length} bench...`
                          : "Scoring candidates..."}
                      </span>
                    </div>
                  ) : recommendation ? (
                    <>
                    {draft?.comp_scorecard && (
                      <CompScoreCard
                        scorecard={draft.comp_scorecard}
                        mySide={draft.my_side}
                        compact
                      />
                    )}
                    <div className={`rec-list ${aiFlashActive ? "rec-list--ai-flash" : ""}`}>
                      {recommendations.map((rec, idx) => {
                        const isBan = recommendation.turn_type === "ban";
                        const isCompFix = rec.tag.toLowerCase().includes("comp");
                        const isComfort =
                          rec.tag.toLowerCase().includes("comfort") ||
                          rec.tag.toLowerCase().includes("mastery");
                        const isTopWr = rec.tag.toLowerCase().includes("win");

                        const cardKey = rec.champion_name;
                        const isExpanded = expandedCards[cardKey] ?? false;
                        const poolStatus = rec.pool_status || "";
                        const augments = rec.recommended_augments ?? [];
                        const dmgUpper = (rec.damage_type || "").toUpperCase();
                        const dmgLabel =
                          dmgUpper === "MIXED" || dmgUpper === "HYBRID"
                            ? "MIX"
                            : dmgUpper === "UTILITY" || dmgUpper === "SUPPORT"
                            ? "UTIL"
                            : dmgUpper;
                        const rawTag = (rec.tag || "")
                          .replace(/^Swap from Bench\s*·\s*/i, "")
                          .replace(/^Keep Current\s*·\s*/i, "")
                          .trim();
                        const shortTag =
                          rawTag.length > 18 ? `${rawTag.slice(0, 17).trim()}…` : rawTag;
                        const tagModCls = isBan
                          ? "rec-tag-chip--ban"
                          : isComfort
                          ? "rec-tag-chip--comfort"
                          : isTopWr
                          ? "rec-tag-chip--wr"
                          : isCompFix
                          ? "rec-tag-chip--comp"
                          : "";
                        const recTagLabel =
                          poolStatus === "current"
                            ? "Keep"
                            : poolStatus === "bench"
                            ? "Bench"
                            : poolStatus === "trade_target"
                            ? "Trade"
                            : shortTag;
                        const recTagClass =
                          poolStatus === "current"
                            ? "rec-tag-chip rec-tag-chip--current"
                            : poolStatus === "bench"
                            ? "rec-tag-chip rec-tag-chip--bench"
                            : poolStatus === "trade_target"
                            ? "rec-tag-chip rec-tag-chip--trade"
                            : `rec-tag-chip ${tagModCls}`.trim();
                        const subMeta = [
                          rec.win_rate_rank > 0 ? `#${rec.win_rate_rank} WR` : "",
                          rec.opgg_tier > 0 ? `T${rec.opgg_tier}` : "",
                          rec.personal_games > 0 && rec.personal_win_rate != null
                            ? `${rec.personal_win_rate}% (${rec.personal_games}g)`
                            : "",
                          rec.mastery_points > 0 ? formatMastery(rec.mastery_points) : "",
                        ]
                          .filter(Boolean)
                          .join(" · ");
                        const normMatchupDelta = normalizeDelta(rec.matchup_delta);
                        const allSignalBadges = rec.signal_badges ?? [];
                        const warningBadges = allSignalBadges.filter((b) => b.startsWith("⚠")).slice(0, 1);
                        const detailSignalBadges = allSignalBadges.filter((b) => !b.startsWith("⚠"));

                        const rationaleLower = (rec.rationale || "").toLowerCase();
                        const rawCounterNotes = rec.counter_notes.filter((note) => {
                          const trimmed = note.trim();
                          if (!trimmed) return false;
                          const lower = trimmed.toLowerCase();
                          if (
                            augments.length > 0 &&
                            lower.startsWith("top mayhem augments to hunt")
                          ) {
                            return false;
                          }
                          return !rationaleLower.includes(lower);
                        });
                        const uniqueCounterNotes =
                          rawCounterNotes.length === 0 &&
                          augments.length === 0 &&
                          rec.counter_notes.length > 0
                            ? rec.counter_notes.filter((n) => n.trim().length > 0)
                            : rawCounterNotes;
                        const uniqueSynergyNotes = rec.synergy_notes.filter((note) => {
                          const trimmed = note.trim();
                          if (!trimmed) return false;
                          return !rationaleLower.includes(trimmed.toLowerCase());
                        });
                        const hasDetailCols =
                          uniqueCounterNotes.length > 0 || uniqueSynergyNotes.length > 0;

                        return (
                          <article
                            key={cardKey}
                            className={`rec-card ${rec.rank === 1 ? "rec-card--top" : ""}`}
                          >
                            <div className="rec-card-top">
                              <div className="rec-identity">
                                <span className={`rec-rank ${rec.rank === 1 ? "rec-rank--1" : ""}`}>
                                  {rec.rank}
                                </span>
                                <ChampionPortrait name={rec.champion_name} iconUrl={rec.icon_url} size="md" />
                                <div className="rec-name-block">
                                  <h3 className="rec-name-line">
                                    <span>{rec.champion_name}</span>
                                    {dmgLabel && (
                                      <span
                                        className={`dmg-cue dmg-cue--${dmgUpper.toLowerCase()}`}
                                        title={`Damage: ${dmgUpper}`}
                                      >
                                        {dmgLabel}
                                      </span>
                                    )}
                                    {recTagLabel && (
                                      <span
                                        className={recTagClass}
                                        title={rec.tag || recTagLabel}
                                      >
                                        {recTagLabel}
                                      </span>
                                    )}
                                  </h3>
                                  {subMeta && <div className="rec-sub-meta">{subMeta}</div>}
                                </div>
                              </div>

                              <div className="rec-kpis">
                                <div className="kpi-cell">
                                  <span className="kpi-label">WR</span>
                                  <span
                                    className={`kpi-value ${
                                      rec.meta_win_rate >= 52.0 ? "kpi-value--pos" : ""
                                    }`}
                                  >
                                    {rec.meta_win_rate.toFixed(1)}%
                                  </span>
                                </div>
                                <div className="kpi-cell">
                                  <span className="kpi-label">
                                    {isBan ? "Threat" : isAramMode ? "Comp" : "Lane"}
                                  </span>
                                  <span
                                    className={`kpi-value ${
                                      normMatchupDelta > 0
                                        ? "kpi-value--pos"
                                        : normMatchupDelta < 0
                                        ? "kpi-value--neg"
                                        : ""
                                    }`}
                                  >
                                    {normMatchupDelta > 0
                                      ? `+${normMatchupDelta.toFixed(1)}%`
                                      : `${normMatchupDelta.toFixed(1)}%`}
                                  </span>
                                </div>
                                <div className="kpi-cell">
                                  <span className="kpi-label">Fit</span>
                                  <span className="kpi-value kpi-value--gold">{rec.confidence_score}</span>
                                </div>

                                <button
                                  type="button"
                                  className="btn btn--ghost btn--icon"
                                  onClick={() => copyChampionName(rec.champion_name)}
                                  aria-label={`Copy ${rec.champion_name}`}
                                  title={
                                    idx < 4
                                      ? `Copy ${rec.champion_name} (${idx + 1})`
                                      : `Copy ${rec.champion_name}`
                                  }
                                >
                                  {copiedChamp === rec.champion_name ? (
                                    <Check size={13} color="var(--emerald)" />
                                  ) : (
                                    <Copy size={13} />
                                  )}
                                </button>

                                <button
                                  type="button"
                                  className="btn btn--ghost btn--icon"
                                  onClick={() =>
                                    setExpandedCards((prev) => ({ ...prev, [cardKey]: !isExpanded }))
                                  }
                                  title={isExpanded ? "Collapse" : "Details"}
                                  aria-label={isExpanded ? "Collapse card" : "Expand card"}
                                >
                                  {isExpanded ? <ChevronUp size={13} /> : <ChevronDown size={13} />}
                                </button>
                              </div>
                            </div>

                            <p className="rec-rationale">{rec.rationale}</p>

                            {warningBadges.length > 0 && (
                              <div className="signal-badge-row" aria-label="Draft warning">
                                {warningBadges.map((badge) => (
                                  <span key={badge} className="signal-badge signal-badge--warn">
                                    {badge.replace(/^⚠\s*/, "")}
                                  </span>
                                ))}
                              </div>
                            )}

                            {augments.length > 0 && (
                              <div className="mayhem-augments-strip" aria-label="Recommended Augments">
                                <span className="mayhem-augments-label">Augments</span>
                                {augments.slice(0, 3).map((aug) => {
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
                                          : `${aug.name} (${aug.grade})`
                                      }
                                    >
                                      <span className={augmentGradeClass(aug.grade)}>{aug.grade}</span>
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
                                {detailSignalBadges.length > 0 && (
                                  <div className="signal-badge-row" aria-label="Draft signals">
                                    {detailSignalBadges.map((badge) => (
                                      <span key={badge} className={getSignalBadgeClass(badge)}>
                                        {badge}
                                      </span>
                                    ))}
                                  </div>
                                )}

                                {hasDetailCols ? (
                                  <div className="rec-details-grid">
                                    {uniqueCounterNotes.length > 0 && (
                                      <div className="rec-detail-col">
                                        <strong>
                                          {isBan
                                            ? "Threat"
                                            : isAramMode
                                            ? "Mode Fit"
                                            : "Matchup"}
                                        </strong>
                                        <div>{uniqueCounterNotes.join(" · ")}</div>
                                      </div>
                                    )}
                                    {uniqueSynergyNotes.length > 0 && (
                                      <div className="rec-detail-col">
                                        <strong>
                                          {isBan
                                            ? "Protection"
                                            : "Synergy"}
                                        </strong>
                                        <div>{uniqueSynergyNotes.join(" · ")}</div>
                                      </div>
                                    )}
                                  </div>
                                ) : !rec.tradeoff && detailSignalBadges.length === 0 ? (
                                  <div className="rec-tradeoff" style={{ color: "var(--text-muted)" }}>
                                    No extra matchup notes.
                                  </div>
                                ) : null}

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
                    </>
                  ) : draft?.comp_scorecard ? (
                    <CompScoreCard scorecard={draft.comp_scorecard} mySide={draft.my_side} />
                  ) : (
                    <div className="empty-state" style={{ display: "grid", gap: 10, justifyItems: "center" }}>
                      <p style={{ margin: 0 }}>
                        {draft?.phase === "PLANNING"
                          ? "Advice pushes when your Ban or Pick turn starts."
                          : draft?.phase === "FINALIZATION" || draft?.phase === "GAME_STARTING"
                          ? "Draft locked. Set runes and spells."
                          : "Waiting for your turn."}
                      </p>
                      <button
                        type="button"
                        className="btn btn--ghost"
                        style={{ padding: "5px 11px", fontSize: 12 }}
                        onClick={() => setCenterTab("opgg_meta")}
                      >
                        <TrendingUp size={13} /> Browse Meta
                      </button>
                    </div>
                  )}
                </>
              )}
            </section>

            {draftPlaystyleStrip}
          </div>

          {/* Right Column: Enemy Team */}
          <div className="rail-column">
            {draft && (
              <TeamRail
                side={draft.my_side === "blue" ? "red" : "blue"}
                title={
                  isAramMode
                    ? "Opponents"
                    : draft.my_side === "blue"
                    ? "Red Team"
                    : "Blue Team"
                }
                slots={draft.their_team}
                bans={draft.their_bans}
                comp={draft.enemy_comp}
                compScore={draft.comp_scorecard?.enemy_team}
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
                : "Add to Bench"
            }
            subtitle={
              pickerTarget.kind === "slot"
                ? "Updates counters, synergy, and comp immediately."
                : pickerTarget.kind === "ban"
                ? "Add or swap a ban."
                : "Add a champion to the shared bench."
            }
            champions={championCatalog}
            catalogError={catalogError}
            onRetryCatalog={() => void loadChampionCatalog()}
            unavailableNames={pickerTarget.kind === "bench" ? benchUnavailableNames : unavailableNames}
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
            onCheckUpdates={handleCheckUpdates}
            onInstallUpdate={handleInstallUpdate}
            onResetProviders={handleResetProviders}
            onOpenCompliance={() => {
              setSettingsOpen(false);
              void openCompliance();
            }}
          />
        )}

        {/* Riot Compliance Audit Modal */}
        {complianceOpen && (
          <ComplianceModal
            report={complianceReport}
            loading={loadingCompliance}
            error={complianceError}
            onRetry={() => void openCompliance()}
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
              <h2 style={{ margin: 0 }}>Keyboard Shortcuts</h2>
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
                <div className="shortcut-row"><kbd>?</kbd><span>Toggle shortcuts</span></div>
                <div className="shortcut-row"><kbd>,</kbd><span>Open Settings</span></div>
                <div className="shortcut-row"><kbd>Esc</kbd><span>Close modal</span></div>
              </div>
              <div className="shortcuts-group">
                <h3>Draft</h3>
                <div className="shortcut-row"><kbd>1</kbd>–<kbd>4</kbd><span>Copy pick</span></div>
                <div className="shortcut-row"><kbd>R</kbd><span>Re-analyze turn</span></div>
              </div>
              <div className="shortcuts-group">
                <h3>Mayhem Augments</h3>
                <div className="shortcut-row"><kbd>1</kbd>–<kbd>3</kbd><span>Focus slot</span></div>
                <div className="shortcut-row"><kbd>Tab</kbd> / <kbd>Enter</kbd><span>Accept match</span></div>
                <div className="shortcut-row"><kbd>C</kbd><span>Clear slots</span></div>
              </div>
              <div className="shortcuts-group">
                <h3>Overlay HUD</h3>
                <div className="shortcut-row"><kbd>1</kbd>–<kbd>3</kbd><span>Pick card</span></div>
                <div className="shortcut-row"><kbd>R</kbd><span>Scan screen</span></div>
                <div className="shortcut-row"><kbd>Esc</kbd><span>Hide HUD</span></div>
              </div>
            </div>
            <div className="modal-footer">
              <button type="button" className="btn btn--primary" onClick={() => setShortcutsOpen(false)}>
                Done
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
