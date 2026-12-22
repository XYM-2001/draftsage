import {
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Dices,
  ExternalLink,
  Eye,
  EyeOff,
  Flame,
  Keyboard,
  Plus,
  Radio,
  RefreshCw,
  RotateCcw,
  Scan,
  Search,
  Settings,
  ShieldCheck,
  Sparkles,
  X,
  Zap,
} from "lucide-react";
import { memo, useCallback, useDeferredValue, useEffect, useMemo, useRef, useState } from "react";
import { api } from "../lib/api";
import type {
  ChampionCatalogItem,
  EvaluatedAugmentOption,
  LiveGameState,
  MayhemAugmentEvaluation,
  MayhemAugmentsCatalogResponse,
  MayhemCatalogAugment,
  MayhemOverlayState,
  OverlayConfig,
} from "../types/draft";
import { ChampionPortrait } from "./ChampionPortrait";

interface MayhemInGameViewProps {
  liveGame: LiveGameState | null;
  suggestedChampion: string;
  championCatalog: ChampionCatalogItem[];
  onLiveGameUpdate: (live: LiveGameState) => void;
  onToast: (message: string, tone?: "info" | "success" | "warn") => void;
  overlayState?: MayhemOverlayState | null;
  onOverlayStateChange?: (overlay: MayhemOverlayState) => void;
  overlayConfig?: OverlayConfig;
  onOpenSettings?: () => void;
}

type RarityFilter = "auto" | "silver" | "gold" | "prismatic";
type ListRarityFilter = "all" | "silver" | "gold" | "prismatic";
type ListGradeFilter = "all" | "S+" | "S" | "A" | "low";

interface MatchHistoryStore {
  picked: string[];
  seen: string[];
}

function historyStorageKey(champ: string): string {
  return `draftsage:mayhem-match:${champ.trim().toLowerCase()}`;
}

function loadMatchHistory(champ: string): MatchHistoryStore {
  try {
    const raw = window.sessionStorage.getItem(historyStorageKey(champ));
    if (!raw) return { picked: [], seen: [] };
    const parsed = JSON.parse(raw) as Partial<MatchHistoryStore>;
    return {
      picked: Array.isArray(parsed.picked) ? parsed.picked.filter((x) => typeof x === "string") : [],
      seen: Array.isArray(parsed.seen) ? parsed.seen.filter((x) => typeof x === "string") : [],
    };
  } catch {
    return { picked: [], seen: [] };
  }
}

function saveMatchHistory(champ: string, history: MatchHistoryStore): void {
  try {
    window.sessionStorage.setItem(historyStorageKey(champ), JSON.stringify(history));
  } catch {
    // Ignore storage quota or private mode restrictions
  }
}

function gradeClass(grade: string): string {
  switch (grade) {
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

function rarityClass(rarity: string): string {
  switch (rarity) {
    case "prismatic":
      return "aug-rarity aug-rarity--prismatic";
    case "gold":
      return "aug-rarity aug-rarity--gold";
    case "silver":
      return "aug-rarity aug-rarity--silver";
    default:
      return "aug-rarity";
  }
}

function formatGameClock(seconds: number): string {
  const s = Math.max(0, Math.floor(seconds));
  const mins = Math.floor(s / 60);
  const rem = s % 60;
  return `${mins}:${String(rem).padStart(2, "0")}`;
}

function formatDataSource(src: string | undefined): string {
  if (src === "opgg_live") return "Live OP.GG";
  if (src === "opgg_cached") return "OP.GG Cached";
  if (src === "opgg_mcp") return "OP.GG MCP";
  return "Offline Snapshot";
}

function AugmentIcon({ name, iconUrl, size = 28 }: { name: string; iconUrl?: string; size?: number }) {
  const [failedUrl, setFailedUrl] = useState<string>("");
  const failed = Boolean(iconUrl && failedUrl === iconUrl);

  if (!iconUrl || failed) {
    const initials = name
      .split(/\s+/)
      .slice(0, 2)
      .map((w) => w[0] || "")
      .join("")
      .toUpperCase();
    return (
      <span
        className="aug-icon-fallback"
        style={{ width: size, height: size, fontSize: Math.max(10, Math.round(size * 0.38)) }}
        aria-hidden="true"
      >
        {initials || "A"}
      </span>
    );
  }
  return (
    <img
      src={iconUrl}
      alt=""
      width={size}
      height={size}
      className="aug-icon-img"
      loading="lazy"
      decoding="async"
      onError={() => setFailedUrl(iconUrl)}
    />
  );
}

export const MayhemInGameView = memo(function MayhemInGameView({
  liveGame,
  suggestedChampion,
  championCatalog,
  onLiveGameUpdate,
  onToast,
  overlayState,
  onOverlayStateChange,
  overlayConfig,
  onOpenSettings,
}: MayhemInGameViewProps) {
  const liveChampKey =
    liveGame?.in_game && liveGame.champion_name ? liveGame.champion_name.toLowerCase() : "";
  const [manualSel, setManualSel] = useState<{ champ: string; liveKey: string }>({
    champ: "",
    liveKey: "",
  });
  const manualChampion = manualSel.liveKey === liveChampKey ? manualSel.champ : "";
  const championName =
    manualChampion ||
    (liveGame?.in_game && liveGame.champion_name ? liveGame.champion_name : suggestedChampion || "Jinx");
  const [champSearchOpen, setChampSearchOpen] = useState(false);
  const [champQuery, setChampQuery] = useState("");
  const deferredChampQuery = useDeferredValue(champQuery);
  const [scanningOverlay, setScanningOverlay] = useState(false);
  const [togglingOverlay, setTogglingOverlay] = useState(false);

  const [catalog, setCatalog] = useState<MayhemAugmentsCatalogResponse | null>(null);
  const [loadingCatalog, setLoadingCatalog] = useState(false);
  const [syncingLive, setSyncingLive] = useState(false);

  // 3 in-game offer slots + independent per-slot refreshes
  const [slotQueries, setSlotQueries] = useState<[string, string, string]>(["", "", ""]);
  const [slotRefreshes, setSlotRefreshes] = useState<[boolean, boolean, boolean]>([true, true, true]);
  const [focusedSlot, setFocusedSlot] = useState<number | null>(null);
  const [highlightIdx, setHighlightIdx] = useState<number>(0);

  // Offer configuration & persisted per-champion match history (no-duplicate rule)
  const [rarity, setRarity] = useState<RarityFilter>("auto");
  const [commandLineHeadliner, setCommandLineHeadliner] = useState(false);
  const [contextOpen, setContextOpen] = useState(false);
  const [ctxLevel, setCtxLevel] = useState<number | null>(null);
  const [ctxBuild, setCtxBuild] = useState<string>("");
  const [ctxThreats, setCtxThreats] = useState<{
    tanks: boolean;
    poke: boolean;
    dive: boolean;
    healers: boolean;
  }>({ tanks: false, poke: false, dive: false, healers: false });
  const [historyByChamp, setHistoryByChamp] = useState<Record<string, MatchHistoryStore>>(() => ({
    [championName.toLowerCase()]: loadMatchHistory(championName),
  }));

  const champHistoryKey = championName.toLowerCase();
  const currentHistory = useMemo(
    () => historyByChamp[champHistoryKey] ?? loadMatchHistory(championName),
    [historyByChamp, champHistoryKey, championName]
  );
  const pickedAugments = currentHistory.picked;
  const seenAugments = currentHistory.seen;

  const updateCurrentHistory = useCallback(
    (updater: (prev: MatchHistoryStore) => MatchHistoryStore) => {
      setHistoryByChamp((prevMap) => {
        const base = prevMap[champHistoryKey] ?? loadMatchHistory(championName);
        const next = updater(base);
        saveMatchHistory(championName, next);
        return { ...prevMap, [champHistoryKey]: next };
      });
    },
    [champHistoryKey, championName]
  );

  // Live deterministic non-LLM evaluation result
  const [rawEvaluation, setRawEvaluation] = useState<MayhemAugmentEvaluation | null>(null);
  const [evaluating, setEvaluating] = useState(false);

  // Full OP.GG Tier List filters
  const [listSearch, setListSearch] = useState("");
  const deferredListSearch = useDeferredValue(listSearch);
  const [listRarity, setListRarity] = useState<ListRarityFilter>("all");
  const [listGrade, setListGrade] = useState<ListGradeFilter>("all");
  const [showAllTierRows, setShowAllTierRows] = useState(false);

  const champPopoverRef = useRef<HTMLDivElement | null>(null);
  const slotInputRefs = useRef<(HTMLInputElement | null)[]>([null, null, null]);
  const catalogReqRef = useRef(0);
  const evalReqRef = useRef(0);
  const evalCacheRef = useRef<Map<string, MayhemAugmentEvaluation>>(new Map());

  // Guard against displaying Champion A's catalog while Champion B is loading
  const activeCatalog = useMemo(
    () =>
      catalog && catalog.champion_name.toLowerCase() === championName.toLowerCase()
        ? catalog
        : null,
    [catalog, championName]
  );

  const loadCatalog = useCallback(
    async (champ: string, forceRefresh = false) => {
      if (forceRefresh) {
        evalCacheRef.current.clear();
      }
      const reqId = ++catalogReqRef.current;
      setLoadingCatalog(true);
      try {
        const res = await api.getMayhemAugments(champ, "all", forceRefresh);
        if (reqId !== catalogReqRef.current) return;
        setCatalog(res);
      } catch (err) {
        if (reqId !== catalogReqRef.current) return;
        onToast(
          err instanceof Error ? err.message : `Could not load OP.GG augments for ${champ}`,
          "warn"
        );
      } finally {
        if (reqId === catalogReqRef.current) {
          setLoadingCatalog(false);
        }
      }
    },
    [onToast]
  );

  // Fetch full live OP.GG augment catalog whenever champion changes
  useEffect(() => {
    if (!championName) return;
    const timer = window.setTimeout(() => {
      void loadCatalog(championName, false);
    }, 0);
    return () => window.clearTimeout(timer);
  }, [championName, loadCatalog]);

  // Close champion selector popover cleanly on outside click or Escape
  useEffect(() => {
    if (!champSearchOpen) return;
    const handleMouseDown = (e: MouseEvent) => {
      if (champPopoverRef.current && !champPopoverRef.current.contains(e.target as Node)) {
        setChampSearchOpen(false);
      }
    };
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") setChampSearchOpen(false);
    };
    document.addEventListener("mousedown", handleMouseDown);
    document.addEventListener("keydown", handleKeyDown);
    return () => {
      document.removeEventListener("mousedown", handleMouseDown);
      document.removeEventListener("keydown", handleKeyDown);
    };
  }, [champSearchOpen]);

  // All already-seen augments (picked + skipped/rerolled) for exact no-duplicate pool math
  const combinedSeen = useMemo(() => {
    const set = new Set<string>();
    for (const item of [...pickedAugments, ...seenAugments]) {
      const clean = item.trim();
      if (clean) set.add(clean);
    }
    return Array.from(set);
  }, [pickedAugments, seenAugments]);

  const activeOffered = useMemo(
    () => slotQueries.map((q) => q.trim()).filter(Boolean),
    [slotQueries]
  );

  const evaluation =
    activeOffered.length > 0 &&
    rawEvaluation &&
    rawEvaluation.champion_name.toLowerCase() === championName.toLowerCase()
      ? rawEvaluation
      : null;

  // Auto-evaluate instantly via deterministic non-LLM math endpoint whenever slots, live context, or flags change.
  const sameLiveChampion = Boolean(
    liveGame?.in_game &&
      liveGame.champion_name &&
      liveGame.champion_name.toLowerCase() === championName.toLowerCase()
  );
  const liveLevelForEval = sameLiveChampion ? liveGame?.level ?? 0 : 0;
  const liveTimeForEval = sameLiveChampion ? Math.floor((liveGame?.game_time_seconds ?? 0) / 30) * 30 : 0;
  const liveItemsKey = sameLiveChampion ? (liveGame?.items ?? []).join(",") : "";
  const liveBuildArch = sameLiveChampion ? liveGame?.build_archetype || "" : "";
  const liveEnemiesKey = sameLiveChampion ? (liveGame?.enemy_champions ?? []).join(",") : "";

  const lastOcrSigRef = useRef<string>("");
  const lastOcrScanAtRef = useRef<number>(0);
  const localSubmittedOfferKeysRef = useRef<Set<string>>(new Set());
  const lastSyncedCacheKeyRef = useRef<string>("");
  const overlayStateRef = useRef<MayhemOverlayState | null | undefined>(overlayState);
  const liveGameRef = useRef<LiveGameState | null>(liveGame);
  useEffect(() => {
    liveGameRef.current = liveGame;
  }, [liveGame]);
  useEffect(() => {
    overlayStateRef.current = overlayState;
  }, [overlayState]);

  const makeOfferKey = useCallback((champ: string, offered: readonly string[]) => {
    const normalized = [0, 1, 2].map((i) => (offered[i] || "").trim().toLowerCase()).join("|");
    return `${champ.trim().toLowerCase()}|${normalized}`;
  }, []);

  const recordLocalOfferKey = useCallback(
    (champ: string, offered: readonly string[]) => {
      const key = makeOfferKey(champ, offered);
      const set = localSubmittedOfferKeysRef.current;
      if (set.has(key)) set.delete(key);
      else if (set.size >= 24) {
        const oldest = set.values().next().value;
        if (oldest !== undefined) set.delete(oldest);
      }
      set.add(key);
    },
    [makeOfferKey]
  );

  useEffect(() => {
    if (!overlayState) return;
    const isOcr = overlayState.source === "auto_ocr" && overlayState.offered.some((s) => s.trim());
    if (!isOcr) return;
    const scanAt = typeof overlayState.last_ocr_scan_at === "number" ? overlayState.last_ocr_scan_at : 0;
    const hasNewScanTimestamp = scanAt > 0 && scanAt > lastOcrScanAtRef.current;
    const offerKey = makeOfferKey(overlayState.champion_name, overlayState.offered);
    const sig = `${offerKey}|${scanAt}`;
    // Ignore stale echoed overlayState updates (e.g. from refresh_slot or manual evaluate round-trips)
    if (sig === lastOcrSigRef.current) return;
    if (!hasNewScanTimestamp && localSubmittedOfferKeysRef.current.has(offerKey)) return;
    lastOcrSigRef.current = sig;
    if (scanAt > 0) {
      lastOcrScanAtRef.current = scanAt;
    }
    const t = window.setTimeout(() => {
      const nextSlots: [string, string, string] = [
        overlayState.offered[0] || "",
        overlayState.offered[1] || "",
        overlayState.offered[2] || "",
      ];
      setSlotQueries(nextSlots);
      setSlotRefreshes([
        Boolean(overlayState.refreshes_available?.[0] ?? true),
        Boolean(overlayState.refreshes_available?.[1] ?? true),
        Boolean(overlayState.refreshes_available?.[2] ?? true),
      ]);
      if (
        overlayState.rarity === "silver" ||
        overlayState.rarity === "gold" ||
        overlayState.rarity === "prismatic" ||
        overlayState.rarity === "auto"
      ) {
        setRarity(overlayState.rarity);
      }
      if (overlayState.evaluation) {
        setRawEvaluation(overlayState.evaluation);
      }
    }, 0);
    return () => window.clearTimeout(t);
  }, [overlayState, makeOfferKey]);

  // Reflect augments picked inside the standalone HUD overlay back into local history
  useEffect(() => {
    if (!overlayState || overlayState.picked_augments.length === 0) return;
    if (
      overlayState.champion_name &&
      overlayState.champion_name.toLowerCase() !== championName.toLowerCase()
    ) {
      return;
    }
    const missing = overlayState.picked_augments.filter(
      (p) => !pickedAugments.some((localP) => localP.toLowerCase() === p.toLowerCase())
    );
    if (missing.length === 0) return;
    const t = window.setTimeout(() => {
      updateCurrentHistory((prev) => {
        const nextPicked = [...prev.picked];
        for (const p of missing) {
          if (!nextPicked.some((x) => x.toLowerCase() === p.toLowerCase())) {
            nextPicked.push(p);
          }
        }
        return { ...prev, picked: nextPicked.slice(0, 4) };
      });
    }, 0);
    return () => window.clearTimeout(t);
  }, [overlayState, championName, pickedAugments, updateCurrentHistory]);

  useEffect(() => {
    if (!championName || activeOffered.length === 0) {
      return;
    }
    const effLevel = ctxLevel ?? (sameLiveChampion ? liveLevelForEval || null : null);
    const effBuild = ctxBuild || liveBuildArch;
    const effTanks = ctxThreats.tanks ? 2 : null;
    const effPoke = ctxThreats.poke ? 3 : null;
    const effDive = ctxThreats.dive ? 2 : null;
    const effHealers = ctxThreats.healers ? 2 : null;

    const cacheKey = JSON.stringify([
      championName.toLowerCase(),
      slotQueries,
      rarity,
      slotRefreshes,
      combinedSeen,
      pickedAugments,
      commandLineHeadliner,
      effLevel,
      liveTimeForEval,
      liveItemsKey,
      effBuild,
      liveEnemiesKey,
      effTanks,
      effPoke,
      effDive,
      effHealers,
    ]);

    const curOverlay = overlayStateRef.current;
    const hasManualCtxOverride =
      ctxLevel !== null ||
      Boolean(ctxBuild) ||
      ctxThreats.tanks ||
      ctxThreats.poke ||
      ctxThreats.dive ||
      ctxThreats.healers;
    const overlaySeenSet = new Set(
      [...(curOverlay?.picked_augments || []), ...(curOverlay?.already_seen || [])].map((s) =>
        s.trim().toLowerCase()
      )
    );
    const overlayMatchesCurrentOffer = Boolean(
      curOverlay &&
        curOverlay.evaluation &&
        !hasManualCtxOverride &&
        curOverlay.champion_name.toLowerCase() === championName.toLowerCase() &&
        curOverlay.rarity === rarity &&
        curOverlay.command_line_headliner === commandLineHeadliner &&
        [0, 1, 2].every(
          (i) =>
            (curOverlay.offered[i] || "").trim().toLowerCase() ===
              slotQueries[i].trim().toLowerCase() &&
            Boolean(curOverlay.refreshes_available?.[i] ?? true) === slotRefreshes[i]
        ) &&
        combinedSeen.every((s) => overlaySeenSet.has(s.toLowerCase())) &&
        overlaySeenSet.size === combinedSeen.length
    );

    const buildEvalPayload = () => {
      const curLive = liveGameRef.current;
      return {
        champion_name: championName,
        offered: [...slotQueries],
        rarity,
        refreshes_available: [...slotRefreshes],
        already_seen: combinedSeen,
        command_line_headliner: commandLineHeadliner,
        picked_augments: pickedAugments,
        player_level: effLevel,
        game_time_seconds: sameLiveChampion ? curLive?.game_time_seconds ?? null : null,
        items: sameLiveChampion ? curLive?.items ?? [] : [],
        build_archetype: effBuild,
        enemy_champions: sameLiveChampion ? curLive?.enemy_champions ?? [] : [],
        enemy_tank_count: effTanks,
        enemy_ranged_count: effPoke,
        enemy_assassin_dive_count: effDive,
        enemy_healer_count: effHealers,
      };
    };

    const cachedHit = evalCacheRef.current.get(cacheKey);
    if (cachedHit) {
      evalReqRef.current += 1;
      setRawEvaluation(cachedHit);
      setEvaluating(false);
      if (lastSyncedCacheKeyRef.current === cacheKey || overlayMatchesCurrentOffer) {
        lastSyncedCacheKeyRef.current = cacheKey;
        return;
      }
      // Keep the backend HUD overlay synchronized on cache hits without triggering OCR echo
      const syncReqId = evalReqRef.current;
      const syncTimer = window.setTimeout(async () => {
        try {
          recordLocalOfferKey(championName, slotQueries);
          const res = await api.evaluateMayhemAugments(buildEvalPayload());
          if (syncReqId !== evalReqRef.current) return;
          lastSyncedCacheKeyRef.current = cacheKey;
          evalCacheRef.current.set(cacheKey, res);
          setRawEvaluation(res);
        } catch {
          // Keep instant cached result on transient HUD sync failure
        }
      }, 60);
      return () => window.clearTimeout(syncTimer);
    }

    if (overlayMatchesCurrentOffer && curOverlay?.evaluation) {
      evalReqRef.current += 1;
      evalCacheRef.current.set(cacheKey, curOverlay.evaluation);
      lastSyncedCacheKeyRef.current = cacheKey;
      setRawEvaluation(curOverlay.evaluation);
      setEvaluating(false);
      return;
    }

    const reqId = ++evalReqRef.current;
    const timer = window.setTimeout(async () => {
      setEvaluating(true);
      try {
        recordLocalOfferKey(championName, slotQueries);
        const res = await api.evaluateMayhemAugments(buildEvalPayload());
        if (reqId !== evalReqRef.current) return;
        const map = evalCacheRef.current;
        if (map.size >= 32) {
          const oldestKey = map.keys().next().value;
          if (oldestKey !== undefined) map.delete(oldestKey);
        }
        map.set(cacheKey, res);
        lastSyncedCacheKeyRef.current = cacheKey;
        setRawEvaluation(res);
      } catch {
        // Keep previous evaluation on transient error
      } finally {
        if (reqId === evalReqRef.current) {
          setEvaluating(false);
        }
      }
    }, 45);

    return () => window.clearTimeout(timer);
  }, [
    championName,
    activeOffered.length,
    slotQueries,
    slotRefreshes,
    rarity,
    combinedSeen,
    pickedAugments,
    commandLineHeadliner,
    sameLiveChampion,
    liveLevelForEval,
    liveTimeForEval,
    liveItemsKey,
    liveBuildArch,
    liveEnemiesKey,
    ctxLevel,
    ctxBuild,
    ctxThreats,
    recordLocalOfferKey,
  ]);

  const handleClearSlots = useCallback(() => {
    lastSyncedCacheKeyRef.current = "";
    localSubmittedOfferKeysRef.current.clear();
    setSlotQueries(["", "", ""]);
    setSlotRefreshes([true, true, true]);
    setRawEvaluation(null);
    void api.overlayAction({ action: "clear_offer" }).then((st) => onOverlayStateChange?.(st)).catch(() => {});
  }, [onOverlayStateChange]);

  // Fast In-Game Hotkeys: 1/2/3 jump straight into Slot 1/2/3, C clears slots
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape" && champSearchOpen) {
        setChampSearchOpen(false);
        return;
      }
      if (champSearchOpen || document.querySelector(".backdrop")) return;
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      if (e.key === "1" || e.key === "2" || e.key === "3") {
        e.preventDefault();
        const idx = Number(e.key) - 1;
        slotInputRefs.current[idx]?.focus();
        slotInputRefs.current[idx]?.select();
      } else if ((e.key === "c" || e.key === "C") && activeOffered.length > 0) {
        e.preventDefault();
        handleClearSlots();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [activeOffered.length, champSearchOpen, handleClearSlots]);

  const handleSyncLiveGame = useCallback(async () => {
    setSyncingLive(true);
    try {
      const res = await api.getMayhemLiveGame();
      onLiveGameUpdate(res.live_game);
      if (res.live_game.in_game && res.live_game.champion_name) {
        setManualSel({ champ: "", liveKey: res.live_game.champion_name.toLowerCase() });
        onToast(
          `Synced live game: ${res.live_game.champion_name} (Lvl ${res.live_game.level})`,
          "success"
        );
      } else {
        onToast(
          "No active League match on port 2999 right now — manual champion mode ready.",
          "info"
        );
      }
    } catch (err) {
      onToast(err instanceof Error ? err.message : "Could not probe live match.", "warn");
    } finally {
      setSyncingLive(false);
    }
  }, [onLiveGameUpdate, onToast]);

  const handleSelectChampion = useCallback(
    (name: string) => {
      lastSyncedCacheKeyRef.current = "";
      lastOcrSigRef.current = "";
      localSubmittedOfferKeysRef.current.clear();
      setManualSel({ champ: name, liveKey: liveChampKey });
      setChampSearchOpen(false);
      setChampQuery("");
      setSlotQueries(["", "", ""]);
      setSlotRefreshes([true, true, true]);
      setRawEvaluation(null);
      setShowAllTierRows(false);
    },
    [liveChampKey]
  );

  const handleSlotChange = useCallback((slotIdx: number, val: string) => {
    setSlotQueries((prev) => {
      const next: [string, string, string] = [...prev];
      next[slotIdx] = val;
      return next;
    });
    setHighlightIdx(0);
  }, []);

  const handlePickSuggestion = useCallback((slotIdx: number, aug: MayhemCatalogAugment) => {
    setSlotQueries((prev) => {
      const next: [string, string, string] = [...prev];
      next[slotIdx] = aug.name;
      return next;
    });
    setFocusedSlot(null);
    // Auto-advance focus to next empty slot for super fast in-game entry
    window.setTimeout(() => {
      const nextEmpty = [0, 1, 2].find(
        (i) => i !== slotIdx && i > slotIdx && !slotInputRefs.current[i]?.value.trim()
      );
      if (nextEmpty !== undefined) {
        slotInputRefs.current[nextEmpty]?.focus();
      }
    }, 20);
  }, []);

  const handleToggleSlotRefresh = useCallback((slotIdx: number) => {
    setSlotRefreshes((prev) => {
      const next: [boolean, boolean, boolean] = [...prev];
      next[slotIdx] = !next[slotIdx];
      return next;
    });
  }, []);

  const handleSlotRerolledInGame = useCallback(
    (slotIdx: number) => {
      const oldName = slotQueries[slotIdx].trim();
      lastSyncedCacheKeyRef.current = "";
      recordLocalOfferKey(championName, slotQueries);
      if (oldName) {
        updateCurrentHistory((prev) => ({
          ...prev,
          seen: prev.seen.includes(oldName) ? prev.seen : [...prev.seen, oldName],
        }));
      }
      setSlotRefreshes((prev) => {
        const next: [boolean, boolean, boolean] = [...prev];
        next[slotIdx] = false;
        return next;
      });
      setSlotQueries((prev) => {
        const next: [string, string, string] = [...prev];
        next[slotIdx] = "";
        return next;
      });
      void api
        .overlayAction({ action: "refresh_slot", slot_index: slotIdx })
        .then((st) => onOverlayStateChange?.(st))
        .catch(() => {});
      window.setTimeout(() => {
        slotInputRefs.current[slotIdx]?.focus();
      }, 20);
      if (oldName) {
        onToast(`Marked "${oldName}" seen & Slot ${slotIdx + 1} refresh used — enter new card`, "info");
      }
    },
    [championName, slotQueries, recordLocalOfferKey, updateCurrentHistory, onOverlayStateChange, onToast]
  );

  const handleCommitPicked = useCallback(
    (pickedName: string) => {
      const cleanPicked = pickedName.trim();
      if (!cleanPicked) return;
      lastSyncedCacheKeyRef.current = "";
      localSubmittedOfferKeysRef.current.clear();
      const others = slotQueries
        .map((q) => q.trim())
        .filter((q) => q && q.toLowerCase() !== cleanPicked.toLowerCase());
      const matchedSlotIdx = slotQueries.findIndex(
        (q) => q.trim().toLowerCase() === cleanPicked.toLowerCase()
      );
      updateCurrentHistory((prev) => {
        const nextPicked = prev.picked.includes(cleanPicked)
          ? prev.picked
          : [...prev.picked, cleanPicked];
        const nextSeen = new Set(prev.seen);
        others.forEach((o) => nextSeen.add(o));
        return { picked: nextPicked, seen: Array.from(nextSeen) };
      });
      setSlotQueries(["", "", ""]);
      setSlotRefreshes([true, true, true]);
      setRawEvaluation(null);
      void api
        .overlayAction({
          action: "pick_slot",
          slot_index: matchedSlotIdx >= 0 ? matchedSlotIdx : null,
          augment_name: cleanPicked,
          champion_name: championName,
        })
        .then((st) => onOverlayStateChange?.(st))
        .catch(() => {});
      onToast(`Locked in "${cleanPicked}" — slots reset for your next augment level!`, "success");
    },
    [slotQueries, championName, updateCurrentHistory, onOverlayStateChange, onToast]
  );

  const handleAddFromTierList = useCallback((aug: MayhemCatalogAugment) => {
    setSlotQueries((prev) => {
      if (prev.some((q) => q.trim().toLowerCase() === aug.name.toLowerCase())) {
        return prev;
      }
      const next: [string, string, string] = [...prev];
      const emptyIdx = next.findIndex((q) => !q.trim());
      if (emptyIdx !== -1) {
        next[emptyIdx] = aug.name;
      } else {
        next[2] = aug.name;
      }
      return next;
    });
  }, []);

  const handleResetMatch = useCallback(() => {
    lastSyncedCacheKeyRef.current = "";
    lastOcrSigRef.current = "";
    localSubmittedOfferKeysRef.current.clear();
    updateCurrentHistory(() => ({ picked: [], seen: [] }));
    setSlotQueries(["", "", ""]);
    setSlotRefreshes([true, true, true]);
    setRawEvaluation(null);
    void api
      .overlayAction({ action: "reset_match" })
      .then((st) => onOverlayStateChange?.(st))
      .catch(() => {});
    onToast("Cleared match seen/picked history.", "info");
  }, [updateCurrentHistory, onOverlayStateChange, onToast]);

  const handleDealRandomOffer = useCallback(() => {
    if (!activeCatalog || activeCatalog.augments.length === 0) {
      onToast("Loading augment catalog — try again in a moment.", "info");
      return;
    }
    const seenLower = new Set(combinedSeen.map((s) => s.toLowerCase()));
    const available = activeCatalog.augments.filter((a) => !seenLower.has(a.name.toLowerCase()));

    let targetRarity: string = rarity;
    if (targetRarity === "auto") {
      const viableRarities = (["silver", "gold", "prismatic"] as const).filter(
        (r) => available.filter((a) => a.rarity === r).length >= 3
      );
      if (viableRarities.length > 0) {
        targetRarity = viableRarities[Math.floor(Math.random() * viableRarities.length)];
      } else {
        targetRarity = "all";
      }
    }

    let pool =
      targetRarity !== "all"
        ? available.filter((a) => a.rarity === targetRarity)
        : available;
    if (pool.length < 3) {
      pool = available.length >= 3 ? available : activeCatalog.augments;
    }
    const shuffled = [...pool];
    for (let i = shuffled.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [shuffled[i], shuffled[j]] = [shuffled[j], shuffled[i]];
    }
    const dealt = shuffled.slice(0, 3);
    if (dealt.length === 0) return;

    setSlotQueries([dealt[0]?.name || "", dealt[1]?.name || "", dealt[2]?.name || ""]);
    setSlotRefreshes([true, true, true]);
    setFocusedSlot(null);
    const label =
      targetRarity !== "all"
        ? `${targetRarity[0].toUpperCase()}${targetRarity.slice(1)} `
        : "";
    onToast(`Dealt 3 random ${label}augments for ${championName} — check your verdict!`, "info");
  }, [activeCatalog, combinedSeen, rarity, championName, onToast]);

  const handlePreviewPopupHud = useCallback(() => {
    window.open(
      "/?mode=overlay",
      "draftsage_augment_hud",
      "width=860,height=320,menubar=no,toolbar=no,location=no,status=no"
    );
  }, []);

  const handleToggleHudOverlay = useCallback(async () => {
    setTogglingOverlay(true);
    try {
      const next = await api.toggleOverlay();
      onOverlayStateChange?.(next);
      if (next.visible && !next.native_overlay_supported) {
        handlePreviewPopupHud();
      }
      onToast(
        next.visible
          ? next.native_overlay_supported
            ? "In-Game Augment HUD visible (always on top)"
            : "Opened floating Augment HUD popup window"
          : "In-Game Augment HUD hidden",
        "info"
      );
    } catch (err) {
      onToast(err instanceof Error ? err.message : "Could not toggle HUD overlay.", "warn");
    } finally {
      setTogglingOverlay(false);
    }
  }, [onOverlayStateChange, handlePreviewPopupHud, onToast]);

  const handleScanOverlayScreen = useCallback(async () => {
    setScanningOverlay(true);
    try {
      const next = await api.scanOverlayScreen();
      if (next.source === "auto_ocr" && next.offered.some((s) => s.trim())) {
        // Explicit user scan always applies detected cards even if previously seen/submitted
        lastOcrSigRef.current = "";
        localSubmittedOfferKeysRef.current.clear();
        lastSyncedCacheKeyRef.current = "";
      }
      onOverlayStateChange?.(next);
      if (next.source === "auto_ocr" && next.offered.some((s) => s.trim())) {
        onToast(
          `Detected ${next.offered.filter((s) => s.trim()).length} augment cards (${Math.round(
            next.detection_confidence * 100
          )}% conf · ${next.last_scan_latency_ms}ms)`,
          "success"
        );
      } else if (next.last_scan_error) {
        onToast(`OCR scan issue: ${next.last_scan_error}`, "warn");
      } else if (next.ocr_backend === "unavailable") {
        onToast(
          "OS screen OCR is available on Windows desktop / macOS — type slots below or use Live Client mode.",
          "info"
        );
      } else {
        onToast(
          "No augment selection cards detected on primary monitor yet.",
          "info"
        );
      }
    } catch (err) {
      onToast(err instanceof Error ? err.message : "Screen scan failed.", "warn");
    } finally {
      setScanningOverlay(false);
    }
  }, [onOverlayStateChange, onToast]);

  // Direct 0..2 screen slot map (sparse-slot safe!)
  const evalBySlot = useMemo(() => {
    const map = new Map<number, EvaluatedAugmentOption>();
    if (!evaluation) return map;
    for (const opt of evaluation.ranked_options) {
      map.set(opt.slot_index, opt);
    }
    return map;
  }, [evaluation]);

  // Infer sibling slot rarity in Auto mode so Slot 2 & 3 autocomplete prioritizes the same rarity!
  const inferredSiblingRarity = useMemo(() => {
    if (rarity !== "auto" || !activeCatalog) return "";
    for (let i = 0; i < 3; i++) {
      if (i === focusedSlot) continue;
      const q = slotQueries[i].trim().toLowerCase();
      if (!q) continue;
      const hit = activeCatalog.augments.find((a) => a.name.toLowerCase() === q);
      if (hit && ["silver", "gold", "prismatic"].includes(hit.rarity)) {
        return hit.rarity;
      }
    }
    return "";
  }, [rarity, activeCatalog, slotQueries, focusedSlot]);

  // Autocomplete candidates for the currently focused slot
  const slotSuggestions = useMemo(() => {
    if (focusedSlot === null || !activeCatalog) return [];
    const q = slotQueries[focusedSlot].trim().toLowerCase();
    const otherSlots = new Set(
      slotQueries
        .filter((_, idx) => idx !== focusedSlot)
        .map((s) => s.trim().toLowerCase())
        .filter(Boolean)
    );
    const seenLower = new Set(combinedSeen.map((s) => s.toLowerCase()));

    const pool = activeCatalog.augments.filter((a) => {
      if (rarity !== "auto" && a.rarity !== rarity) return false;
      if (otherSlots.has(a.name.toLowerCase())) return false;
      if (seenLower.has(a.name.toLowerCase())) return false;
      if (!q) return true;
      return (
        a.name.toLowerCase().includes(q) ||
        a.key.toLowerCase().includes(q) ||
        a.description.toLowerCase().includes(q)
      );
    });
    pool.sort((a, b) => {
      // Prioritize same rarity as sibling slots when Offer Rarity is Auto
      if (inferredSiblingRarity) {
        const ar = a.rarity === inferredSiblingRarity ? 0 : 1;
        const br = b.rarity === inferredSiblingRarity ? 0 : 1;
        if (ar !== br) return ar - br;
      }
      if (q) {
        const ap = a.name.toLowerCase().startsWith(q) ? 0 : 1;
        const bp = b.name.toLowerCase().startsWith(q) ? 0 : 1;
        if (ap !== bp) return ap - bp;
      }
      return a.tier - b.tier || b.strength_score - a.strength_score;
    });
    return pool.slice(0, 8);
  }, [focusedSlot, activeCatalog, slotQueries, rarity, combinedSeen, inferredSiblingRarity]);

  const clampedHighlightIdx =
    slotSuggestions.length > 0 ? Math.min(highlightIdx, slotSuggestions.length - 1) : 0;

  const indexedAugments = useMemo(() => {
    if (!activeCatalog) return [];
    return activeCatalog.augments.map((a) => ({
      item: a,
      nameLow: a.name.toLowerCase(),
      descLow: a.description.toLowerCase(),
    }));
  }, [activeCatalog]);

  // Filtered full OP.GG tier list
  const filteredTierList = useMemo(() => {
    const q = deferredListSearch.trim().toLowerCase();
    return indexedAugments
      .filter(({ item: a, nameLow, descLow }) => {
        if (listRarity !== "all" && a.rarity !== listRarity) return false;
        if (listGrade === "S+" && a.grade !== "S+") return false;
        if (listGrade === "S" && a.grade !== "S") return false;
        if (listGrade === "A" && a.grade !== "A") return false;
        if (listGrade === "low" && !["B", "C", "D"].includes(a.grade)) return false;
        if (q && !nameLow.includes(q) && !descLow.includes(q)) {
          return false;
        }
        return true;
      })
      .map((entry) => entry.item);
  }, [indexedAugments, deferredListSearch, listRarity, listGrade]);

  const visibleTierList = showAllTierRows ? filteredTierList : filteredTierList.slice(0, 60);
  const slotQuerySet = useMemo(
    () => new Set(slotQueries.map((q) => q.trim().toLowerCase()).filter(Boolean)),
    [slotQueries]
  );
  const combinedSeenSet = useMemo(
    () => new Set(combinedSeen.map((s) => s.toLowerCase())),
    [combinedSeen]
  );

  const indexedChampions = useMemo(
    () =>
      championCatalog.map((c) => ({
        item: c,
        nameLow: c.name.toLowerCase(),
        keyLow: c.key.toLowerCase(),
      })),
    [championCatalog]
  );

  const filteredChampions = useMemo(() => {
    const q = deferredChampQuery.trim().toLowerCase();
    if (!q) return championCatalog.slice(0, 24);
    return indexedChampions
      .filter((entry) => entry.nameLow.includes(q) || entry.keyLow.includes(q))
      .slice(0, 24)
      .map((entry) => entry.item);
  }, [championCatalog, indexedChampions, deferredChampQuery]);

  const currentChampionObj = useMemo(
    () =>
      championCatalog.find((c) => c.name.toLowerCase() === championName.toLowerCase()) || null,
    [championCatalog, championName]
  );

  const verdictToneClass = useMemo(() => {
    if (!evaluation) return "";
    switch (evaluation.verdict) {
      case "LOCK_IN":
        return "mayhem-verdict--lock";
      case "KEEP_OR_FREE_ROLL":
        return "mayhem-verdict--freeroll";
      case "REFRESH_WEAK_SLOTS":
        return "mayhem-verdict--partial";
      case "REFRESH_ALL":
        return "mayhem-verdict--refresh";
      default:
        return "mayhem-verdict--neutral";
    }
  }, [evaluation]);

  const liveLevel = liveGame?.in_game ? liveGame.level : 0;

  return (
    <section
      id="mayhem-ingame-workspace"
      className="mayhem-workspace"
      aria-label="ARAM Mayhem In-Game Augment Advisor"
    >
      {/* Top Champion + Live Match Bar */}
      <div className="panel mayhem-top-bar">
        <div className="mayhem-champ-cluster">
          <ChampionPortrait
            name={championName}
            iconUrl={activeCatalog?.icon_url || currentChampionObj?.icon_url || ""}
            size="lg"
          />
          <div className="mayhem-champ-meta">
            <div className="mayhem-eyebrow-row">
              <span className="mode-badge mode-badge--mayhem">ARAM: MAYHEM · IN-GAME AUGMENTS</span>
              <span className="meta-pill meta-pill--emerald">
                <Zap size={11} /> Zero-LLM · Instant OP.GG Math
              </span>
              <span className="meta-pill">
                {activeCatalog
                  ? `${formatDataSource(activeCatalog.data_source)} (${activeCatalog.total_count} Augments)`
                  : "Loading Live OP.GG..."}
              </span>
            </div>

            <div className="mayhem-champ-picker-row">
              <div className="mayhem-champ-dropdown-wrap" ref={champPopoverRef}>
                <button
                  id="mayhem-champion-selector-btn"
                  type="button"
                  className="mayhem-champ-select-btn"
                  onClick={() => setChampSearchOpen((o) => !o)}
                  aria-expanded={champSearchOpen}
                  title="Switch champion for live OP.GG augment rankings"
                >
                  <span className="mayhem-champ-name">{championName}</span>
                  <span className="mayhem-champ-switch-hint">Change Champion ▾</span>
                </button>
                {champSearchOpen && (
                  <div className="mayhem-champ-popover" role="dialog" aria-label="Choose Champion">
                    <div className="mayhem-popover-search">
                      <Search size={13} />
                      <input
                        id="mayhem-champion-search"
                        type="text"
                        value={champQuery}
                        onChange={(e) => setChampQuery(e.target.value)}
                        onKeyDown={(e) => {
                          if (e.key === "Enter") {
                            const q = e.currentTarget.value.trim().toLowerCase();
                            const firstMatch = !q
                              ? championCatalog[0]
                              : indexedChampions.find(
                                  (entry) => entry.nameLow.includes(q) || entry.keyLow.includes(q)
                                )?.item;
                            if (firstMatch) {
                              e.preventDefault();
                              handleSelectChampion(firstMatch.name);
                            }
                          } else if (e.key === "Escape") {
                            setChampSearchOpen(false);
                          }
                        }}
                        placeholder="Search any champion (Enter to pick)..."
                        autoFocus
                      />
                    </div>
                    <div className="mayhem-popover-grid">
                      {filteredChampions.map((c) => (
                        <button
                          key={c.champion_id}
                          type="button"
                          className={`mayhem-champ-option ${
                            c.name.toLowerCase() === championName.toLowerCase()
                              ? "mayhem-champ-option--active"
                              : ""
                          }`}
                          onClick={() => handleSelectChampion(c.name)}
                        >
                          <ChampionPortrait name={c.name} iconUrl={c.icon_url} size="sm" />
                          <span>{c.name}</span>
                        </button>
                      ))}
                    </div>
                  </div>
                )}
              </div>

              {/* Augment Milestone Pips (Levels 3 / 7 / 11 / 15) */}
              <div className="mayhem-milestones" title="ARAM: Mayhem augment unlock levels">
                {[3, 7, 11, 15].map((lvl, idx) => {
                  const unlocked = liveLevel >= lvl || pickedAugments.length > idx;
                  return (
                    <span
                      key={lvl}
                      className={`mayhem-milestone-pip ${
                        unlocked ? "mayhem-milestone-pip--done" : ""
                      }`}
                    >
                      Lvl {lvl}
                    </span>
                  );
                })}
              </div>
            </div>
          </div>
        </div>

        <div className="mayhem-live-controls">
          <div
            id="mayhem-live-status-pill"
            className={`mayhem-live-pill ${liveGame?.in_game ? "mayhem-live-pill--active" : ""}`}
          >
            <Radio size={13} />
            {liveGame?.in_game ? (
              <span>
                Live · Lvl {liveGame.level} · {formatGameClock(liveGame.game_time_seconds)}
                {liveGame.can_select_augment_now ? " · Ready to Pick!" : ""}
              </span>
            ) : (
              <span>Live Client API Standby (Port 2999)</span>
            )}
          </div>
          <div className="mayhem-live-btns">
            <button
              id="mayhem-sync-live-btn"
              type="button"
              className="btn btn--ghost"
              onClick={handleSyncLiveGame}
              disabled={syncingLive}
              title="Read-only check of official Riot Live Client Data API (127.0.0.1:2999)"
            >
              <RefreshCw size={13} className={syncingLive ? "spin" : ""} />
              {syncingLive ? "Checking..." : "Sync Live Game"}
            </button>
            <button
              id="mayhem-refresh-opgg-btn"
              type="button"
              className="btn btn--ghost"
              onClick={() => void loadCatalog(championName, true)}
              disabled={loadingCatalog}
              title="Force fresh pull from live OP.GG ARAM: Mayhem stats"
            >
              <Sparkles size={13} />
              {loadingCatalog ? "Loading..." : "Refresh OP.GG"}
            </button>
          </div>
        </div>
      </div>

      {/* Embedded In-Game Overlay HUD Control Bar */}
      <div id="mayhem-overlay-control-bar" className="panel mayhem-overlay-bar">
        <div className="mayhem-overlay-bar-left">
          <div className="mayhem-overlay-badges">
            <span
              className={`meta-pill ${
                overlayState?.visible ? "meta-pill--emerald" : ""
              }`}
            >
              {overlayState?.visible ? <Eye size={11} /> : <EyeOff size={11} />}
              {overlayState?.native_overlay_supported
                ? overlayState.visible
                  ? "Native In-Game HUD · Visible"
                  : "Native In-Game HUD · Standby"
                : overlayState?.visible
                ? "Floating HUD Window · Open"
                : "In-Game HUD · Standby"}
            </span>
            <span className="meta-pill">
              <Scan size={11} />
              {overlayState?.ocr_backend === "windows_winrt_ocr"
                ? `WinRT Screen OCR${overlayConfig?.auto_scan_ocr !== false ? " (Auto)" : ""}`
                : overlayState?.ocr_backend === "macos_vision_ocr"
                ? "Apple Vision OCR (Auto)"
                : "Manual / Live Client Mode"}
            </span>
            {sameLiveChampion && liveGame?.build_archetype && (
              <span className="meta-pill meta-pill--gold">
                Build: {liveGame.build_archetype.replace("_", " ").toUpperCase()}
              </span>
            )}
            {sameLiveChampion && (liveGame?.enemy_champions?.length ?? 0) > 0 && (
              <span className="meta-pill">
                Enemy Comp: {liveGame?.enemy_tank_count ?? 0} Tank · {liveGame?.enemy_ranged_count ?? 0} Poke · {liveGame?.enemy_assassin_dive_count ?? 0} Dive
              </span>
            )}
          </div>
          <p className="mayhem-overlay-tip">
            Keep League in <strong>Borderless Windowed</strong> so the always-on-top augment HUD appears automatically above augment cards without alt-tabbing.
          </p>
        </div>

        <div className="mayhem-overlay-bar-actions">
          <button
            id="mayhem-toggle-hud-btn"
            type="button"
            className={`btn ${overlayState?.visible ? "btn--emerald" : "btn--primary"}`}
            onClick={() => void handleToggleHudOverlay()}
            disabled={togglingOverlay}
          >
            {overlayState?.visible ? <EyeOff size={13} /> : <Eye size={13} />}
            {overlayState?.visible ? "Hide Overlay HUD" : "Show Overlay HUD"}
          </button>
          <button
            id="mayhem-scan-screen-btn"
            type="button"
            className="btn btn--ghost"
            onClick={() => void handleScanOverlayScreen()}
            disabled={scanningOverlay || overlayState?.ocr_scanning}
            title="Capture primary screen & detect 3 augment cards via OS OCR"
          >
            <Scan size={13} className={scanningOverlay ? "spin" : ""} />
            {scanningOverlay || overlayState?.ocr_scanning ? "Scanning..." : "Scan Screen Now"}
          </button>
          <button
            id="mayhem-preview-hud-btn"
            type="button"
            className="btn btn--ghost"
            onClick={handlePreviewPopupHud}
            title="Open compact standalone Augment HUD popup (?mode=overlay)"
          >
            <ExternalLink size={13} /> Preview HUD
          </button>
          {onOpenSettings && (
            <button
              id="mayhem-overlay-settings-btn"
              type="button"
              className="btn btn--ghost btn--icon"
              onClick={onOpenSettings}
              title="Configure Overlay position, opacity & auto-OCR"
              aria-label="Overlay settings"
            >
              <Settings size={14} />
            </button>
          )}
        </div>
      </div>

      {/* Main Split: Offer Evaluator + Full OP.GG Tier List */}
      <div className="panel mayhem-evaluator-panel">
        <div className="mayhem-offer-toolbar">
          <div className="mayhem-rarity-group" role="group" aria-label="Augment Rarity Filter">
            <span className="kpi-label">Offer Rarity:</span>
            {(["auto", "silver", "gold", "prismatic"] as const).map((r) => (
              <button
                key={r}
                id={`mayhem-rarity-${r}`}
                type="button"
                className={`pill-btn ${
                  rarity === r ? `pill-btn--gold mayhem-rarity-pill--${r}` : ""
                }`}
                onClick={() => setRarity(r)}
              >
                {r === "auto"
                  ? inferredSiblingRarity
                    ? `Auto (${inferredSiblingRarity[0].toUpperCase()}${inferredSiblingRarity.slice(1)})`
                    : "Auto"
                  : `${r[0].toUpperCase()}${r.slice(1)}${
                      activeCatalog?.counts_by_rarity[r]
                        ? ` (${activeCatalog.counts_by_rarity[r]})`
                        : ""
                    }`}
              </button>
            ))}
          </div>

          <div className="mayhem-offer-actions">
            <button
              id="mayhem-deal-random-btn"
              type="button"
              className="btn btn--ghost"
              style={{ padding: "5px 10px", fontSize: 12 }}
              onClick={handleDealRandomOffer}
              disabled={!activeCatalog || activeCatalog.augments.length < 3}
              title="Deal 3 random unseen augments to practice pick vs refresh math"
            >
              <Dices size={12} /> Deal Random 3
            </button>
            {(() => {
              const activeCount =
                (ctxLevel !== null ? 1 : 0) +
                (ctxBuild ? 1 : 0) +
                Object.values(ctxThreats).filter(Boolean).length;
              return (
                <button
                  id="mayhem-context-toggle-btn"
                  type="button"
                  className={`pill-btn ${contextOpen || activeCount > 0 ? "pill-btn--gold" : ""}`}
                  onClick={() => setContextOpen((v) => !v)}
                  title="Manually tune level, build archetype, and enemy threats for instant augment re-scoring"
                >
                  <Settings size={11} /> Match Context{activeCount > 0 ? ` (${activeCount})` : ""}
                </button>
              );
            })()}
            <button
              id="mayhem-command-line-toggle"
              type="button"
              className={`pill-btn ${commandLineHeadliner ? "pill-btn--gold" : ""}`}
              onClick={() => setCommandLineHeadliner((v) => !v)}
              title="Enable if Command Line Headliner is active (refreshes upgrade rarity Silver -> Gold -> Prismatic)"
            >
              <Flame size={12} /> Command Line {commandLineHeadliner ? "ON" : "OFF"}
            </button>
            <button
              id="mayhem-clear-slots-btn"
              type="button"
              className="btn btn--ghost"
              style={{ padding: "5px 10px", fontSize: 12 }}
              onClick={handleClearSlots}
              disabled={activeOffered.length === 0}
              title="Clear all 3 offer slots (Shortcut: C)"
            >
              <RotateCcw size={12} /> Clear
            </button>
          </div>
        </div>

        {contextOpen && (
          <div id="mayhem-context-bar" className="mayhem-context-panel" aria-label="Match Context Tuning">
            <div className="mayhem-context-row">
              <span className="kpi-label">Round / Level</span>
              <div className="filter-pills">
                {([null, 3, 7, 11, 15] as const).map((lvl) => (
                  <button
                    key={lvl === null ? "auto" : `lvl-${lvl}`}
                    id={`mayhem-ctx-lvl-${lvl === null ? "auto" : lvl}`}
                    type="button"
                    className={`pill-btn ${ctxLevel === lvl ? "pill-btn--gold" : ""}`}
                    onClick={() => setCtxLevel(lvl)}
                  >
                    {lvl === null ? "Auto" : `Lvl ${lvl}`}
                  </button>
                ))}
              </div>
            </div>

            <div className="mayhem-context-row">
              <span className="kpi-label">Your Build</span>
              <div className="filter-pills">
                {(
                  [
                    ["", "Auto"],
                    ["ap_caster", "AP"],
                    ["ad_crit", "Crit"],
                    ["ad_onhit", "On-Hit"],
                    ["ad_lethality", "Lethality"],
                    ["tank_hp", "Tank"],
                    ["bruiser", "Bruiser"],
                    ["enchanter", "Enchanter"],
                  ] as const
                ).map(([val, lbl]) => (
                  <button
                    key={val || "auto"}
                    id={`mayhem-ctx-build-${val || "auto"}`}
                    type="button"
                    className={`pill-btn ${ctxBuild === val ? "pill-btn--gold" : ""}`}
                    onClick={() => setCtxBuild(val)}
                  >
                    {lbl}
                  </button>
                ))}
              </div>
            </div>

            <div className="mayhem-context-row">
              <span className="kpi-label">Enemy Threats</span>
              <div className="filter-pills">
                {(
                  [
                    ["tanks", "2+ Tanks"],
                    ["poke", "3+ Poke"],
                    ["dive", "2+ Dive"],
                    ["healers", "2+ Healers"],
                  ] as const
                ).map(([key, lbl]) => (
                  <button
                    key={key}
                    id={`mayhem-ctx-threat-${key}`}
                    type="button"
                    className={`pill-btn ${ctxThreats[key] ? "pill-btn--active" : ""}`}
                    onClick={() =>
                      setCtxThreats((prev) => ({ ...prev, [key]: !prev[key] }))
                    }
                  >
                    {lbl}
                  </button>
                ))}
                <button
                  id="mayhem-ctx-reset-btn"
                  type="button"
                  className="btn btn--ghost"
                  style={{ padding: "3px 9px", fontSize: 11 }}
                  onClick={() => {
                    setCtxLevel(null);
                    setCtxBuild("");
                    setCtxThreats({ tanks: false, poke: false, dive: false, healers: false });
                  }}
                >
                  Reset
                </button>
              </div>
            </div>
          </div>
        )}

        {/* Instant Decision & Refresh Recommendation Hero Banner */}
        {evaluation ? (
          <div
            id="mayhem-verdict-banner"
            className={`mayhem-verdict-banner ${verdictToneClass}`}
            aria-live="polite"
          >
            <div className="mayhem-verdict-main">
              <div className="mayhem-verdict-eyebrow">
                <span>
                  {evaluation.should_refresh
                    ? "REFRESH RECOMMENDED"
                    : evaluation.recommended_pick
                    ? "KEEP & LOCK IN"
                    : "SELECT AUGMENTS"}
                </span>
                <span>·</span>
                <span>
                  {evaluation.active_rarity !== "unknown"
                    ? `${evaluation.active_rarity.toUpperCase()} POOL`
                    : "CHAMPION POOL"}
                  {evaluation.command_line_headliner &&
                  evaluation.refresh_target_rarity !== evaluation.active_rarity
                    ? ` → ${evaluation.refresh_target_rarity.toUpperCase()}`
                    : ""}
                </span>
                <span>·</span>
                <span>0 AI TOKENS</span>
              </div>
              <h2 id="mayhem-verdict-headline" className="mayhem-verdict-headline">
                {evaluation.headline}
              </h2>
              <p className="mayhem-verdict-detail">{evaluation.detail}</p>
              {(Boolean(evaluation.context_summary?.length) ||
                Boolean(evaluation.refresh_factors?.length)) && (
                <div className="mayhem-context-strip">
                  {(evaluation.context_summary || []).map((ctx) => (
                    <span key={`ctx-${ctx}`} className="mayhem-factor-tag mayhem-factor-tag--ctx">
                      {ctx}
                    </span>
                  ))}
                  {(evaluation.refresh_factors || []).map((rf) => (
                    <span key={`rf-${rf}`} className="mayhem-factor-tag mayhem-factor-tag--rf">
                      {rf}
                    </span>
                  ))}
                </div>
              )}
            </div>

            <div className="mayhem-verdict-kpis">
              <div className="mayhem-kpi-box">
                <span className="mayhem-kpi-label">Upgrade Chance</span>
                <span id="mayhem-kpi-upgrade" className="mayhem-kpi-val">
                  {evaluation.upgrade_probability_pct.toFixed(0)}%
                </span>
              </div>
              <div className="mayhem-kpi-box">
                <span className="mayhem-kpi-label">Hit S+ / S</span>
                <span className="mayhem-kpi-val">{evaluation.top_tier_hit_pct.toFixed(0)}%</span>
              </div>
              <div className="mayhem-kpi-box">
                <span className="mayhem-kpi-label">Hit S+</span>
                <span className="mayhem-kpi-val">{evaluation.s_plus_hit_pct.toFixed(0)}%</span>
              </div>
              <div className="mayhem-kpi-box">
                <span className="mayhem-kpi-label">Unseen Pool</span>
                <span className="mayhem-kpi-val">
                  {evaluation.pool_remaining} left
                  {evaluation.expected_strength_gain > 0 && (
                    <span className="mayhem-kpi-sub">
                      +{evaluation.expected_strength_gain.toFixed(1)} avg gain
                    </span>
                  )}
                </span>
              </div>
            </div>

            {evaluation.top_chase_targets.length > 0 && (
              <div className="mayhem-chase-row">
                <span className="kpi-label" style={{ whiteSpace: "nowrap" }}>
                  Top Unseen Chase Targets:
                </span>
                <div className="mayhem-chase-chips">
                  {evaluation.top_chase_targets.map((t) => {
                    const delta = t.context_delta ?? 0;
                    const showDelta = Math.abs(delta) >= 1;
                    const deltaLabel = delta > 0 ? `+${Math.round(delta)}` : `${Math.round(delta)}`;
                    return (
                      <button
                        key={t.name}
                        type="button"
                        className="mayhem-chase-chip"
                        onClick={() => {
                          const found = activeCatalog?.augments.find(
                            (a) => a.name.toLowerCase() === t.name.toLowerCase()
                          );
                          if (found) handleAddFromTierList(found);
                        }}
                        title={`${t.name} (${t.grade} · Strength ${t.strength_score}/100${
                          showDelta
                            ? ` · Context ${delta > 0 ? "+" : ""}${delta.toFixed(1)} vs base ${(
                                t.base_strength_score ?? t.strength_score
                              ).toFixed(0)}`
                            : ""
                        }) — click to add to an offer slot`}
                      >
                        <AugmentIcon name={t.name} iconUrl={t.icon_url} size={18} />
                        <span className={gradeClass(t.grade)}>{t.grade}</span>
                        <span>{t.name}</span>
                        {showDelta && (
                          <span
                            className={`mayhem-delta-chip mayhem-delta-chip--compact ${
                              delta > 0 ? "mayhem-delta-chip--pos" : "mayhem-delta-chip--neg"
                            }`}
                          >
                            {deltaLabel}
                          </span>
                        )}
                      </button>
                    );
                  })}
                </div>
              </div>
            )}
          </div>
        ) : (
          <div className="mayhem-empty-verdict">
            <Sparkles size={16} color="var(--gold-bright)" />
            <div>
              <strong>
                Type your 3 offered augments below (2+ letters) or click any card in the OP.GG Tier List.
              </strong>
              <p>
                DraftSage instantly ranks your 3 cards using live OP.GG champion strength and calculates
                exact per-slot refresh upgrade odds with zero LLM delay.
              </p>
            </div>
          </div>
        )}

        {/* 3 In-Game Offer Slots */}
        <div className="mayhem-slots-grid">
          {[0, 1, 2].map((slotIdx) => {
            const val = slotQueries[slotIdx];
            const refreshReady = slotRefreshes[slotIdx];
            const ev = evalBySlot.get(slotIdx);
            const isBest = Boolean(ev?.matched && ev.rank === 1);
            const menuVisible =
              focusedSlot === slotIdx &&
              slotSuggestions.length > 0 &&
              !(
                slotSuggestions.length === 1 &&
                slotSuggestions[0].name.toLowerCase() === val.trim().toLowerCase()
              );
            const actionClass = ev
              ? ev.slot_action === "LOCK_IN"
                ? "mayhem-slot-card--lock"
                : ev.slot_action === "KEEP_BACKUP"
                ? "mayhem-slot-card--backup"
                : ev.slot_action === "FREE_ROLL"
                ? "mayhem-slot-card--freeroll"
                : ev.slot_action === "REFRESH"
                ? "mayhem-slot-card--refresh"
                : ""
              : "";

            return (
              <div
                key={slotIdx}
                id={`mayhem-slot-${slotIdx}`}
                className={`mayhem-slot-card ${actionClass}`}
              >
                <div className="mayhem-slot-head">
                  <span className="mayhem-slot-label">
                    Slot {slotIdx + 1}
                    {ev && ev.matched && (
                      <span className={`mayhem-rank-pill ${isBest ? "mayhem-rank-pill--best" : ""}`}>
                        #{ev.rank}
                      </span>
                    )}
                  </span>
                  <div className="mayhem-slot-head-actions">
                    <button
                      id={`mayhem-slot-refresh-toggle-${slotIdx}`}
                      type="button"
                      className={`mayhem-refresh-pill ${
                        refreshReady ? "mayhem-refresh-pill--ready" : "mayhem-refresh-pill--used"
                      }`}
                      onClick={() => handleToggleSlotRefresh(slotIdx)}
                      title={
                        refreshReady
                          ? "Per-slot refresh is still available (click to mark used)"
                          : "Per-slot refresh already spent (click to restore)"
                      }
                    >
                      <RefreshCw size={11} />
                      {refreshReady ? "Refresh Ready" : "Refresh Used"}
                    </button>
                    {val && (
                      <button
                        type="button"
                        className="mayhem-slot-clear-x"
                        onClick={() => handleSlotChange(slotIdx, "")}
                        aria-label={`Clear Slot ${slotIdx + 1}`}
                      >
                        <X size={12} />
                      </button>
                    )}
                  </div>
                </div>

                {/* Fast Autocomplete Input */}
                <div className="mayhem-slot-input-wrap">
                  <Search size={13} className="mayhem-slot-input-icon" />
                  <input
                    ref={(el) => {
                      slotInputRefs.current[slotIdx] = el;
                    }}
                    id={`mayhem-slot-input-${slotIdx}`}
                    type="text"
                    className="mayhem-slot-input"
                    value={val}
                    onFocus={() => {
                      setFocusedSlot(slotIdx);
                      setHighlightIdx(0);
                    }}
                    onBlur={() => {
                      window.setTimeout(() => {
                        setFocusedSlot((curr) => (curr === slotIdx ? null : curr));
                      }, 150);
                    }}
                    onChange={(e) => handleSlotChange(slotIdx, e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === "Escape") {
                        setFocusedSlot(null);
                        return;
                      }
                      if (!menuVisible) return;
                      if (e.key === "ArrowDown") {
                        e.preventDefault();
                        setHighlightIdx((i) => (i + 1) % slotSuggestions.length);
                      } else if (e.key === "ArrowUp") {
                        e.preventDefault();
                        setHighlightIdx(
                          (i) => (i - 1 + slotSuggestions.length) % slotSuggestions.length
                        );
                      } else if (
                        e.key === "Enter" ||
                        (e.key === "Tab" && !e.shiftKey && val.trim().length > 0)
                      ) {
                        const pick = slotSuggestions[clampedHighlightIdx] || slotSuggestions[0];
                        if (pick) {
                          e.preventDefault();
                          handlePickSuggestion(slotIdx, pick);
                        }
                      }
                    }}
                    placeholder={`Type Slot ${slotIdx + 1} augment...`}
                    autoComplete="off"
                  />

                  {menuVisible && (
                    <div className="mayhem-autocomplete-menu" role="listbox">
                      {slotSuggestions.map((sug, sIdx) => (
                        <button
                          key={`${sug.id}-${sug.name}`}
                          type="button"
                          role="option"
                          aria-selected={sIdx === clampedHighlightIdx}
                          className={`mayhem-autocomplete-item ${
                            sIdx === clampedHighlightIdx ? "mayhem-autocomplete-item--active" : ""
                          }`}
                          onMouseDown={(e) => {
                            e.preventDefault();
                            handlePickSuggestion(slotIdx, sug);
                          }}
                        >
                          <AugmentIcon name={sug.name} iconUrl={sug.icon_url} size={22} />
                          <div className="mayhem-autocomplete-text">
                            <span className="mayhem-autocomplete-name">{sug.name}</span>
                            <span className="mayhem-autocomplete-sub">
                              {sug.rarity !== "unknown" ? sug.rarity : "augment"} · Strength{" "}
                              {sug.strength_score.toFixed(0)}
                            </span>
                          </div>
                          <span className={gradeClass(sug.grade)}>{sug.grade}</span>
                        </button>
                      ))}
                    </div>
                  )}
                </div>

                {/* Evaluated Augment Card Details */}
                {ev ? (
                  <div className="mayhem-slot-eval-body">
                    <div className="mayhem-slot-title-row">
                      <AugmentIcon name={ev.name} iconUrl={ev.icon_url} size={34} />
                      <div className="mayhem-slot-title-col">
                        <div className="mayhem-slot-name-line">
                          <strong>{ev.name}</strong>
                          {ev.matched ? (
                            <span className={gradeClass(ev.effective_grade || ev.grade)}>
                              {ev.effective_grade || ev.grade}
                            </span>
                          ) : (
                            <span className="aug-grade aug-grade--b">UNLISTED</span>
                          )}
                          {ev.rarity !== "unknown" && (
                            <span className={rarityClass(ev.rarity)}>{ev.rarity}</span>
                          )}
                        </div>
                        {ev.matched && (() => {
                          const effScore = ev.effective_strength_score ?? ev.strength_score;
                          const delta = ev.context_delta ?? 0;
                          return (
                            <>
                              <div className="mayhem-slot-meter-wrap">
                                <div className="mayhem-strength-meter">
                                  <div
                                    className={`mayhem-strength-fill ${
                                      effScore >= 78
                                        ? "mayhem-strength-fill--high"
                                        : effScore >= 52
                                        ? "mayhem-strength-fill--mid"
                                        : "mayhem-strength-fill--low"
                                    }`}
                                    style={{ width: `${Math.max(4, Math.min(100, effScore))}%` }}
                                  />
                                </div>
                                <span className="mono" style={{ fontSize: 11.5, fontWeight: 700 }}>
                                  {effScore.toFixed(0)}/100
                                </span>
                                {Math.abs(delta) >= 0.8 && (
                                  <span
                                    className={`mayhem-delta-chip ${
                                      delta > 0 ? "mayhem-delta-chip--pos" : "mayhem-delta-chip--neg"
                                    }`}
                                    title={`Context adjustment (${delta > 0 ? "+" : ""}${delta.toFixed(
                                      1
                                    )}) over baseline OP.GG score ${(
                                      ev.base_strength_score ?? ev.strength_score
                                    ).toFixed(0)}`}
                                  >
                                    {delta > 0 ? `+${delta.toFixed(1)}` : delta.toFixed(1)}
                                  </span>
                                )}
                              </div>
                              <div className="mayhem-slot-metrics">
                                {ev.strength_band && <span>{ev.strength_band}</span>}
                                {ev.pool_rank > 0 && (
                                  <span>
                                    · #{ev.pool_rank}/{ev.pool_total}
                                  </span>
                                )}
                                <span>· Top {Math.max(1, Math.round(100 - ev.percentile))}%</span>
                                {ev.sample_confidence === "low" && (
                                  <span className="hud-low-sample">Low Sample</span>
                                )}
                              </div>
                            </>
                          );
                        })()}
                      </div>
                    </div>

                    {ev.factor_tags && ev.factor_tags.length > 0 && (
                      <div className="mayhem-slot-factor-row">
                        {ev.factor_tags.slice(0, 3).map((tag) => (
                          <span key={tag} className="mayhem-factor-tag">
                            {tag}
                          </span>
                        ))}
                      </div>
                    )}

                    {ev.matched && (() => {
                      const isLockedOutranked =
                        evaluation?.verdict === "LOCK_IN" &&
                        ev.slot_action === "KEEP_BACKUP" &&
                        ev.rank > 1;
                      const tagVariant =
                        isLockedOutranked && ev.tier >= 2
                          ? "no_refresh_left"
                          : ev.slot_action.toLowerCase();
                      return (
                        <div
                          className={`mayhem-slot-action-tag mayhem-slot-action-tag--${tagVariant}`}
                        >
                          {ev.slot_action === "LOCK_IN" && (
                            <>
                              <CheckCircle2 size={12} /> BEST PICK — LOCK IN
                            </>
                          )}
                          {ev.slot_action === "KEEP_BACKUP" &&
                            (isLockedOutranked ? (
                              ev.tier <= 1 ? (
                                <>
                                  <ShieldCheck size={12} /> RUNNER-UP OPTION
                                </>
                              ) : (
                                <span>SKIP · LOCK #1</span>
                              )
                            ) : (
                              <>
                                <ShieldCheck size={12} /> HOLD SAFE AS BACKUP
                              </>
                            ))}
                          {ev.slot_action === "FREE_ROLL" && (
                            <>
                              <Dices size={12} /> FREE-ROLL FOR HIGHER S+
                            </>
                          )}
                          {ev.slot_action === "REFRESH" && (
                            <>
                              <RefreshCw size={12} /> REFRESH THIS SLOT
                            </>
                          )}
                          {ev.slot_action === "NO_REFRESH_LEFT" && <span>NO REFRESH LEFT</span>}
                        </div>
                      );
                    })()}

                    {ev.description && <p className="mayhem-slot-desc">{ev.description}</p>}
                    <p className="mayhem-slot-reason">{ev.reason}</p>

                    <div className="mayhem-slot-footer-btns">
                      <button
                        type="button"
                        className={`btn ${isBest ? "btn--emerald" : "btn--ghost"}`}
                        style={{ padding: "5px 10px", fontSize: 11.5, flex: 1 }}
                        onClick={() => handleCommitPicked(ev.name)}
                      >
                        <Check size={12} /> Mark Picked
                      </button>
                      {refreshReady && (
                        <button
                          type="button"
                          className="btn btn--ghost"
                          style={{ padding: "5px 10px", fontSize: 11.5 }}
                          onClick={() => handleSlotRerolledInGame(slotIdx)}
                          title="Clicked refresh on this slot in-game: mark old card seen and enter the replacement"
                        >
                          <RefreshCw size={11} /> I Refreshed This
                        </button>
                      )}
                    </div>
                  </div>
                ) : (
                  <div className="mayhem-slot-placeholder">
                    <span>
                      {evaluating
                        ? "Evaluating..."
                        : `Press ${slotIdx + 1} to type augment #${slotIdx + 1} or click "+ Slot" below`}
                    </span>
                  </div>
                )}
              </div>
            );
          })}
        </div>

        {/* Picked & Seen This Match Strip */}
        {(pickedAugments.length > 0 || seenAugments.length > 0) && (
          <div className="mayhem-history-bar">
            <div className="mayhem-history-chips">
              <span className="kpi-label">Match Tracking ({combinedSeen.length} excluded):</span>
              {pickedAugments.map((name) => (
                <span key={`p-${name}`} className="mayhem-history-chip mayhem-history-chip--picked">
                  <Check size={11} /> {name}
                  <button
                    type="button"
                    onClick={() =>
                      updateCurrentHistory((prev) => ({
                        ...prev,
                        picked: prev.picked.filter((x) => x !== name),
                      }))
                    }
                    aria-label={`Remove picked ${name}`}
                  >
                    <X size={10} />
                  </button>
                </span>
              ))}
              {seenAugments.map((name) => (
                <span key={`s-${name}`} className="mayhem-history-chip">
                  Seen: {name}
                  <button
                    type="button"
                    onClick={() =>
                      updateCurrentHistory((prev) => ({
                        ...prev,
                        seen: prev.seen.filter((x) => x !== name),
                      }))
                    }
                    aria-label={`Remove seen ${name}`}
                  >
                    <X size={10} />
                  </button>
                </span>
              ))}
            </div>
            <button
              type="button"
              className="btn btn--ghost"
              style={{ padding: "4px 9px", fontSize: 11.5 }}
              onClick={handleResetMatch}
            >
              Reset Match
            </button>
          </div>
        )}

        <div className="mayhem-shortcut-strip">
          <Keyboard size={12} />
          <span>
            Quick Keys: <kbd>1</kbd> <kbd>2</kbd> <kbd>3</kbd> focus slot · <kbd>Tab</kbd> /{" "}
            <kbd>Enter</kbd> pick suggestion · <kbd>C</kbd> clear slots · <kbd>Esc</kbd> close menu
          </span>
        </div>
      </div>

      {/* Full Searchable Live OP.GG Champion Augment Tier List */}
      <div className="panel mayhem-tierlist-panel">
        <div className="mayhem-tierlist-head">
          <div>
            <h3 className="panel-title">
              Live OP.GG Augment Strength Tier List — {championName} ({filteredTierList.length})
            </h3>
            <span className="field-hint">
              True OP.GG S+ to D tier rankings &amp; synergy strength index (Riot-compliant qualitative tiers only).
            </span>
          </div>

          <div className="mayhem-tierlist-filters">
            <div className="mayhem-list-search-wrap">
              <Search size={13} />
              <input
                id="mayhem-tierlist-search"
                type="text"
                value={listSearch}
                onChange={(e) => setListSearch(e.target.value)}
                placeholder="Filter augments..."
              />
            </div>

            <div className="filter-pills">
              {(["all", "prismatic", "gold", "silver"] as const).map((r) => (
                <button
                  key={r}
                  type="button"
                  className={`pill-btn ${listRarity === r ? "pill-btn--gold" : ""}`}
                  onClick={() => setListRarity(r)}
                >
                  {r === "all" ? "All Rarities" : r[0].toUpperCase() + r.slice(1)}
                </button>
              ))}
            </div>

            <div className="filter-pills">
              {(
                [
                  { id: "all", label: "All Tiers" },
                  { id: "S+", label: "S+" },
                  { id: "S", label: "S" },
                  { id: "A", label: "A" },
                  { id: "low", label: "B–D" },
                ] as const
              ).map((g) => (
                <button
                  key={g.id}
                  type="button"
                  className={`pill-btn ${listGrade === g.id ? "pill-btn--gold" : ""}`}
                  onClick={() => setListGrade(g.id)}
                >
                  {g.label}
                </button>
              ))}
            </div>
          </div>
        </div>

        {loadingCatalog && !activeCatalog ? (
          <div className="empty-state">
            <p>Loading live OP.GG ARAM: Mayhem augments for {championName}...</p>
          </div>
        ) : filteredTierList.length === 0 ? (
          <div className="empty-state">
            <p>No augments match your current filter.</p>
          </div>
        ) : (
          <>
            <div id="mayhem-tierlist-grid" className="mayhem-tierlist-grid">
              {visibleTierList.map((aug) => {
                const augLow = aug.name.toLowerCase();
                const inSlot = slotQuerySet.has(augLow);
                const alreadyDone = combinedSeenSet.has(augLow);
                return (
                  <div
                    key={`${aug.id}-${aug.name}`}
                    className={`mayhem-tier-row ${inSlot ? "mayhem-tier-row--selected" : ""} ${
                      alreadyDone ? "mayhem-tier-row--seen" : ""
                    }`}
                  >
                    <AugmentIcon name={aug.name} iconUrl={aug.icon_url} size={30} />
                    <div className="mayhem-tier-row-body">
                      <div className="mayhem-tier-row-top">
                        <span className="mayhem-tier-row-name">{aug.name}</span>
                        <span className={gradeClass(aug.grade)}>{aug.grade}</span>
                        {aug.rarity !== "unknown" && (
                          <span className={rarityClass(aug.rarity)}>{aug.rarity}</span>
                        )}
                        <span className="mayhem-tier-row-score mono">
                          {aug.strength_score.toFixed(0)}
                        </span>
                      </div>
                      {aug.description && (
                        <p className="mayhem-tier-row-desc" title={aug.description}>
                          {aug.description}
                        </p>
                      )}
                    </div>
                    <button
                      type="button"
                      className={`btn ${inSlot ? "btn--emerald" : "btn--ghost"}`}
                      style={{ padding: "4px 8px", fontSize: 11, flexShrink: 0 }}
                      onClick={() => handleAddFromTierList(aug)}
                      disabled={inSlot}
                      title={`Add ${aug.name} into an offered augment slot`}
                    >
                      {inSlot ? (
                        <>
                          <Check size={11} /> Added
                        </>
                      ) : (
                        <>
                          <Plus size={11} /> Slot
                        </>
                      )}
                    </button>
                  </div>
                );
              })}
            </div>
            {filteredTierList.length > 60 && (
              <div className="mayhem-tierlist-expand-row">
                <button
                  id="mayhem-tierlist-toggle-all"
                  type="button"
                  className="btn btn--ghost"
                  style={{ padding: "5px 12px", fontSize: 12 }}
                  onClick={() => setShowAllTierRows((v) => !v)}
                >
                  {showAllTierRows ? (
                    <>
                      <ChevronUp size={13} /> Show Top 60
                    </>
                  ) : (
                    <>
                      <ChevronDown size={13} /> Show All {filteredTierList.length} Augments
                    </>
                  )}
                </button>
              </div>
            )}
          </>
        )}
      </div>
    </section>
  );
});
