import {
  AlertTriangle,
  Check,
  ChevronDown,
  ChevronUp,
  Plus,
  Radio,
  RefreshCw,
  RotateCcw,
  Search,
  X,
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
  inspectedChampion?: { name: string; seq: number } | null;
  championCatalog: ChampionCatalogItem[];
  onLiveGameUpdate: (live: LiveGameState) => void;
  onToast: (message: string, tone?: "info" | "success" | "warn") => void;
  overlayState?: MayhemOverlayState | null;
  onOverlayStateChange?: (overlay: MayhemOverlayState) => void;
  overlayConfig?: OverlayConfig;
  onOpenSettings?: () => void;
}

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
  inspectedChampion = null,
  championCatalog,
  onLiveGameUpdate,
  onToast,
  overlayState,
  onOverlayStateChange,
}: MayhemInGameViewProps) {
  const liveChampKey =
    liveGame?.in_game && liveGame.champion_name ? liveGame.champion_name.toLowerCase() : "";
  const [manualSel, setManualSel] = useState<{ champ: string; liveKey: string }>({
    champ: "",
    liveKey: "",
  });
  const [lastInspectedSeq, setLastInspectedSeq] = useState<number>(0);

  if (inspectedChampion && inspectedChampion.name && inspectedChampion.seq !== lastInspectedSeq) {
    setLastInspectedSeq(inspectedChampion.seq);
    setManualSel({ champ: inspectedChampion.name, liveKey: liveChampKey });
  }

  const manualChampion = manualSel.liveKey === liveChampKey ? manualSel.champ : "";
  const championName =
    manualChampion ||
    (liveGame?.in_game && liveGame.champion_name ? liveGame.champion_name : suggestedChampion || "Jinx");
  const [champSearchOpen, setChampSearchOpen] = useState(false);
  const [champQuery, setChampQuery] = useState("");
  const deferredChampQuery = useDeferredValue(champQuery);
  const [togglingOverlay, setTogglingOverlay] = useState(false);

  const [catalog, setCatalog] = useState<MayhemAugmentsCatalogResponse | null>(null);
  const [loadingCatalog, setLoadingCatalog] = useState(false);
  const [syncingLive, setSyncingLive] = useState(false);

  // 3 in-game offer slots + independent per-slot refreshes
  const [slotQueries, setSlotQueries] = useState<[string, string, string]>(["", "", ""]);
  const [slotRefreshes, setSlotRefreshes] = useState<[boolean, boolean, boolean]>([true, true, true]);
  const [focusedSlot, setFocusedSlot] = useState<number | null>(null);
  const [highlightIdx, setHighlightIdx] = useState<number>(0);

  // Persisted per-champion match history (no-duplicate rule)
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
    (updater: (prev: MatchHistoryStore) => MatchHistoryStore): MatchHistoryStore => {
      let computed: MatchHistoryStore = loadMatchHistory(championName);
      setHistoryByChamp((prevMap) => {
        const base = prevMap[champHistoryKey] ?? loadMatchHistory(championName);
        computed = updater(base);
        saveMatchHistory(championName, computed);
        return { ...prevMap, [champHistoryKey]: computed };
      });
      return computed;
    },
    [champHistoryKey, championName]
  );

  // Live deterministic non-LLM evaluation result
  const [rawEvaluation, setRawEvaluation] = useState<MayhemAugmentEvaluation | null>(null);
  const [evaluating, setEvaluating] = useState(false);
  const [evalError, setEvalError] = useState<string>("");

  // Full OP.GG Tier List filters
  const [listSearch, setListSearch] = useState("");
  const deferredListSearch = useDeferredValue(listSearch);
  const [listGrade, setListGrade] = useState<ListGradeFilter>("all");
  const [showAllTierRows, setShowAllTierRows] = useState(false);

  const champPopoverRef = useRef<HTMLDivElement | null>(null);
  const slotInputRefs = useRef<(HTMLInputElement | null)[]>([null, null, null]);
  const blurTimersRef = useRef<(number | null)[]>([null, null, null]);
  const catalogReqRef = useRef(0);
  const evalReqRef = useRef(0);
  const evalCacheRef = useRef<Map<string, MayhemAugmentEvaluation>>(new Map());
  const lastOverlayPickedSigRef = useRef<string>("");

  useEffect(() => {
    const timers = blurTimersRef.current;
    return () => {
      for (let i = 0; i < timers.length; i++) {
        if (timers[i] !== null) {
          window.clearTimeout(timers[i]!);
          timers[i] = null;
        }
      }
    };
  }, []);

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
        const msg = err instanceof Error ? err.message : `Could not load augments for ${champ}`;
        setEvalError(msg);
        onToast(msg, "warn");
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
      if (overlayState.evaluation) {
        setRawEvaluation(overlayState.evaluation);
      }
    }, 0);
    return () => window.clearTimeout(t);
  }, [overlayState, makeOfferKey]);

  // Reflect augments newly picked inside the standalone HUD overlay back into local history
  useEffect(() => {
    if (!overlayState) return;
    if (
      overlayState.champion_name &&
      overlayState.champion_name.toLowerCase() !== championName.toLowerCase()
    ) {
      return;
    }
    const sig = `${championName.toLowerCase()}|${overlayState.picked_augments.join("|")}`;
    if (sig === lastOverlayPickedSigRef.current) return;
    lastOverlayPickedSigRef.current = sig;
    if (overlayState.picked_augments.length === 0) return;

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
    const effLevel = sameLiveChampion ? liveLevelForEval || null : null;
    const effBuild = liveBuildArch;

    const cacheKey = JSON.stringify([
      championName.toLowerCase(),
      slotQueries,
      "auto",
      slotRefreshes,
      combinedSeen,
      pickedAugments,
      false,
      effLevel,
      liveTimeForEval,
      liveItemsKey,
      effBuild,
      liveEnemiesKey,
    ]);

    const curOverlay = overlayStateRef.current;
    const overlaySeenSet = new Set(
      [...(curOverlay?.picked_augments || []), ...(curOverlay?.already_seen || [])].map((s) =>
        s.trim().toLowerCase()
      )
    );
    const overlayMatchesCurrentOffer = Boolean(
      curOverlay &&
        curOverlay.evaluation &&
        curOverlay.champion_name.toLowerCase() === championName.toLowerCase() &&
        curOverlay.rarity === "auto" &&
        !curOverlay.command_line_headliner &&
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
        rarity: "auto" as const,
        refreshes_available: [...slotRefreshes],
        already_seen: combinedSeen,
        command_line_headliner: false,
        picked_augments: pickedAugments,
        player_level: effLevel,
        game_time_seconds: sameLiveChampion ? curLive?.game_time_seconds ?? null : null,
        items: sameLiveChampion ? curLive?.items ?? [] : [],
        build_archetype: effBuild,
        enemy_champions: sameLiveChampion ? curLive?.enemy_champions ?? [] : [],
        enemy_tank_count: sameLiveChampion ? curLive?.enemy_tank_count ?? null : null,
        enemy_ranged_count: sameLiveChampion ? curLive?.enemy_ranged_count ?? null : null,
        enemy_assassin_dive_count: sameLiveChampion ? curLive?.enemy_assassin_dive_count ?? null : null,
        enemy_healer_count: sameLiveChampion ? curLive?.enemy_healer_count ?? null : null,
      };
    };

    const cachedHit = evalCacheRef.current.get(cacheKey);
    if (cachedHit) {
      evalReqRef.current += 1;
      setRawEvaluation(cachedHit);
      setEvaluating(false);
      setEvalError("");
      if (lastSyncedCacheKeyRef.current === cacheKey || overlayMatchesCurrentOffer) {
        lastSyncedCacheKeyRef.current = cacheKey;
        return;
      }
      const syncReqId = evalReqRef.current;
      const syncTimer = window.setTimeout(async () => {
        try {
          recordLocalOfferKey(championName, slotQueries);
          const res = await api.evaluateMayhemAugments(buildEvalPayload());
          if (syncReqId !== evalReqRef.current) return;
          lastSyncedCacheKeyRef.current = cacheKey;
          evalCacheRef.current.set(cacheKey, res);
          setRawEvaluation(res);
          setEvalError("");
        } catch (err) {
          if (syncReqId !== evalReqRef.current) return;
          setEvalError(err instanceof Error ? err.message : "Failed to sync augment evaluation.");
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
      setEvalError("");
      return;
    }

    const reqId = ++evalReqRef.current;
    const timer = window.setTimeout(async () => {
      setEvaluating(true);
      setEvalError("");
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
        setEvalError("");
      } catch (err) {
        if (reqId !== evalReqRef.current) return;
        setEvalError(err instanceof Error ? err.message : "Failed to evaluate augments.");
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
    combinedSeen,
    pickedAugments,
    sameLiveChampion,
    liveLevelForEval,
    liveTimeForEval,
    liveItemsKey,
    liveBuildArch,
    liveEnemiesKey,
    recordLocalOfferKey,
  ]);

  const handleClearSlots = useCallback(() => {
    evalReqRef.current += 1;
    setEvaluating(false);
    setEvalError("");
    lastSyncedCacheKeyRef.current = "";
    localSubmittedOfferKeysRef.current.clear();
    setSlotQueries(["", "", ""]);
    setSlotRefreshes([true, true, true]);
    setRawEvaluation(null);
    void api
      .overlayAction({ action: "clear_offer" })
      .then((st) => onOverlayStateChange?.(st))
      .catch((err) => {
        setEvalError(err instanceof Error ? err.message : "Could not clear overlay offer.");
      });
  }, [onOverlayStateChange]);

  // Fast In-Game Hotkeys: 1/2/3 jump straight into Slot 1/2/3, C clears slots
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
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
        onToast(`Synced ${res.live_game.champion_name} (Lv ${res.live_game.level})`, "success");
      } else {
        onToast("No active match detected.", "info");
      }
    } catch (err) {
      onToast(err instanceof Error ? err.message : "Could not check live match.", "warn");
    } finally {
      setSyncingLive(false);
    }
  }, [onLiveGameUpdate, onToast]);

  const handleSelectChampion = useCallback(
    (name: string) => {
      evalReqRef.current += 1;
      setEvaluating(false);
      setEvalError("");
      lastSyncedCacheKeyRef.current = "";
      lastOcrSigRef.current = "";
      lastOverlayPickedSigRef.current = "";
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
    window.setTimeout(() => {
      const nextEmpty = [0, 1, 2].find(
        (i) => i !== slotIdx && i > slotIdx && !slotInputRefs.current[i]?.value.trim()
      );
      if (nextEmpty !== undefined) {
        slotInputRefs.current[nextEmpty]?.focus();
      }
    }, 20);
  }, []);

  const handleSlotRerolledInGame = useCallback(
    (slotIdx: number) => {
      const oldName = slotQueries[slotIdx].trim();
      const remainingOffered = slotQueries.map((q, idx) => (idx === slotIdx ? "" : q.trim()));
      const hasRemaining = remainingOffered.some(Boolean);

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
      if (!hasRemaining) {
        evalReqRef.current += 1;
        setEvaluating(false);
        setRawEvaluation(null);
      }

      void api
        .overlayAction({ action: "refresh_slot", slot_index: slotIdx })
        .then((st) => {
          if (!hasRemaining) {
            return api.overlayAction({ action: "clear_offer" });
          }
          return st;
        })
        .then((st) => onOverlayStateChange?.(st))
        .catch((err) => {
          setEvalError(err instanceof Error ? err.message : "Could not sync rerolled slot.");
        });
      window.setTimeout(() => {
        slotInputRefs.current[slotIdx]?.focus();
      }, 20);
      if (oldName) {
        onToast(`Marked "${oldName}" seen`, "info");
      }
    },
    [championName, slotQueries, recordLocalOfferKey, updateCurrentHistory, onOverlayStateChange, onToast]
  );

  const handleCommitPicked = useCallback(
    (pickedName: string) => {
      const cleanPicked = pickedName.trim();
      if (!cleanPicked) return;
      evalReqRef.current += 1;
      setEvaluating(false);
      setEvalError("");
      lastSyncedCacheKeyRef.current = "";
      localSubmittedOfferKeysRef.current.clear();
      const others = slotQueries
        .map((q) => q.trim())
        .filter((q) => q && q.toLowerCase() !== cleanPicked.toLowerCase());
      const matchedSlotIdx = slotQueries.findIndex(
        (q) => q.trim().toLowerCase() === cleanPicked.toLowerCase()
      );
      const nextPicked = currentHistory.picked.includes(cleanPicked)
        ? currentHistory.picked
        : [...currentHistory.picked, cleanPicked];
      lastOverlayPickedSigRef.current = `${championName.toLowerCase()}|${nextPicked.slice(0, 4).join("|")}`;
      updateCurrentHistory((prev) => {
        const p = prev.picked.includes(cleanPicked) ? prev.picked : [...prev.picked, cleanPicked];
        const nextSeen = new Set(prev.seen);
        others.forEach((o) => nextSeen.add(o));
        return { picked: p, seen: Array.from(nextSeen) };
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
        .catch((err) => {
          setEvalError(err instanceof Error ? err.message : "Could not sync picked augment.");
        });
      onToast(`Picked "${cleanPicked}"`, "success");
    },
    [slotQueries, currentHistory.picked, championName, updateCurrentHistory, onOverlayStateChange, onToast]
  );

  const handleRemovePicked = useCallback(
    (name: string) => {
      const nextPicked = currentHistory.picked.filter((x) => x !== name);
      const nextSeen = currentHistory.seen;
      lastSyncedCacheKeyRef.current = "";
      lastOverlayPickedSigRef.current = `${championName.toLowerCase()}|${nextPicked.join("|")}`;
      setHistoryByChamp((prevMap) => {
        const next = { picked: nextPicked, seen: nextSeen };
        saveMatchHistory(championName, next);
        return { ...prevMap, [champHistoryKey]: next };
      });
      void api
        .overlayAction({
          action: "set_picked",
          picked_augments: nextPicked,
          already_seen: Array.from(new Set([...nextPicked, ...nextSeen])),
          champion_name: championName,
        })
        .then((st) => onOverlayStateChange?.(st))
        .catch((err) => {
          setEvalError(err instanceof Error ? err.message : "Could not sync removed augment.");
        });
    },
    [currentHistory, championName, champHistoryKey, onOverlayStateChange]
  );

  const handleRemoveSeen = useCallback(
    (name: string) => {
      const nextPicked = currentHistory.picked;
      const nextSeen = currentHistory.seen.filter((x) => x !== name);
      lastSyncedCacheKeyRef.current = "";
      setHistoryByChamp((prevMap) => {
        const next = { picked: nextPicked, seen: nextSeen };
        saveMatchHistory(championName, next);
        return { ...prevMap, [champHistoryKey]: next };
      });
      void api
        .overlayAction({
          action: "set_picked",
          picked_augments: nextPicked,
          already_seen: Array.from(new Set([...nextPicked, ...nextSeen])),
          champion_name: championName,
        })
        .then((st) => onOverlayStateChange?.(st))
        .catch((err) => {
          setEvalError(err instanceof Error ? err.message : "Could not sync seen augment list.");
        });
    },
    [currentHistory, championName, champHistoryKey, onOverlayStateChange]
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
    evalReqRef.current += 1;
    setEvaluating(false);
    setEvalError("");
    lastSyncedCacheKeyRef.current = "";
    lastOcrSigRef.current = "";
    lastOverlayPickedSigRef.current = "";
    localSubmittedOfferKeysRef.current.clear();
    updateCurrentHistory(() => ({ picked: [], seen: [] }));
    setSlotQueries(["", "", ""]);
    setSlotRefreshes([true, true, true]);
    setRawEvaluation(null);
    void api
      .overlayAction({ action: "reset_match" })
      .then((st) => onOverlayStateChange?.(st))
      .catch((err) => {
        setEvalError(err instanceof Error ? err.message : "Could not reset match history.");
      });
    onToast("Match history cleared.", "info");
  }, [updateCurrentHistory, onOverlayStateChange, onToast]);

  const handleToggleHudOverlay = useCallback(async () => {
    setTogglingOverlay(true);
    try {
      const next = await api.toggleOverlay();
      onOverlayStateChange?.(next);
      if (next.visible && !next.native_overlay_supported) {
        window.open(
          "/?mode=overlay",
          "draftsage_augment_hud",
          "width=860,height=320,menubar=no,toolbar=no,location=no,status=no"
        );
      }
      onToast(
        next.visible
          ? next.native_overlay_supported
            ? "Overlay HUD shown"
            : "Opened HUD popup window"
          : "Overlay HUD hidden",
        "info"
      );
    } catch (err) {
      onToast(err instanceof Error ? err.message : "Could not toggle HUD overlay.", "warn");
    } finally {
      setTogglingOverlay(false);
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

  // Infer sibling slot rarity automatically so Slot 2 & 3 autocomplete prioritizes the same rarity
  const inferredSiblingRarity = useMemo(() => {
    if (!activeCatalog) return "";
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
  }, [activeCatalog, slotQueries, focusedSlot]);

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
      // Prioritize same rarity as sibling slots automatically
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
  }, [focusedSlot, activeCatalog, slotQueries, combinedSeen, inferredSiblingRarity]);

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
  }, [indexedAugments, deferredListSearch, listGrade]);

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
      {/* Unified Champion, Live Status & Overlay Bar */}
      <div className="panel mayhem-top-bar">
        <div className="mayhem-champ-cluster">
          <ChampionPortrait
            name={championName}
            iconUrl={activeCatalog?.icon_url || currentChampionObj?.icon_url || ""}
            size="md"
          />
          <div className="mayhem-champ-meta">
            <div className="mayhem-champ-picker-row">
              <div className="mayhem-champ-dropdown-wrap" ref={champPopoverRef}>
                <button
                  id="mayhem-champion-selector-btn"
                  type="button"
                  className="mayhem-champ-select-btn"
                  style={{ alignItems: "center", gap: 5, padding: "2px 4px 2px 0" }}
                  onClick={() => setChampSearchOpen((o) => !o)}
                  aria-expanded={champSearchOpen}
                  title="Switch champion for live OP.GG augment rankings"
                >
                  <span className="mayhem-champ-name">{championName}</span>
                  <ChevronDown size={13} color="var(--text-muted)" />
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
                      {lvl}
                    </span>
                  );
                })}
              </div>

              <div
                id="mayhem-live-status-pill"
                className={`mayhem-live-pill ${liveGame?.in_game ? "mayhem-live-pill--active" : ""}`}
                style={{ padding: "2px 8px", fontSize: 11 }}
              >
                <Radio size={11} />
                {liveGame?.in_game ? (
                  <span>Live · Lv {liveGame.level}</span>
                ) : (
                  <span>Standby</span>
                )}
              </div>
            </div>

            {sameLiveChampion &&
              (liveGame?.build_archetype || (liveGame?.enemy_champions?.length ?? 0) > 0) && (
                <div className="field-hint" style={{ margin: 0, lineHeight: 1.25 }}>
                  {[
                    liveGame?.build_archetype
                      ? `Build: ${liveGame.build_archetype.replace(/_/g, " ").toUpperCase()}`
                      : "",
                    (liveGame?.enemy_champions?.length ?? 0) > 0
                      ? `vs ${liveGame?.enemy_tank_count ?? 0} Tank · ${
                          liveGame?.enemy_ranged_count ?? 0
                        } Poke · ${liveGame?.enemy_assassin_dive_count ?? 0} Dive`
                      : "",
                  ]
                    .filter(Boolean)
                    .join(" · ")}
                </div>
              )}
          </div>
        </div>

        <div className="mayhem-top-actions">
          <button
            id="mayhem-toggle-hud-btn"
            type="button"
            className={`btn ${overlayState?.visible ? "btn--emerald" : "btn--primary"}`}
            style={{ padding: "5px 10px", fontSize: 12 }}
            onClick={() => void handleToggleHudOverlay()}
            disabled={togglingOverlay}
            title="Keep League in Borderless Windowed so the always-on-top augment HUD appears automatically above augment cards without alt-tabbing."
          >
            {overlayState?.visible ? "HUD On" : "Overlay HUD"}
          </button>
          <button
            id="mayhem-sync-live-btn"
            type="button"
            className="btn btn--ghost"
            onClick={() => {
              void handleSyncLiveGame();
              void loadCatalog(championName, true);
            }}
            disabled={syncingLive || loadingCatalog}
            title="Sync live Riot Client match state and refresh OP.GG augment rankings"
          >
            <RefreshCw size={12} className={syncingLive || loadingCatalog ? "spin" : ""} />
            {syncingLive || loadingCatalog ? "Syncing..." : "Sync"}
          </button>
        </div>
      </div>

      {/* Main Split: Offer Evaluator + Full OP.GG Tier List */}
      <div className="panel mayhem-evaluator-panel">
        <div className="mayhem-offer-toolbar">
          <span className="field-hint" style={{ margin: 0 }}>
            {!evaluation ? "Enter offered augments or add below" : "Augment Offer"}
          </span>

          <div className="mayhem-offer-actions">
            {activeOffered.length > 0 && (
              <button
                id="mayhem-clear-slots-btn"
                type="button"
                className="btn btn--ghost"
                style={{ padding: "5px 10px", fontSize: 12 }}
                onClick={handleClearSlots}
                title="Clear offer slots (C)"
              >
                <RotateCcw size={12} /> Clear
              </button>
            )}
          </div>
        </div>

        {(evalError || overlayState?.last_scan_error) && (
          <div className="mayhem-error-strip" role="alert">
            <AlertTriangle size={13} style={{ flexShrink: 0 }} />
            <span>{evalError || overlayState?.last_scan_error}</span>
            {evalError && (
              <button
                type="button"
                className="mayhem-error-dismiss"
                onClick={() => setEvalError("")}
                aria-label="Dismiss error"
              >
                <X size={12} />
              </button>
            )}
          </div>
        )}

        {/* Instant Decision & Refresh Recommendation Banner */}
        {evaluation && (
          <div
            id="mayhem-verdict-banner"
            className={`mayhem-verdict-banner ${verdictToneClass}`}
            aria-live="polite"
          >
            <div className="mayhem-verdict-top">
              <div className="mayhem-verdict-main">
                <div className="mayhem-verdict-eyebrow">
                  <span>
                    {evaluation.should_refresh
                      ? "REFRESH"
                      : evaluation.recommended_pick
                      ? "LOCK IN"
                      : "SELECT"}
                  </span>
                  {evaluation.active_rarity !== "unknown" && (
                    <>
                      <span>·</span>
                      <span>{evaluation.active_rarity.toUpperCase()}</span>
                    </>
                  )}
                </div>
                <h2 id="mayhem-verdict-headline" className="mayhem-verdict-headline">
                  {evaluation.headline}
                </h2>
                <p className="mayhem-verdict-detail">{evaluation.detail}</p>
              </div>

              <div className="mayhem-verdict-kpis">
                <div className="mayhem-kpi-box">
                  <span className="mayhem-kpi-label">Upgrade %</span>
                  <span id="mayhem-kpi-upgrade" className="mayhem-kpi-val">
                    {evaluation.upgrade_probability_pct.toFixed(0)}%
                  </span>
                </div>
                <div className="mayhem-kpi-box">
                  <span className="mayhem-kpi-label">Unseen</span>
                  <span className="mayhem-kpi-val">
                    {evaluation.pool_remaining}
                    {evaluation.expected_strength_gain > 0 && (
                      <span className="mayhem-kpi-sub">
                        +{evaluation.expected_strength_gain.toFixed(1)}
                      </span>
                    )}
                  </span>
                </div>
              </div>
            </div>

            {evaluation.top_chase_targets.length > 0 && (
              <div className="mayhem-chase-row">
                <span className="kpi-label" style={{ whiteSpace: "nowrap" }}>
                  Chase:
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
                        title={`${t.name} (${t.grade} · ${t.strength_score}/100${
                          showDelta
                            ? ` · ${delta > 0 ? "+" : ""}${delta.toFixed(1)} vs ${(
                                t.base_strength_score ?? t.strength_score
                              ).toFixed(0)}`
                            : ""
                        })`}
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
            const actionClass = ev?.matched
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
                      const prevTimer = blurTimersRef.current[slotIdx];
                      if (prevTimer !== null) {
                        window.clearTimeout(prevTimer);
                        blurTimersRef.current[slotIdx] = null;
                      }
                      setFocusedSlot(slotIdx);
                      setHighlightIdx(0);
                    }}
                    onBlur={() => {
                      const prevTimer = blurTimersRef.current[slotIdx];
                      if (prevTimer !== null) {
                        window.clearTimeout(prevTimer);
                      }
                      blurTimersRef.current[slotIdx] = window.setTimeout(() => {
                        blurTimersRef.current[slotIdx] = null;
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
                    placeholder={`Slot ${slotIdx + 1} augment...`}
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
                              {sug.rarity !== "unknown" ? sug.rarity : "augment"} ·{" "}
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
                      <AugmentIcon name={ev.name} iconUrl={ev.icon_url} size={28} />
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
                                  title={`Context ${delta > 0 ? "+" : ""}${delta.toFixed(1)} vs base ${(
                                    ev.base_strength_score ?? ev.strength_score
                                  ).toFixed(0)}`}
                                >
                                  {delta > 0 ? `+${delta.toFixed(1)}` : delta.toFixed(1)}
                                </span>
                              )}
                            </div>
                          );
                        })()}
                      </div>
                    </div>

                    <p className="mayhem-slot-reason">{ev.reason}</p>

                    <div className="mayhem-slot-footer-btns">
                      <button
                        type="button"
                        className={`btn ${isBest ? "btn--emerald" : "btn--ghost"}`}
                        style={{ padding: "5px 10px", fontSize: 11.5, flex: 1 }}
                        disabled={!ev.matched}
                        title={
                          ev.matched
                            ? `Pick ${ev.name}`
                            : "Select a listed augment before picking"
                        }
                        onClick={() => handleCommitPicked(ev.name)}
                      >
                        <Check size={12} /> Pick
                      </button>
                      {refreshReady && (
                        <button
                          type="button"
                          className="btn btn--ghost"
                          style={{ padding: "5px 10px", fontSize: 11.5 }}
                          onClick={() => handleSlotRerolledInGame(slotIdx)}
                          title="Mark slot rerolled and clear"
                        >
                          <RefreshCw size={11} /> Rerolled
                        </button>
                      )}
                    </div>
                  </div>
                ) : (
                  <div className="mayhem-slot-placeholder">
                    <span>
                      {evaluating
                        ? "Evaluating..."
                        : `Press ${slotIdx + 1} or add from list`}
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
              <span className="kpi-label">Excluded ({combinedSeen.length}):</span>
              {pickedAugments.map((name) => (
                <span key={`p-${name}`} className="mayhem-history-chip mayhem-history-chip--picked">
                  <Check size={11} /> {name}
                  <button
                    type="button"
                    onClick={() => handleRemovePicked(name)}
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
                    onClick={() => handleRemoveSeen(name)}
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
      </div>

      {/* Full Searchable Live OP.GG Champion Augment Tier List */}
      <div className="panel mayhem-tierlist-panel">
        <div className="mayhem-tierlist-head">
          <h3 className="panel-title">
            Augments — {championName} ({filteredTierList.length})
          </h3>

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
              {(
                [
                  { id: "all", label: "All" },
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
                    <AugmentIcon name={aug.name} iconUrl={aug.icon_url} size={24} />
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
                      className={`btn btn--icon ${inSlot ? "btn--emerald" : "btn--ghost"}`}
                      style={{ padding: "4px 6px", flexShrink: 0 }}
                      onClick={() => handleAddFromTierList(aug)}
                      disabled={inSlot}
                      aria-label={
                        inSlot
                          ? `${aug.name} already in an offer slot`
                          : `Add ${aug.name} to an offered augment slot`
                      }
                      title={
                        inSlot
                          ? `${aug.name} is already in an offer slot`
                          : `Add ${aug.name} into an offered augment slot`
                      }
                    >
                      {inSlot ? <Check size={12} /> : <Plus size={12} />}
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
