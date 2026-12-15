import {
  Check,
  CheckCircle2,
  Dices,
  Flame,
  Plus,
  Radio,
  RefreshCw,
  RotateCcw,
  Search,
  ShieldCheck,
  Sparkles,
  X,
  Zap,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api } from "../lib/api";
import type {
  ChampionCatalogItem,
  EvaluatedAugmentOption,
  LiveGameState,
  MayhemAugmentEvaluation,
  MayhemAugmentsCatalogResponse,
  MayhemCatalogAugment,
} from "../types/draft";
import { ChampionPortrait } from "./ChampionPortrait";

interface MayhemInGameViewProps {
  liveGame: LiveGameState | null;
  suggestedChampion: string;
  championCatalog: ChampionCatalogItem[];
  onLiveGameUpdate: (live: LiveGameState) => void;
  onToast: (message: string, tone?: "info" | "success" | "warn") => void;
}

type RarityFilter = "auto" | "silver" | "gold" | "prismatic";
type ListRarityFilter = "all" | "silver" | "gold" | "prismatic";
type ListGradeFilter = "all" | "S+" | "S" | "A" | "low";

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
  const [failed, setFailed] = useState(false);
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
      onError={() => setFailed(true)}
    />
  );
}

export function MayhemInGameView({
  liveGame,
  suggestedChampion,
  championCatalog,
  onLiveGameUpdate,
  onToast,
}: MayhemInGameViewProps) {
  const [manualChampion, setManualChampion] = useState<string>("");
  const championName =
    manualChampion ||
    (liveGame?.in_game && liveGame.champion_name ? liveGame.champion_name : suggestedChampion || "Jinx");
  const [champSearchOpen, setChampSearchOpen] = useState(false);
  const [champQuery, setChampQuery] = useState("");

  const [catalog, setCatalog] = useState<MayhemAugmentsCatalogResponse | null>(null);
  const [loadingCatalog, setLoadingCatalog] = useState(false);
  const [syncingLive, setSyncingLive] = useState(false);

  // 3 in-game offer slots + independent per-slot refreshes
  const [slotQueries, setSlotQueries] = useState<[string, string, string]>(["", "", ""]);
  const [slotRefreshes, setSlotRefreshes] = useState<[boolean, boolean, boolean]>([true, true, true]);
  const [focusedSlot, setFocusedSlot] = useState<number | null>(null);
  const [highlightIdx, setHighlightIdx] = useState<number>(0);

  // Offer configuration & match history tracking (no-duplicate rule)
  const [rarity, setRarity] = useState<RarityFilter>("auto");
  const [commandLineHeadliner, setCommandLineHeadliner] = useState(false);
  const [pickedAugments, setPickedAugments] = useState<string[]>([]);
  const [seenAugments, setSeenAugments] = useState<string[]>([]);

  // Live deterministic non-LLM evaluation result
  const [rawEvaluation, setRawEvaluation] = useState<MayhemAugmentEvaluation | null>(null);
  const [evaluating, setEvaluating] = useState(false);

  // Full OP.GG Tier List filters
  const [listSearch, setListSearch] = useState("");
  const [listRarity, setListRarity] = useState<ListRarityFilter>("all");
  const [listGrade, setListGrade] = useState<ListGradeFilter>("all");

  const slotInputRefs = useRef<(HTMLInputElement | null)[]>([null, null, null]);
  const catalogReqRef = useRef(0);
  const evalReqRef = useRef(0);

  const loadCatalog = useCallback(
    async (champ: string, forceRefresh = false) => {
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

  // Auto-evaluate instantly via deterministic non-LLM math endpoint whenever slots or flags change
  useEffect(() => {
    if (!championName || activeOffered.length === 0) {
      return;
    }
    const reqId = ++evalReqRef.current;
    const timer = window.setTimeout(async () => {
      setEvaluating(true);
      try {
        // Align per-slot refresh flags with non-empty slot entries
        const offeredList: string[] = [];
        const refreshList: boolean[] = [];
        slotQueries.forEach((q, idx) => {
          const clean = q.trim();
          if (clean) {
            offeredList.push(clean);
            refreshList.push(slotRefreshes[idx]);
          }
        });
        const res = await api.evaluateMayhemAugments({
          champion_name: championName,
          offered: offeredList,
          rarity,
          refreshes_available: refreshList,
          already_seen: combinedSeen,
          command_line_headliner: commandLineHeadliner,
        });
        if (reqId !== evalReqRef.current) return;
        setRawEvaluation(res);
      } catch {
        // Keep previous evaluation on transient error
      } finally {
        if (reqId === evalReqRef.current) {
          setEvaluating(false);
        }
      }
    }, 55);

    return () => window.clearTimeout(timer);
  }, [
    championName,
    activeOffered.length,
    slotQueries,
    slotRefreshes,
    rarity,
    combinedSeen,
    commandLineHeadliner,
  ]);

  const handleSyncLiveGame = useCallback(async () => {
    setSyncingLive(true);
    try {
      const res = await api.getMayhemLiveGame();
      onLiveGameUpdate(res.live_game);
      if (res.live_game.in_game && res.live_game.champion_name) {
        setManualChampion("");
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

  const handleSelectChampion = useCallback((name: string) => {
    setManualChampion(name);
    setChampSearchOpen(false);
    setChampQuery("");
    setSlotQueries(["", "", ""]);
    setSlotRefreshes([true, true, true]);
    setPickedAugments([]);
    setSeenAugments([]);
    setRawEvaluation(null);
  }, []);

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
    if (slotIdx < 2) {
      window.setTimeout(() => {
        const nextInput = slotInputRefs.current[slotIdx + 1];
        if (nextInput && !nextInput.value.trim()) {
          nextInput.focus();
        }
      }, 25);
    }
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
      if (oldName) {
        setSeenAugments((prev) => (prev.includes(oldName) ? prev : [...prev, oldName]));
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
      window.setTimeout(() => {
        slotInputRefs.current[slotIdx]?.focus();
      }, 20);
      if (oldName) {
        onToast(`Marked "${oldName}" seen & Slot ${slotIdx + 1} refresh used — enter new card`, "info");
      }
    },
    [slotQueries, onToast]
  );

  const handleCommitPicked = useCallback(
    (pickedName: string) => {
      const cleanPicked = pickedName.trim();
      if (!cleanPicked) return;
      setPickedAugments((prev) => (prev.includes(cleanPicked) ? prev : [...prev, cleanPicked]));
      const others = slotQueries
        .map((q) => q.trim())
        .filter((q) => q && q.toLowerCase() !== cleanPicked.toLowerCase());
      if (others.length > 0) {
        setSeenAugments((prev) => {
          const merged = new Set(prev);
          others.forEach((o) => merged.add(o));
          return Array.from(merged);
        });
      }
      setSlotQueries(["", "", ""]);
      setSlotRefreshes([true, true, true]);
      setRawEvaluation(null);
      onToast(`Locked in "${cleanPicked}" — slots reset for your next augment level!`, "success");
    },
    [slotQueries, onToast]
  );

  const handleRollRandomThree = useCallback(() => {
    if (!catalog || catalog.augments.length === 0) return;
    const seenLower = new Set(combinedSeen.map((s) => s.toLowerCase()));
    const targetRarity =
      rarity === "auto"
        ? (["gold", "prismatic", "silver"] as const).find(
            (r) => (catalog.counts_by_rarity[r] || 0) >= 3
          ) || "all"
        : rarity;
    const pool = catalog.augments.filter(
      (a) =>
        (targetRarity === "all" || a.rarity === targetRarity) &&
        !seenLower.has(a.name.toLowerCase())
    );
    const sourcePool = pool.length >= 3 ? pool : catalog.augments;
    const shuffled = [...sourcePool].sort(() => Math.random() - 0.5).slice(0, 3);
    if (shuffled.length === 3) {
      setSlotQueries([shuffled[0].name, shuffled[1].name, shuffled[2].name]);
      setSlotRefreshes([true, true, true]);
      onToast(
        `Rolled 3 sample ${targetRarity === "all" ? "" : `${targetRarity} `}augments for ${championName}`,
        "info"
      );
    }
  }, [catalog, combinedSeen, rarity, championName, onToast]);

  const handleAddFromTierList = useCallback(
    (aug: MayhemCatalogAugment) => {
      setSlotQueries((prev) => {
        // Avoid duplicates across the 3 slots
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
    },
    []
  );

  const handleClearSlots = useCallback(() => {
    setSlotQueries(["", "", ""]);
    setSlotRefreshes([true, true, true]);
    setRawEvaluation(null);
  }, []);

  const handleResetMatch = useCallback(() => {
    setPickedAugments([]);
    setSeenAugments([]);
    setSlotQueries(["", "", ""]);
    setSlotRefreshes([true, true, true]);
    setRawEvaluation(null);
    onToast("Cleared match seen/picked history.", "info");
  }, [onToast]);

  // Map evaluated options back to their original 0..2 screen slot indices
  const evalBySlot = useMemo(() => {
    const map = new Map<number, EvaluatedAugmentOption>();
    if (!evaluation) return map;
    // Match each non-empty original slot index to the corresponding option
    const nonEmptyIndices: number[] = [];
    slotQueries.forEach((q, idx) => {
      if (q.trim()) nonEmptyIndices.push(idx);
    });
    for (const opt of evaluation.ranked_options) {
      const realIdx = nonEmptyIndices[opt.slot_index] ?? opt.slot_index;
      map.set(realIdx, opt);
    }
    return map;
  }, [evaluation, slotQueries]);

  // Autocomplete candidates for the currently focused slot
  const slotSuggestions = useMemo(() => {
    if (focusedSlot === null || !catalog) return [];
    const q = slotQueries[focusedSlot].trim().toLowerCase();
    const otherSlots = new Set(
      slotQueries
        .filter((_, idx) => idx !== focusedSlot)
        .map((s) => s.trim().toLowerCase())
        .filter(Boolean)
    );
    const seenLower = new Set(combinedSeen.map((s) => s.toLowerCase()));

    const pool = catalog.augments.filter((a) => {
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
    // Prioritize prefix matches before substring matches, then OP.GG tier order
    if (q) {
      pool.sort((a, b) => {
        const ap = a.name.toLowerCase().startsWith(q) ? 0 : 1;
        const bp = b.name.toLowerCase().startsWith(q) ? 0 : 1;
        if (ap !== bp) return ap - bp;
        return a.tier - b.tier || b.strength_score - a.strength_score;
      });
    }
    return pool.slice(0, 8);
  }, [focusedSlot, catalog, slotQueries, rarity, combinedSeen]);

  // Filtered full OP.GG tier list
  const filteredTierList = useMemo(() => {
    if (!catalog) return [];
    const q = listSearch.trim().toLowerCase();
    return catalog.augments.filter((a) => {
      if (listRarity !== "all" && a.rarity !== listRarity) return false;
      if (listGrade === "S+" && a.grade !== "S+") return false;
      if (listGrade === "S" && a.grade !== "S") return false;
      if (listGrade === "A" && a.grade !== "A") return false;
      if (listGrade === "low" && !["B", "C", "D"].includes(a.grade)) return false;
      if (q && !a.name.toLowerCase().includes(q) && !a.description.toLowerCase().includes(q)) {
        return false;
      }
      return true;
    });
  }, [catalog, listSearch, listRarity, listGrade]);

  const filteredChampions = useMemo(() => {
    const q = champQuery.trim().toLowerCase();
    if (!q) return championCatalog.slice(0, 24);
    return championCatalog
      .filter((c) => c.name.toLowerCase().includes(q) || c.key.toLowerCase().includes(q))
      .slice(0, 24);
  }, [championCatalog, champQuery]);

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
    <section id="mayhem-ingame-workspace" className="mayhem-workspace" aria-label="ARAM Mayhem In-Game Augment Advisor">
      {/* Top Champion + Live Match Bar */}
      <div className="panel mayhem-top-bar">
        <div className="mayhem-champ-cluster">
          <ChampionPortrait
            name={championName}
            iconUrl={catalog?.icon_url || currentChampionObj?.icon_url || ""}
            size="lg"
          />
          <div className="mayhem-champ-meta">
            <div className="mayhem-eyebrow-row">
              <span className="mode-badge mode-badge--mayhem">ARAM: MAYHEM · IN-GAME AUGMENTS</span>
              <span className="meta-pill meta-pill--emerald">
                <Zap size={11} /> Zero-LLM · Instant OP.GG Math
              </span>
              <span className="meta-pill">
                {formatDataSource(catalog?.data_source)}
                {catalog ? ` (${catalog.total_count} Augments)` : ""}
              </span>
            </div>

            <div className="mayhem-champ-picker-row">
              <div className="mayhem-champ-dropdown-wrap">
                <button
                  id="mayhem-champion-selector-btn"
                  type="button"
                  className="mayhem-champ-select-btn"
                  onClick={() => setChampSearchOpen((o) => !o)}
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
                        placeholder="Search any champion..."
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

      {/* Main Split: Offer Evaluator (Top/Full) + Full OP.GG Tier List */}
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
                  ? "Auto"
                  : `${r[0].toUpperCase()}${r.slice(1)}${
                      catalog?.counts_by_rarity[r] ? ` (${catalog.counts_by_rarity[r]})` : ""
                    }`}
              </button>
            ))}
          </div>

          <div className="mayhem-offer-actions">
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
              id="mayhem-roll-random-btn"
              type="button"
              className="btn btn--ghost"
              style={{ padding: "5px 10px", fontSize: 12 }}
              onClick={handleRollRandomThree}
              disabled={!catalog || catalog.augments.length < 3}
              title="Draw 3 random unseen augments to test instant OP.GG pick & refresh advice"
            >
              <Dices size={13} /> Roll Random 3 (Test)
            </button>
            <button
              id="mayhem-clear-slots-btn"
              type="button"
              className="btn btn--ghost"
              style={{ padding: "5px 10px", fontSize: 12 }}
              onClick={handleClearSlots}
              disabled={activeOffered.length === 0}
            >
              <RotateCcw size={12} /> Clear
            </button>
          </div>
        </div>

        {/* Instant Decision & Refresh Recommendation Hero Banner */}
        {evaluation ? (
          <div id="mayhem-verdict-banner" className={`mayhem-verdict-banner ${verdictToneClass}`} aria-live="polite">
            <div className="mayhem-verdict-main">
              <div className="mayhem-verdict-eyebrow">
                <span>
                  {evaluation.should_refresh ? "REFRESH RECOMMENDED" : "KEEP & LOCK IN"}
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
                  {evaluation.pool_remaining}
                  {evaluation.expected_strength_gain > 0
                    ? ` (+${evaluation.expected_strength_gain.toFixed(1)})`
                    : ""}
                </span>
              </div>
            </div>

            {evaluation.top_chase_targets.length > 0 && (
              <div className="mayhem-chase-row">
                <span className="kpi-label" style={{ whiteSpace: "nowrap" }}>
                  Top Unseen Chase Targets:
                </span>
                <div className="mayhem-chase-chips">
                  {evaluation.top_chase_targets.map((t) => (
                    <button
                      key={t.name}
                      type="button"
                      className="mayhem-chase-chip"
                      onClick={() => {
                        const found = catalog?.augments.find(
                          (a) => a.name.toLowerCase() === t.name.toLowerCase()
                        );
                        if (found) handleAddFromTierList(found);
                      }}
                      title={`${t.name} (${t.grade} · Strength ${t.strength_score}/100) — click to test in an offer slot`}
                    >
                      <AugmentIcon name={t.name} iconUrl={t.icon_url} size={18} />
                      <span className={gradeClass(t.grade)}>{t.grade}</span>
                      <span>{t.name}</span>
                    </button>
                  ))}
                </div>
              </div>
            )}
          </div>
        ) : (
          <div className="mayhem-empty-verdict">
            <Sparkles size={16} color="var(--gold-bright)" />
            <div>
              <strong>Type your 3 offered augments below (2+ letters) or click any card in the OP.GG Tier List.</strong>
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
            const isBest = ev?.rank === 1;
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
                    {ev && (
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
                      if (focusedSlot !== slotIdx || slotSuggestions.length === 0) return;
                      if (e.key === "ArrowDown") {
                        e.preventDefault();
                        setHighlightIdx((i) => (i + 1) % slotSuggestions.length);
                      } else if (e.key === "ArrowUp") {
                        e.preventDefault();
                        setHighlightIdx((i) => (i - 1 + slotSuggestions.length) % slotSuggestions.length);
                      } else if (e.key === "Enter") {
                        e.preventDefault();
                        const pick = slotSuggestions[highlightIdx] || slotSuggestions[0];
                        if (pick) handlePickSuggestion(slotIdx, pick);
                      } else if (e.key === "Escape") {
                        setFocusedSlot(null);
                      }
                    }}
                    placeholder={`Type Slot ${slotIdx + 1} augment...`}
                    autoComplete="off"
                  />

                  {focusedSlot === slotIdx && slotSuggestions.length > 0 && (
                    <div className="mayhem-autocomplete-menu" role="listbox">
                      {slotSuggestions.map((sug, sIdx) => (
                        <button
                          key={`${sug.id}-${sug.name}`}
                          type="button"
                          role="option"
                          aria-selected={sIdx === highlightIdx}
                          className={`mayhem-autocomplete-item ${
                            sIdx === highlightIdx ? "mayhem-autocomplete-item--active" : ""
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
                          <span className={gradeClass(ev.grade)}>{ev.grade}</span>
                          {ev.rarity !== "unknown" && (
                            <span className={rarityClass(ev.rarity)}>{ev.rarity}</span>
                          )}
                        </div>
                        <div className="mayhem-slot-metrics">
                          <span>Strength {ev.strength_score.toFixed(0)}/100</span>
                          {ev.pool_rank > 0 && (
                            <span>
                              · #{ev.pool_rank}/{ev.pool_total}
                            </span>
                          )}
                          <span>· Top {Math.max(1, Math.round(100 - ev.percentile))}%</span>
                        </div>
                      </div>
                    </div>

                    <div className={`mayhem-slot-action-tag mayhem-slot-action-tag--${ev.slot_action.toLowerCase()}`}>
                      {ev.slot_action === "LOCK_IN" && (
                        <>
                          <CheckCircle2 size={12} /> BEST PICK — LOCK IN
                        </>
                      )}
                      {ev.slot_action === "KEEP_BACKUP" && (
                        <>
                          <ShieldCheck size={12} /> HOLD SAFE AS BACKUP
                        </>
                      )}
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
                        : `Enter offered augment #${slotIdx + 1} or click "+ Slot" below`}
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
                    onClick={() => setPickedAugments((prev) => prev.filter((x) => x !== name))}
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
                    onClick={() => setSeenAugments((prev) => prev.filter((x) => x !== name))}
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

        {loadingCatalog && !catalog ? (
          <div className="empty-state">
            <p>Loading live OP.GG ARAM: Mayhem augments for {championName}...</p>
          </div>
        ) : filteredTierList.length === 0 ? (
          <div className="empty-state">
            <p>No augments match your current filter.</p>
          </div>
        ) : (
          <div id="mayhem-tierlist-grid" className="mayhem-tierlist-grid">
            {filteredTierList.slice(0, 72).map((aug) => {
              const inSlot = slotQueries.some(
                (q) => q.trim().toLowerCase() === aug.name.toLowerCase()
              );
              const alreadyDone = combinedSeen.some(
                (s) => s.toLowerCase() === aug.name.toLowerCase()
              );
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
        )}
      </div>
    </section>
  );
}
