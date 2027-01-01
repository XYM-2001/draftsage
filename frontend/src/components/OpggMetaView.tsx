import {
  AlertTriangle,
  Check,
  ChevronDown,
  ChevronRight,
  Copy,
  Layers,
  RefreshCw,
  Search,
  X,
} from "lucide-react";
import {
  Fragment,
  memo,
  useCallback,
  useDeferredValue,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react";
import type { OpggMetaResponse } from "../types/draft";
import { ChampionPortrait } from "./ChampionPortrait";

type MetaRowData = OpggMetaResponse["champions"][number];

interface OpggMetaViewProps {
  meta: OpggMetaResponse | null;
  loading: boolean;
  error?: string;
  unavailableNames: Set<string>;
  hidePersonalForm?: boolean;
  toolbarLeading?: ReactNode;
  onRefresh: () => void;
  onCopyChampion: (name: string) => boolean | void | Promise<boolean | void>;
  onInspectAugments?: (championName: string) => void;
}

type DamageFilter = "ALL" | "AD" | "AP" | "MIXED" | "UTILITY";
type SortKey = "win_rate_rank" | "win_rate" | "pick_rate" | "ban_rate" | "tier";

const AUGMENT_TIER_GRADES = ["S+", "S", "A", "B", "C", "D"];
const AUGMENT_TIER_CLS = ["splus", "s", "a", "b", "c", "d"];

function normalizeDelta(value: number): number {
  return Math.abs(value) < 0.05 ? 0 : value;
}

interface OpggMetaRowProps {
  row: MetaRowData;
  taken: boolean;
  canExpand: boolean;
  isExpanded: boolean;
  isCopied: boolean;
  isAramMode: boolean;
  isMayhemMode: boolean;
  showContextCol: boolean;
  hidePersonalForm: boolean;
  colSpan: number;
  onToggleExpand: (championName: string) => void;
  onCopy: (name: string) => void;
  onFilterOpponent: (opponent: string) => void;
  onInspectAugments?: (championName: string) => void;
}

const OpggMetaRow = memo(function OpggMetaRow({
  row,
  taken,
  canExpand,
  isExpanded,
  isCopied,
  isAramMode,
  isMayhemMode,
  showContextCol,
  hidePersonalForm,
  colSpan,
  onToggleExpand,
  onCopy,
  onFilterOpponent,
  onInspectAugments,
}: OpggMetaRowProps) {
  const dmgUpper = (row.damage_type || "").toUpperCase();
  const dmgLabel = dmgUpper === "MIXED" ? "MIX" : dmgUpper === "UTILITY" ? "UTIL" : dmgUpper;

  return (
    <Fragment>
      <tr
        className={`${canExpand ? "meta-row-clickable" : ""} ${taken ? "meta-row--taken" : ""} ${
          isExpanded ? "meta-row--expanded" : ""
        }`}
        onClick={canExpand ? () => onToggleExpand(row.champion_name) : undefined}
      >
        <td className="mono">
          <div style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
            {canExpand ? (
              isExpanded ? (
                <ChevronDown size={13} />
              ) : (
                <ChevronRight size={13} />
              )
            ) : (
              <span style={{ width: 13, display: "inline-block" }} aria-hidden="true" />
            )}
            <span className={`meta-rank-num ${row.win_rate_rank <= 3 ? "meta-rank-num--top" : ""}`}>
              {row.win_rate_rank}
            </span>
          </div>
        </td>
        <td>
          <div style={{ display: "flex", alignItems: "center", gap: 9 }}>
            <ChampionPortrait name={row.champion_name} iconUrl={row.icon_url} size="sm" />
            <div>
              <div style={{ fontWeight: 600, fontSize: 13, display: "flex", alignItems: "center", gap: 6 }}>
                <span>{row.champion_name}</span>
                {dmgUpper && (
                  <span className={`dmg-cue dmg-cue--${dmgUpper.toLowerCase()}`}>{dmgLabel}</span>
                )}
                {taken && <span className="taken-tag">{isAramMode ? "Ally Pick" : "Taken/Banned"}</span>}
              </div>
              {row.games != null && row.games > 0 && (
                <div className="field-hint mono">{row.games.toLocaleString()}g</div>
              )}
            </div>
          </div>
        </td>
        <td>
          <span
            className={`mono ${
              row.win_rate >= 52.0
                ? "kpi-value--pos"
                : row.win_rate < 50.0
                ? "kpi-value--neg"
                : ""
            }`}
            style={{ fontWeight: 700, fontVariantNumeric: "tabular-nums" }}
          >
            {row.win_rate.toFixed(2)}%
          </span>
        </td>
        <td className="mono">{row.pick_rate.toFixed(1)}%</td>
        {!isAramMode && <td className="mono">{row.ban_rate.toFixed(1)}%</td>}
        <td>
          <span className="tier-muted-pill">T{row.tier}</span>
        </td>
        <td className="mono" style={{ fontSize: 11.5 }}>
          {!hidePersonalForm && row.personal_games > 0 && row.personal_win_rate != null ? (
            <span style={{ color: "var(--gold-bright)" }}>
              {row.personal_win_rate}% ({row.personal_games}g)
            </span>
          ) : (
            <span style={{ color: "var(--text-muted)" }}>—</span>
          )}
        </td>
        {showContextCol && (
          <td style={{ fontSize: 11.5, color: "var(--text-secondary)", maxWidth: 210 }}>
            {isMayhemMode
              ? (row.top_augments || []).slice(0, 2).map((a) => a.name).join(" · ") || "Augment flex"
              : row.strong_against.slice(0, 2).map((e) => `${e.opponent} ${e.win_rate}%`).join(", ") || "—"}
          </td>
        )}
        <td onClick={(e) => e.stopPropagation()}>
          <div style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
            {isMayhemMode && onInspectAugments && (
              <button
                type="button"
                className="btn btn--ghost btn--icon"
                onClick={() => onInspectAugments(row.champion_name)}
                title={`Inspect augments for ${row.champion_name}`}
                aria-label={`Inspect augments for ${row.champion_name}`}
              >
                <Layers size={13} />
              </button>
            )}
            <button
              type="button"
              className="btn btn--ghost btn--icon"
              onClick={() => onCopy(row.champion_name)}
              title={`Copy ${row.champion_name}`}
              aria-label={`Copy ${row.champion_name}`}
            >
              {isCopied ? <Check size={13} color="var(--emerald)" /> : <Copy size={13} />}
            </button>
          </div>
        </td>
      </tr>
      {canExpand && isExpanded && (
        <tr className="meta-detail-row">
          <td colSpan={colSpan}>
            {isMayhemMode ? (
              <div className="meta-detail-inner">
                <div className="meta-detail-header">
                  <strong>Top Augments — {row.champion_name}</strong>
                  {onInspectAugments && (
                    <button
                      type="button"
                      className="btn btn--primary"
                      style={{ padding: "4px 10px", fontSize: 11.5 }}
                      onClick={() => onInspectAugments(row.champion_name)}
                    >
                      <Layers size={12} /> Inspect Augments
                    </button>
                  )}
                </div>
                <div className="meta-aug-grid">
                  {(row.top_augments || []).length > 0 ? (
                    (row.top_augments || []).map((aug) => {
                      const tIdx = Math.max(0, Math.min(5, aug.tier ?? 2));
                      return (
                        <div key={`${row.champion_name}-${aug.name}`} className="meta-aug-card">
                          <div className="meta-aug-card-head">
                            <span className={`aug-grade aug-grade--${AUGMENT_TIER_CLS[tIdx]}`}>
                              {AUGMENT_TIER_GRADES[tIdx]}
                            </span>
                            <strong>{aug.name}</strong>
                          </div>
                          {aug.description && <p>{aug.description}</p>}
                        </div>
                      );
                    })
                  ) : (
                    <span className="field-hint">
                      Open Augments to view the full tier list.
                    </span>
                  )}
                </div>
              </div>
            ) : (
              <div className="meta-detail-cols">
                <div className="meta-detail-col">
                  <h4 style={{ color: "var(--emerald)" }}>Strong Against</h4>
                  <div className="meta-chip-list">
                    {row.strong_against.length > 0 ? (
                      row.strong_against.slice(0, 6).map((m) => {
                        const delta = normalizeDelta(m.delta);
                        return (
                          <button
                            key={`s-${m.opponent}`}
                            type="button"
                            className="meta-matchup-chip meta-matchup-chip--good"
                            onClick={() => onFilterOpponent(m.opponent)}
                            title={`Filter table to ${m.opponent}`}
                          >
                            <Search size={10} aria-hidden="true" />
                            <span>{m.opponent}</span>
                            <span className="mono">{m.win_rate.toFixed(1)}%</span>
                            {delta !== 0 && (
                              <span className="mono">
                                {delta > 0 ? `+${delta.toFixed(1)}` : delta.toFixed(1)}
                              </span>
                            )}
                          </button>
                        );
                      })
                    ) : (
                      <span className="field-hint">No counter data.</span>
                    )}
                  </div>
                </div>

                <div className="meta-detail-col">
                  <h4 style={{ color: "#fca5a5" }}>Weak Against</h4>
                  <div className="meta-chip-list">
                    {row.weak_against.length > 0 ? (
                      row.weak_against.slice(0, 6).map((m) => {
                        const delta = normalizeDelta(m.delta);
                        return (
                          <button
                            key={`w-${m.opponent}`}
                            type="button"
                            className="meta-matchup-chip meta-matchup-chip--bad"
                            onClick={() => onFilterOpponent(m.opponent)}
                            title={`Filter table to ${m.opponent}`}
                          >
                            <Search size={10} aria-hidden="true" />
                            <span>{m.opponent}</span>
                            <span className="mono">{m.win_rate.toFixed(1)}%</span>
                            {delta !== 0 && (
                              <span className="mono">
                                {delta > 0 ? `+${delta.toFixed(1)}` : delta.toFixed(1)}
                              </span>
                            )}
                          </button>
                        );
                      })
                    ) : (
                      <span className="field-hint">No weak matchup data.</span>
                    )}
                  </div>
                </div>

                <div className="meta-detail-col">
                  <h4 style={{ color: "var(--gold-bright)" }}>Best Synergies</h4>
                  <div className="meta-chip-list">
                    {row.synergies.length > 0 ? (
                      row.synergies.slice(0, 6).map((syn) => {
                        const delta = normalizeDelta(syn.synergy_delta);
                        return (
                          <button
                            key={`y-${syn.ally}`}
                            type="button"
                            className="meta-matchup-chip meta-matchup-chip--syn"
                            onClick={() => onCopy(syn.ally)}
                            title={`Copy ${syn.ally}`}
                          >
                            <Copy size={10} aria-hidden="true" />
                            <span>{syn.ally}</span>
                            <span className="mono">{syn.win_rate.toFixed(1)}%</span>
                            {delta !== 0 && (
                              <span className="mono">
                                {delta > 0 ? `+${delta.toFixed(1)}` : delta.toFixed(1)}
                              </span>
                            )}
                          </button>
                        );
                      })
                    ) : (
                      <span className="field-hint">No synergy data.</span>
                    )}
                  </div>
                </div>
              </div>
            )}
          </td>
        </tr>
      )}
    </Fragment>
  );
});

export const OpggMetaView = memo(function OpggMetaView({
  meta,
  loading,
  error = "",
  unavailableNames,
  hidePersonalForm = false,
  toolbarLeading,
  onRefresh,
  onCopyChampion,
  onInspectAugments,
}: OpggMetaViewProps) {
  const scopeKey = `${meta?.game_mode || ""}:${meta?.role || ""}`;
  const [lastScopeKey, setLastScopeKey] = useState(scopeKey);
  const [copied, setCopied] = useState<string>("");
  const [searchQuery, setSearchQuery] = useState("");
  const deferredSearchQuery = useDeferredValue(searchQuery);
  const [dmgFilter, setDmgFilter] = useState<DamageFilter>("ALL");
  const [hideTaken, setHideTaken] = useState(false);
  const [sortKey, setSortKey] = useState<SortKey>("win_rate_rank");
  const [sortDir, setSortDir] = useState<"asc" | "desc">("asc");
  const [expandedChamp, setExpandedChamp] = useState<string | null>(null);
  const copyTimerRef = useRef<number | null>(null);

  if (scopeKey !== lastScopeKey) {
    setLastScopeKey(scopeKey);
    setSearchQuery("");
    setDmgFilter("ALL");
    setHideTaken(false);
    setSortKey("win_rate_rank");
    setSortDir("asc");
    setExpandedChamp(null);
  }

  useEffect(() => {
    return () => {
      if (copyTimerRef.current !== null) {
        window.clearTimeout(copyTimerRef.current);
      }
    };
  }, []);

  const handleCopy = useCallback(
    (name: string) => {
      void Promise.resolve(onCopyChampion(name))
        .then((ok) => {
          if (ok !== true) return;
          setCopied(name);
          if (copyTimerRef.current !== null) {
            window.clearTimeout(copyTimerRef.current);
          }
          copyTimerRef.current = window.setTimeout(() => {
            setCopied((prev) => (prev === name ? "" : prev));
            copyTimerRef.current = null;
          }, 1500);
        })
        .catch(() => {
          // Do not show copied state if clipboard copy failed
        });
    },
    [onCopyChampion]
  );

  const handleToggleExpand = useCallback((championName: string) => {
    setExpandedChamp((prev) => (prev === championName ? null : championName));
  }, []);

  const handleFilterOpponent = useCallback((opponent: string) => {
    setSearchQuery(opponent);
  }, []);

  const handleToggleSort = (key: SortKey) => {
    if (sortKey === key) {
      setSortDir((prev) => (prev === "asc" ? "desc" : "asc"));
    } else {
      setSortKey(key);
      setSortDir(key === "win_rate_rank" || key === "tier" ? "asc" : "desc");
    }
  };

  const indexedRows = useMemo(() => {
    if (!meta) return [];
    return meta.champions.map((row) => ({
      row,
      nameLow: row.champion_name.toLowerCase(),
      keyLow: (row.champion_key || "").toLowerCase(),
      dmgUpper: (row.damage_type || "").toUpperCase(),
    }));
  }, [meta]);

  const filteredChampions = useMemo(() => {
    const q = deferredSearchQuery.trim().toLowerCase();
    const list = indexedRows.filter((entry) => {
      if (hideTaken && unavailableNames.has(entry.nameLow)) return false;
      if (dmgFilter !== "ALL" && entry.dmgUpper !== dmgFilter) return false;
      if (q && !entry.nameLow.includes(q) && !entry.keyLow.includes(q)) {
        return false;
      }
      return true;
    });
    const dir = sortDir === "asc" ? 1 : -1;
    list.sort((a, b) => {
      const av = a.row[sortKey] ?? 0;
      const bv = b.row[sortKey] ?? 0;
      if (av !== bv) return (av - bv) * dir;
      return a.row.win_rate_rank - b.row.win_rate_rank;
    });
    return list;
  }, [indexedRows, deferredSearchQuery, dmgFilter, hideTaken, unavailableNames, sortKey, sortDir]);

  if (!meta) {
    if (loading) {
      return (
        <div className="loading-state">
          <div className="spinner" />
          <span>Loading meta...</span>
        </div>
      );
    }
    return (
      <div className="empty-state" role="alert">
        <AlertTriangle size={18} color="#fca5a5" />
        <p>{error || "Could not load OP.GG meta leaderboard."}</p>
        <button
          id="opgg-meta-retry-btn"
          type="button"
          className="btn btn--primary"
          style={{ padding: "5px 12px", fontSize: 12 }}
          onClick={onRefresh}
        >
          <RefreshCw size={12} /> Retry
        </button>
      </div>
    );
  }

  const dataSource = meta.data_source || meta.champions[0]?.data_source || "offline_meta_snapshot";
  const isAramMode = meta.game_mode === "aram" || meta.game_mode === "aram_mayhem" || meta.role === "ARAM";
  const isMayhemMode = meta.game_mode === "aram_mayhem";
  const showContextCol = isMayhemMode || !isAramMode;
  const sourceLabel =
    dataSource === "opgg_mcp"
      ? "Live"
      : dataSource === "opgg_cached"
      ? "Cached"
      : "Offline";
  const hasFilters = Boolean(searchQuery.trim() || dmgFilter !== "ALL" || hideTaken);
  const colSpan = (isAramMode ? 7 : 8) + (showContextCol ? 1 : 0);

  const sortArrow = (key: SortKey) => {
    if (sortKey !== key) return "";
    return sortDir === "asc" ? " ▲" : " ▼";
  };

  const ariaSort = (key: SortKey): "ascending" | "descending" | "none" => {
    if (sortKey !== key) return "none";
    return sortDir === "asc" ? "ascending" : "descending";
  };

  return (
    <div className="meta-view">
      {error && (
        <div className="meta-error-banner" role="alert">
          <div className="meta-error-banner-text">
            <AlertTriangle size={14} style={{ flexShrink: 0 }} />
            <span>{error}</span>
          </div>
          <button
            type="button"
            className="btn btn--ghost"
            style={{ padding: "3px 9px", fontSize: 11.5 }}
            onClick={onRefresh}
            disabled={loading}
          >
            <RefreshCw size={11} className={loading ? "spin" : ""} /> Retry
          </button>
        </div>
      )}

      {/* Single Compact Filter & Toolbar Row */}
      <div className="meta-search-row">
        <div className="meta-toolbar-left">
          {toolbarLeading}
          <div className="meta-search-box">
            <Search size={13} className="meta-search-icon" />
            <input
              id="opgg-meta-search"
              type="text"
              className="meta-search-input"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Search champion..."
              aria-label="Search OP.GG champions"
            />
            {searchQuery && (
              <button
                type="button"
                className="meta-search-clear"
                onClick={() => setSearchQuery("")}
                aria-label="Clear search"
              >
                <X size={12} />
              </button>
            )}
          </div>
        </div>

        <div className="meta-toolbar-right">
          <div className="filter-pills">
            {(["ALL", "AD", "AP", "MIXED", "UTILITY"] as DamageFilter[]).map((df) => (
              <button
                key={df}
                type="button"
                className={`pill-btn ${dmgFilter === df ? "pill-btn--active" : ""}`}
                onClick={() => setDmgFilter(df)}
              >
                {df === "ALL" ? "All" : df === "MIXED" ? "MIX" : df === "UTILITY" ? "UTIL" : df}
              </button>
            ))}
            {unavailableNames.size > 0 && (
              <button
                type="button"
                className={`pill-btn ${hideTaken ? "pill-btn--gold" : ""}`}
                onClick={() => setHideTaken((v) => !v)}
                title="Hide champions already picked or banned"
              >
                Avail
              </button>
            )}
          </div>

          <span
            className="rec-engine-status"
            title={`${meta.ranking_priority === "win_rate" ? "WR > Tier" : "Tier"}${
              !isAramMode ? ` · Min ${meta.min_pick_rate}% PR` : ""
            }`}
          >
            {hasFilters ? `${filteredChampions.length}/${meta.count}` : meta.count} · {sourceLabel}
          </span>

          <button
            type="button"
            className="btn btn--ghost btn--icon"
            onClick={onRefresh}
            disabled={loading}
            aria-busy={loading || undefined}
            aria-label="Refresh OP.GG meta"
            title="Refresh meta"
          >
            <RefreshCw size={12} className={loading ? "spin" : ""} />
          </button>
        </div>
      </div>

      <div className={`meta-table-wrap ${loading ? "meta-table-wrap--refreshing" : ""}`}>
        {filteredChampions.length === 0 ? (
          <div className="empty-state" style={{ padding: "28px 16px", display: "grid", gap: 8, justifyItems: "center" }}>
            <p style={{ margin: 0 }}>No champions match the current filter.</p>
            <button
              type="button"
              className="btn btn--ghost"
              style={{ padding: "4px 10px", fontSize: 12 }}
              onClick={() => {
                setSearchQuery("");
                setDmgFilter("ALL");
                setHideTaken(false);
              }}
            >
              Reset Filters
            </button>
          </div>
        ) : (
          <table className="meta-table">
            <thead>
              <tr>
                <th aria-sort={ariaSort("win_rate_rank")}>
                  <button
                    type="button"
                    className={`meta-sort-btn ${sortKey === "win_rate_rank" ? "meta-sort-btn--active" : ""}`}
                    onClick={() => handleToggleSort("win_rate_rank")}
                  >
                    #{sortArrow("win_rate_rank")}
                  </button>
                </th>
                <th>Champion</th>
                <th aria-sort={ariaSort("win_rate")}>
                  <button
                    type="button"
                    className={`meta-sort-btn ${sortKey === "win_rate" ? "meta-sort-btn--active" : ""}`}
                    onClick={() => handleToggleSort("win_rate")}
                  >
                    WR{sortArrow("win_rate")}
                  </button>
                </th>
                <th aria-sort={ariaSort("pick_rate")}>
                  <button
                    type="button"
                    className={`meta-sort-btn ${sortKey === "pick_rate" ? "meta-sort-btn--active" : ""}`}
                    onClick={() => handleToggleSort("pick_rate")}
                  >
                    Pick %{sortArrow("pick_rate")}
                  </button>
                </th>
                {!isAramMode && (
                  <th aria-sort={ariaSort("ban_rate")}>
                    <button
                      type="button"
                      className={`meta-sort-btn ${sortKey === "ban_rate" ? "meta-sort-btn--active" : ""}`}
                      onClick={() => handleToggleSort("ban_rate")}
                    >
                      Ban %{sortArrow("ban_rate")}
                    </button>
                  </th>
                )}
                <th aria-sort={ariaSort("tier")}>
                  <button
                    type="button"
                    className={`meta-sort-btn ${sortKey === "tier" ? "meta-sort-btn--active" : ""}`}
                    onClick={() => handleToggleSort("tier")}
                  >
                    Tier{sortArrow("tier")}
                  </button>
                </th>
                <th>Form</th>
                {showContextCol && <th>{isMayhemMode ? "Top Augments" : "Top Counters"}</th>}
                <th />
              </tr>
            </thead>
            <tbody>
              {filteredChampions.map(({ row, nameLow }) => {
                const hasDetail =
                  isMayhemMode ||
                  row.strong_against.length > 0 ||
                  row.weak_against.length > 0 ||
                  row.synergies.length > 0 ||
                  (row.top_augments?.length ?? 0) > 0;
                return (
                  <OpggMetaRow
                    key={row.champion_name}
                    row={row}
                    taken={unavailableNames.has(nameLow)}
                    canExpand={hasDetail}
                    isExpanded={hasDetail && expandedChamp === row.champion_name}
                    isCopied={copied === row.champion_name}
                    isAramMode={isAramMode}
                    isMayhemMode={isMayhemMode}
                    showContextCol={showContextCol}
                    hidePersonalForm={hidePersonalForm}
                    colSpan={colSpan}
                    onToggleExpand={handleToggleExpand}
                    onCopy={handleCopy}
                    onFilterOpponent={handleFilterOpponent}
                    onInspectAugments={onInspectAugments}
                  />
                );
              })}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
});
