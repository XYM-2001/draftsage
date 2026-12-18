import { Check, Copy, RefreshCw, Search, Sparkles, TrendingUp, X } from "lucide-react";
import { memo, useMemo, useState } from "react";
import type { OpggMetaResponse } from "../types/draft";
import { ChampionPortrait } from "./ChampionPortrait";

interface OpggMetaViewProps {
  meta: OpggMetaResponse | null;
  loading: boolean;
  unavailableNames: Set<string>;
  hidePersonalForm?: boolean;
  onRefresh: () => void;
  onCopyChampion: (name: string) => void;
  onInspectAugments?: (championName: string) => void;
}

type DamageFilter = "ALL" | "AD" | "AP" | "MIXED" | "UTILITY";

export const OpggMetaView = memo(function OpggMetaView({
  meta,
  loading,
  unavailableNames,
  hidePersonalForm = false,
  onRefresh,
  onCopyChampion,
  onInspectAugments,
}: OpggMetaViewProps) {
  const [copied, setCopied] = useState<string>("");
  const [searchQuery, setSearchQuery] = useState("");
  const [dmgFilter, setDmgFilter] = useState<DamageFilter>("ALL");
  const [hideTaken, setHideTaken] = useState(false);

  const handleCopy = (name: string) => {
    onCopyChampion(name);
    setCopied(name);
    window.setTimeout(() => setCopied((prev) => (prev === name ? "" : prev)), 1500);
  };

  const filteredChampions = useMemo(() => {
    if (!meta) return [];
    const q = searchQuery.trim().toLowerCase();
    return meta.champions.filter((row) => {
      if (hideTaken && unavailableNames.has(row.champion_name.toLowerCase())) return false;
      if (dmgFilter !== "ALL" && (row.damage_type || "").toUpperCase() !== dmgFilter) return false;
      if (
        q &&
        !row.champion_name.toLowerCase().includes(q) &&
        !(row.champion_key || "").toLowerCase().includes(q)
      ) {
        return false;
      }
      return true;
    });
  }, [meta, searchQuery, dmgFilter, hideTaken, unavailableNames]);

  if (loading || !meta) {
    return (
      <div className="loading-state">
        <div className="spinner" />
        <span>Loading OP.GG win-rate meta leaderboard...</span>
      </div>
    );
  }

  const dataSource = meta.data_source || meta.champions[0]?.data_source || "offline_meta_snapshot";
  const isLiveOpgg = dataSource === "opgg_mcp" || dataSource === "opgg_cached";
  const isAramMode = meta.game_mode === "aram" || meta.game_mode === "aram_mayhem" || meta.role === "ARAM";
  const isMayhemMode = meta.game_mode === "aram_mayhem";
  const modeHeading = isMayhemMode ? "ARAM: Mayhem" : isAramMode ? "ARAM (Howling Abyss)" : meta.role;
  const sourceLabel =
    dataSource === "opgg_mcp"
      ? "OP.GG Live"
      : dataSource === "opgg_cached"
      ? "OP.GG Live (Cached)"
      : "Offline Snapshot";
  const hasFilters = Boolean(searchQuery.trim() || dmgFilter !== "ALL" || hideTaken);

  return (
    <div className="meta-view">
      <div className="meta-view-bar">
        <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
          <TrendingUp size={15} color="var(--emerald)" />
          <span style={{ fontWeight: 600, fontSize: 13 }}>
            {modeHeading} Meta — Sorted by{" "}
            <span style={{ color: "var(--gold-bright)" }}>
              {meta.ranking_priority === "win_rate" ? "OP.GG Win Rate (WR > Tier)" : "OP.GG Tier"}
            </span>
          </span>
          <span
            className="meta-pill"
            style={
              isLiveOpgg
                ? { borderColor: "rgba(31, 209, 141, 0.45)", color: "var(--emerald)" }
                : { borderColor: "rgba(245, 166, 35, 0.5)", color: "var(--amber)" }
            }
          >
            {sourceLabel}
          </span>
          <span className="meta-pill">
            {hasFilters ? `${filteredChampions.length} / ${meta.count}` : `${meta.count}`} champions
          </span>
          {!isAramMode && <span className="meta-pill">Min PR {meta.min_pick_rate}%</span>}
        </div>
        <button type="button" className="btn btn--ghost" style={{ padding: "5px 10px", fontSize: 12 }} onClick={onRefresh}>
          <RefreshCw size={12} /> Refresh OP.GG
        </button>
      </div>

      {/* Fast Search + Damage Profile & Availability Filter Bar */}
      <div className="meta-search-row">
        <div className="meta-search-box">
          <Search size={13} className="meta-search-icon" />
          <input
            id="opgg-meta-search"
            type="text"
            className="meta-search-input"
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            placeholder="Search champion (e.g. Jinx, Kai'Sa, Ahri)..."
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

        <div className="filter-pills">
          {(["ALL", "AD", "AP", "MIXED", "UTILITY"] as DamageFilter[]).map((df) => (
            <button
              key={df}
              type="button"
              className={`pill-btn ${dmgFilter === df ? "pill-btn--active" : ""}`}
              onClick={() => setDmgFilter(df)}
            >
              {df === "ALL" ? "All Dmg" : df}
            </button>
          ))}
          {unavailableNames.size > 0 && (
            <button
              type="button"
              className={`pill-btn ${hideTaken ? "pill-btn--gold" : ""}`}
              onClick={() => setHideTaken((v) => !v)}
              title="Hide champions already picked or banned in this draft"
            >
              Available Only
            </button>
          )}
        </div>
      </div>

      <div className="meta-table-wrap">
        {filteredChampions.length === 0 ? (
          <div className="empty-state" style={{ padding: "28px 16px", display: "grid", gap: 8, justifyItems: "center" }}>
            <p style={{ margin: 0 }}>No champions match your current search or filter.</p>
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
                <th>WR #</th>
                <th>Champion</th>
                <th>Win Rate</th>
                <th>Pick %</th>
                {!isAramMode && <th>Ban %</th>}
                <th>Tier</th>
                <th>Your Form</th>
                <th>{isMayhemMode ? "Top Mayhem Augments" : isAramMode ? "Mode Notes" : "Top Counters"}</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {filteredChampions.map((row) => {
                const taken = unavailableNames.has(row.champion_name.toLowerCase());
                const wrPct = Math.max(0, Math.min(100, ((row.win_rate - 46) / 10) * 100));
                const dmgUpper = (row.damage_type || "").toUpperCase();
                return (
                  <tr key={row.champion_name} className={taken ? "meta-row--taken" : ""}>
                    <td className="mono">
                      <span className={`wr-rank-pill ${row.win_rate_rank <= 3 ? "wr-rank-pill--top" : ""}`}>
                        #{row.win_rate_rank}
                      </span>
                    </td>
                    <td>
                      <div style={{ display: "flex", alignItems: "center", gap: 9 }}>
                        <ChampionPortrait name={row.champion_name} iconUrl={row.icon_url} size="sm" />
                        <div>
                          <div style={{ fontWeight: 600, fontSize: 13, display: "flex", alignItems: "center", gap: 6 }}>
                            <span>{row.champion_name}</span>
                            {dmgUpper && (
                              <span className={`dmg-pill dmg-pill--${dmgUpper.toLowerCase()}`}>{dmgUpper}</span>
                            )}
                            {taken && <span className="taken-tag">{isAramMode ? "Ally Pick" : "Taken/Banned"}</span>}
                          </div>
                          <div className="field-hint">
                            {row.role}
                            {row.games && row.games > 0 ? ` · ${row.games.toLocaleString()}g` : ""}
                          </div>
                        </div>
                      </div>
                    </td>
                    <td>
                      <div className="wr-cell">
                        <span
                          className={`mono ${
                            row.win_rate >= 52.0
                              ? "kpi-value--pos"
                              : row.win_rate < 50.0
                              ? "kpi-value--neg"
                              : ""
                          }`}
                          style={{ fontWeight: 700 }}
                        >
                          {row.win_rate.toFixed(2)}%
                        </span>
                        <div className="wr-bar-track">
                          <div className="wr-bar-fill" style={{ width: `${wrPct}%` }} />
                        </div>
                      </div>
                    </td>
                    <td className="mono">{row.pick_rate.toFixed(1)}%</td>
                    {!isAramMode && <td className="mono">{row.ban_rate.toFixed(1)}%</td>}
                    <td>
                      <span className="tier-muted-pill">T{row.tier}</span>
                    </td>
                    <td className="mono" style={{ fontSize: 11.5 }}>
                      {!hidePersonalForm && row.personal_games > 0 ? (
                        <span style={{ color: "var(--gold-bright)" }}>
                          {row.personal_win_rate}% ({row.personal_games}g)
                        </span>
                      ) : (
                        <span style={{ color: "var(--text-muted)" }}>—</span>
                      )}
                    </td>
                    <td style={{ fontSize: 11.5, color: "var(--text-secondary)", maxWidth: 210 }}>
                      {isMayhemMode
                        ? (row.top_augments || []).slice(0, 2).map((a) => a.name).join(" · ") || "Augment flex"
                        : isAramMode
                        ? "Howling Abyss 5v5"
                        : row.strong_against.slice(0, 2).map((e) => `${e.opponent} ${e.win_rate}%`).join(", ") || "—"}
                    </td>
                    <td>
                      <div style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                        {isMayhemMode && onInspectAugments && (
                          <button
                            type="button"
                            className="btn btn--ghost btn--icon"
                            onClick={() => onInspectAugments(row.champion_name)}
                            title={`Open In-Game Augments for ${row.champion_name}`}
                            aria-label={`Inspect augments for ${row.champion_name}`}
                          >
                            <Sparkles size={13} />
                          </button>
                        )}
                        <button
                          type="button"
                          className="btn btn--ghost btn--icon"
                          onClick={() => handleCopy(row.champion_name)}
                          title={`Copy ${row.champion_name} to clipboard`}
                          aria-label={`Copy ${row.champion_name}`}
                        >
                          {copied === row.champion_name ? <Check size={13} color="var(--emerald)" /> : <Copy size={13} />}
                        </button>
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
});
