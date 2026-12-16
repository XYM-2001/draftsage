import { Check, Copy, RefreshCw, TrendingUp } from "lucide-react";
import { useState } from "react";
import type { OpggMetaResponse } from "../types/draft";
import { ChampionPortrait } from "./ChampionPortrait";

interface OpggMetaViewProps {
  meta: OpggMetaResponse | null;
  loading: boolean;
  unavailableNames: Set<string>;
  hidePersonalForm?: boolean;
  onRefresh: () => void;
  onCopyChampion: (name: string) => void;
}

export function OpggMetaView({
  meta,
  loading,
  unavailableNames,
  hidePersonalForm = false,
  onRefresh,
  onCopyChampion,
}: OpggMetaViewProps) {
  const [copied, setCopied] = useState<string>("");

  const handleCopy = (name: string) => {
    onCopyChampion(name);
    setCopied(name);
    window.setTimeout(() => setCopied((prev) => (prev === name ? "" : prev)), 1500);
  };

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
          <span className="meta-pill">{meta.count} champions</span>
          {!isAramMode && <span className="meta-pill">Min PR {meta.min_pick_rate}%</span>}
        </div>
        <button className="btn btn--ghost" style={{ padding: "5px 10px", fontSize: 12 }} onClick={onRefresh}>
          <RefreshCw size={12} /> Refresh OP.GG
        </button>
      </div>

      <div className="meta-table-wrap">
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
            {meta.champions.map((row) => {
              const taken = unavailableNames.has(row.champion_name.toLowerCase());
              const wrPct = Math.max(0, Math.min(100, ((row.win_rate - 46) / 10) * 100));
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
                        <div style={{ fontWeight: 600, fontSize: 13 }}>
                          {row.champion_name}
                          {taken && <span className="taken-tag">{isAramMode ? "Ally Pick" : "Taken/Banned"}</span>}
                        </div>
                        <div className="field-hint">
                          {row.damage_type || row.role}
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
                    <button
                      className="btn btn--ghost btn--icon"
                      onClick={() => handleCopy(row.champion_name)}
                      title={`Copy ${row.champion_name} to clipboard`}
                    >
                      {copied === row.champion_name ? <Check size={13} color="var(--emerald)" /> : <Copy size={13} />}
                    </button>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}
