import { RefreshCw, Sparkles } from "lucide-react";
import { memo } from "react";
import type { LiveGameState } from "../types/draft";
import { ChampionPortrait } from "./ChampionPortrait";

interface LiveStatsViewProps {
  liveGame: LiveGameState | null;
  isRefreshing?: boolean;
  onOpenMayhem?: () => void;
  onRefresh?: () => void;
}

const ARCHETYPE_LABELS: Record<string, string> = {
  ad_crit: "AD Crit",
  ad_onhit: "On-Hit",
  ad_lethality: "Lethality",
  ap_caster: "AP Caster",
  tank_hp: "Tank",
  bruiser: "Bruiser",
  enchanter: "Enchanter",
  hybrid: "Hybrid",
};

function formatClock(seconds: number): string {
  const safe = Number.isFinite(seconds) && seconds > 0 ? seconds : 0;
  const total = Math.floor(safe);
  const mins = Math.floor(total / 60);
  const secs = total % 60;
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
}

function formatModeLabel(liveGame: LiveGameState): string {
  if (liveGame.is_mayhem || liveGame.normalized_mode === "aram_mayhem") return "Mayhem";
  if (liveGame.normalized_mode === "aram") return "ARAM";
  if (liveGame.normalized_mode === "summoners_rift") return "SR";
  return liveGame.game_mode || "Live";
}

function formatArchetype(raw?: string): string {
  if (!raw) return "";
  return ARCHETYPE_LABELS[raw] || raw.replace(/_/g, " ");
}

function formatStat(value: number | undefined, decimals = 0): string {
  if (typeof value !== "number" || !Number.isFinite(value)) return "—";
  return decimals > 0 ? value.toFixed(decimals) : String(Math.round(value));
}

function formatAttackSpeed(value: number | undefined): string {
  if (typeof value !== "number" || !Number.isFinite(value) || value <= 0) return "—";
  return value.toFixed(2);
}

function formatCrit(value: number | undefined): string {
  if (typeof value !== "number" || !Number.isFinite(value)) return "—";
  if (value <= 0) return "0%";
  const pct = value <= 1 ? value * 100 : value;
  return `${Math.round(Math.min(100, pct))}%`;
}

export const LiveStatsView = memo(function LiveStatsView({
  liveGame,
  isRefreshing = false,
  onOpenMayhem,
  onRefresh,
}: LiveStatsViewProps) {
  if (!liveGame?.in_game) {
    return (
      <section className="panel live-stats-empty" aria-label="Live Stats">
        <p className="live-stats-empty-text">No active match.</p>
        {onRefresh && (
          <button
            id="live-stats-refresh-btn"
            type="button"
            className="btn btn--ghost live-stats-refresh-btn"
            onClick={onRefresh}
            disabled={isRefreshing}
            aria-busy={isRefreshing || undefined}
          >
            <RefreshCw size={13} className={isRefreshing ? "spin" : ""} />
            {isRefreshing ? "Refreshing..." : "Refresh"}
          </button>
        )}
      </section>
    );
  }

  const stats = liveGame.my_stats;
  const archetypeLabel = formatArchetype(liveGame.build_archetype);
  const modeLabel = formatModeLabel(liveGame);
  const items = liveGame.items || [];
  const breakpoints = liveGame.augment_breakpoints?.length
    ? liveGame.augment_breakpoints
    : [3, 7, 11, 15];

  const statTiles = [
    { label: "AD", value: formatStat(stats?.attackDamage) },
    { label: "AP", value: formatStat(stats?.abilityPower) },
    { label: "HP", value: formatStat(stats?.maxHealth) },
    { label: "Armor", value: formatStat(stats?.armor) },
    { label: "MR", value: formatStat(stats?.magicResist) },
    { label: "AS", value: formatAttackSpeed(stats?.attackSpeed) },
    { label: "Crit", value: formatCrit(stats?.critChance) },
    { label: "AH", value: formatStat(stats?.abilityHaste) },
  ];

  const enemyCounts = [
    { label: "Tanks", value: liveGame.enemy_tank_count ?? 0 },
    { label: "Ranged", value: liveGame.enemy_ranged_count ?? 0 },
    { label: "Dive", value: liveGame.enemy_assassin_dive_count ?? 0 },
    { label: "Healers", value: liveGame.enemy_healer_count ?? 0 },
  ];

  return (
    <section className="panel live-stats-card" aria-label="Live Stats">
      <div className="live-stats-header">
        <div className="live-stats-identity">
          <ChampionPortrait
            name={liveGame.champion_name}
            iconUrl={liveGame.icon_url}
            size="md"
          />
          <div className="live-stats-meta">
            <h2 className="live-stats-champ">{liveGame.champion_name || "Unknown"}</h2>
            <div className="live-stats-pills">
              <span
                className={`meta-pill ${
                  liveGame.is_mayhem ? "meta-pill--mayhem" : "meta-pill--gold"
                }`}
              >
                {modeLabel}
              </span>
              <span className="meta-pill mono">Lv {liveGame.level}</span>
              <span className="meta-pill mono">{formatClock(liveGame.game_time_seconds)}</span>
              <span
                className={`meta-pill ${
                  liveGame.is_dead ? "meta-pill--danger" : "meta-pill--emerald"
                }`}
              >
                {liveGame.is_dead ? "Dead" : "Alive"}
              </span>
              {archetypeLabel && (
                <span className="meta-pill meta-pill--gold">{archetypeLabel}</span>
              )}
            </div>
          </div>
        </div>

        {onRefresh && (
          <button
            id="live-stats-refresh-btn"
            type="button"
            className="btn btn--ghost live-stats-refresh-btn"
            onClick={onRefresh}
            disabled={isRefreshing}
            aria-busy={isRefreshing || undefined}
          >
            <RefreshCw size={13} className={isRefreshing ? "spin" : ""} />
            {isRefreshing ? "Refreshing..." : "Refresh"}
          </button>
        )}
      </div>

      <div className="live-stats-grid" role="list" aria-label="Core Stats">
        {statTiles.map((tile) => (
          <div key={tile.label} className="live-stats-tile" role="listitem">
            <span className="live-stats-label">{tile.label}</span>
            <span className="live-stats-value">{tile.value}</span>
          </div>
        ))}
      </div>

      <div className="live-stats-row">
        <span className="live-stats-row-label">Items</span>
        <div className="live-stats-chips">
          {items.length > 0 ? (
            items.map((item, idx) => (
              <span key={`${item}-${idx}`} className="live-stats-chip">
                {item}
              </span>
            ))
          ) : (
            <span className="live-stats-empty-inline">—</span>
          )}
        </div>
      </div>

      <div className="live-stats-row">
        <span className="live-stats-row-label">Enemy Comp</span>
        <div className="live-stats-chips">
          {enemyCounts.map((entry) => (
            <span key={entry.label} className="live-stats-chip live-stats-chip--count">
              <span>{entry.label}</span>
              <strong className="mono">{entry.value}</strong>
            </span>
          ))}
        </div>
      </div>

      {liveGame.is_mayhem && (
        <div className="live-stats-row">
          <span className="live-stats-row-label">Augments</span>
          <div className="live-stats-chips">
            {breakpoints.map((bp) => {
              const unlocked = liveGame.level >= bp;
              const isCurrent = liveGame.current_augment_milestone === bp;
              return (
                <span
                  key={bp}
                  className={`live-stats-milestone mono ${
                    isCurrent
                      ? "live-stats-milestone--current"
                      : unlocked
                      ? "live-stats-milestone--unlocked"
                      : ""
                  }`}
                >
                  Lv {bp}
                </span>
              );
            })}
          </div>
          {onOpenMayhem && (
            <button
              id="live-stats-open-augments-btn"
              type="button"
              className="btn btn--ghost live-stats-refresh-btn"
              onClick={onOpenMayhem}
            >
              <Sparkles size={13} />
              Augments
            </button>
          )}
        </div>
      )}
    </section>
  );
});
