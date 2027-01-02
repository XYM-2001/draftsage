import { AlertTriangle, ShieldCheck } from "lucide-react";
import { memo } from "react";
import type {
  BanEntry,
  DraftSlot,
  EnemySlotInference,
  TeamCompScore,
  TeamCompSummary,
} from "../types/draft";
import { ChampionPortrait } from "./ChampionPortrait";

interface TeamRailProps {
  side: "blue" | "red";
  title: string;
  slots: DraftSlot[];
  bans: BanEntry[];
  comp?: TeamCompSummary;
  compScore?: TeamCompScore;
  isEnemyComp?: boolean;
  isAram?: boolean;
  anonymized: boolean;
  slotInferences?: Record<string, EnemySlotInference>;
  editable?: boolean;
  teamKey?: "my" | "their";
  onEditSlot?: (team: "my" | "their", slot: DraftSlot) => void;
  onEditBan?: (team: "my" | "their", existingBan: BanEntry | null) => void;
}

const ROLE_SHORT: Record<string, string> = {
  TOP: "TOP",
  JUNGLE: "JGL",
  MIDDLE: "MID",
  BOTTOM: "BOT",
  UTILITY: "SUP",
  ARAM: "ARAM",
};

export const TeamRail = memo(function TeamRail({
  side,
  title,
  slots,
  bans,
  comp,
  compScore,
  isEnemyComp = false,
  isAram = false,
  anonymized,
  slotInferences,
  editable = false,
  teamKey,
  onEditSlot,
  onEditBan,
}: TeamRailProps) {
  void anonymized;
  const paddedBans: Array<BanEntry | null> = Array.from({ length: 5 }, (_, i) => bans[i] ?? null);
  const canEdit = Boolean(editable && teamKey);

  return (
    <section className="panel" aria-label={title}>
      <div className="panel-header">
        <h2 className={`panel-title panel-title--${side}`}>{title}</h2>
        <div style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
          {!isAram && compScore && (
            <span
              className={`comp-score-pill comp-score-pill--${compScore.grade.toLowerCase()}`}
              title={`Win Rate ${compScore.win_rate_score} (${compScore.avg_meta_wr.toFixed(1)}%) · Counters ${compScore.matchup_score} · Synergy ${compScore.synergy_score} · Balance ${compScore.structure_score}`}
            >
              <strong className="mono">{compScore.score}</strong>
              <span>{compScore.grade}</span>
            </span>
          )}
          {canEdit && (
            <span className="role-tag role-tag--edit" title="Practice mode: click any slot or ban to edit">
              Edit
            </span>
          )}
        </div>
      </div>

      {/* Ban Row (Summoner's Rift Draft only — ARAM / ARAM: Mayhem has no bans) */}
      {!isAram && (
        <div className="ban-strip" aria-label={`${title} Bans`}>
          {paddedBans.map((ban, idx) =>
            canEdit && onEditBan && teamKey ? (
              <button
                key={idx}
                type="button"
                className={`ban-slot ban-slot--editable ${ban ? "ban-slot--filled" : ""}`}
                onClick={() => onEditBan(teamKey, ban)}
                title={
                  ban
                    ? `Banned: ${ban.champion_name} (click to remove or swap)`
                    : `Click to add Ban #${idx + 1}`
                }
                aria-label={ban ? `Edit ban ${ban.champion_name}` : `Add ban ${idx + 1}`}
              >
                {ban ? (
                  ban.icon_url ? (
                    <img
                      src={ban.icon_url}
                      alt={`Banned ${ban.champion_name}`}
                      loading="lazy"
                      decoding="async"
                    />
                  ) : (
                    <span>{ban.champion_name.slice(0, 3)}</span>
                  )
                ) : (
                  <span>B{idx + 1}</span>
                )}
              </button>
            ) : (
              <div
                key={idx}
                className={`ban-slot ${ban ? "ban-slot--filled" : ""}`}
                title={ban ? `Banned: ${ban.champion_name}` : "Empty ban slot"}
              >
                {ban ? (
                  ban.icon_url ? (
                    <img
                      src={ban.icon_url}
                      alt={`Banned ${ban.champion_name}`}
                      loading="lazy"
                      decoding="async"
                    />
                  ) : (
                    <span>{ban.champion_name.slice(0, 3)}</span>
                  )
                ) : (
                  <span>B{idx + 1}</span>
                )}
              </div>
            )
          )}
        </div>
      )}

      {/* 5 Player Draft Slots */}
      <div className="team-list">
        {slots.map((slot) => {
          const champDisplay =
            slot.champion_name ||
            (slot.intent_champion_name
              ? `Hover: ${slot.intent_champion_name}`
              : isAram && isEnemyComp
              ? "Hidden until Load"
              : "Selecting...");
          const rowClasses = [
            "draft-slot",
            slot.is_self ? "draft-slot--self" : "",
            slot.is_acting_now ? "draft-slot--acting" : "",
            canEdit ? "draft-slot--editable" : "",
          ]
            .filter(Boolean)
            .join(" ");
          const refined = slotInferences?.[String(slot.cell_id)];
          const resolvedInferredRole = !slot.assigned_role
            ? refined?.role || slot.inferred_role || ""
            : "";
          const inferredReason =
            refined?.reason || slot.inferred_role_reason || (resolvedInferredRole ? `Inferred ${resolvedInferredRole}` : "");

          const inner = (
            <>
              <ChampionPortrait
                name={slot.champion_name || slot.intent_champion_name || slot.display_label}
                iconUrl={slot.icon_url}
                size="sm"
              />
              <div className="slot-info">
                <div className="slot-name-row">
                  <span className={`slot-champ ${!slot.champion_name ? "slot-champ--empty" : ""}`}>
                    {champDisplay}
                  </span>
                  {slot.is_acting_now && (
                    <span className="acting-badge">
                      {slot.action_type === "ban" ? "Banning" : "Picking"}
                    </span>
                  )}
                </div>
                <div className="slot-meta">
                  {slot.assigned_role ? (
                    <span className="role-tag">{ROLE_SHORT[slot.assigned_role] ?? slot.assigned_role}</span>
                  ) : resolvedInferredRole ? (
                    <span className="role-tag role-tag--inferred" title={inferredReason}>
                      ~{ROLE_SHORT[resolvedInferredRole] ?? resolvedInferredRole}
                    </span>
                  ) : null}
                  <span>{slot.display_label}</span>
                  {!isAram && slot.banned_champion_name && (
                    <span className="slot-ban-clue" title={`${slot.display_label} banned ${slot.banned_champion_name}`}>
                      Ban: {slot.banned_champion_name}
                    </span>
                  )}
                </div>
              </div>
            </>
          );

          return canEdit && onEditSlot && teamKey ? (
            <button
              key={slot.cell_id}
              type="button"
              className={rowClasses}
              onClick={() => onEditSlot(teamKey, slot)}
              title={`Click to edit ${slot.display_label}${slot.champion_name ? ` (${slot.champion_name})` : ""}`}
            >
              {inner}
            </button>
          ) : (
            <div key={slot.cell_id} className={rowClasses}>
              {inner}
            </div>
          );
        })}
      </div>

      {/* Team Composition / Enemy Threat Profile */}
      {comp && (
        <div className="comp-body" style={{ borderTop: "1px solid var(--border-subtle)" }}>
          {isAram && isEnemyComp ? (
            <span className="field-hint" style={{ fontSize: 11.5 }}>
              Hidden until load screen.
            </span>
          ) : (
            <>
              <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 6, flexWrap: "wrap" }}>
                <span className="kpi-label" style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
                  {isEnemyComp ? <AlertTriangle size={12} color="var(--red-side)" /> : <ShieldCheck size={12} />}
                  {isEnemyComp ? "Threats" : "Comp"}
                </span>
                <div style={{ display: "inline-flex", alignItems: "center", gap: 5, flexWrap: "wrap" }}>
                  {comp.comp_archetype && (
                    <span
                      className={`comp-arch-pill ${
                        isEnemyComp ? "comp-arch-pill--enemy" : "comp-arch-pill--ally"
                      }`}
                      title={isEnemyComp ? "Detected enemy 5v5 win condition" : "Detected allied 5v5 win condition"}
                    >
                      {comp.comp_archetype}
                    </span>
                  )}
                  {!isEnemyComp && comp.needed_damage_type ? (
                    <span
                      className={`meta-pill ${
                        comp.damage_skew_severity === "critical" ? "meta-pill--danger" : "meta-pill--gold"
                      }`}
                      style={{ display: "inline-flex", alignItems: "center", gap: 4 }}
                      title={comp.gap_summary}
                    >
                      {comp.damage_skew_severity === "critical" && <AlertTriangle size={10} />}
                      Need {comp.needed_damage_type}
                    </span>
                  ) : !isEnemyComp && comp.needs_cc ? (
                    <span className="meta-pill meta-pill--gold" title={comp.gap_summary}>
                      Need CC
                    </span>
                  ) : null}
                </div>
              </div>

              {isEnemyComp && comp.threat_tags.length > 0 && (
                <div style={{ display: "flex", flexWrap: "wrap", gap: 5 }}>
                  {comp.threat_tags.slice(0, 3).map((t) => (
                    <span key={t} className="archetype-tag archetype-tag--ban" style={{ fontSize: 10.5 }}>
                      {t}
                    </span>
                  ))}
                </div>
              )}

              {comp.ad_count + comp.ap_count > 0 && (() => {
                const total = comp.ad_count + comp.ap_count;
                const adPct = Math.round((comp.ad_count / total) * 100);
                const apPct = 100 - adPct;
                return (
                  <div
                    className="comp-dmg-wrap"
                    title={`Damage split: ${adPct}% AD (${comp.ad_count}) · ${apPct}% AP (${comp.ap_count})`}
                  >
                    <div className="comp-dmg-labels mono">
                      <span style={{ color: "#fdba74" }}>AD {adPct}%</span>
                      <span style={{ color: "#7dd3fc" }}>AP {apPct}%</span>
                    </div>
                    <div className="comp-dmg-bar" role="img" aria-label={`${adPct}% AD, ${apPct}% AP damage split`}>
                      {adPct > 0 && <div className="comp-dmg-seg comp-dmg-seg--ad" style={{ width: `${adPct}%` }} />}
                      {apPct > 0 && <div className="comp-dmg-seg comp-dmg-seg--ap" style={{ width: `${apPct}%` }} />}
                    </div>
                  </div>
                );
              })()}

              <div className="comp-metrics">
                <div className="comp-stat">
                  <span>Tank</span>
                  <strong>{comp.tank_count}</strong>
                </div>
                <div className="comp-stat">
                  <span>{isEnemyComp ? "Dive" : "Engage"}</span>
                  <strong>{isEnemyComp ? comp.dive_count : comp.engage_count}</strong>
                </div>
                <div className="comp-stat">
                  <span>{isEnemyComp ? "Poke" : "Peel"}</span>
                  <strong>{isEnemyComp ? comp.poke_count : comp.peel_count}</strong>
                </div>
              </div>
            </>
          )}
        </div>
      )}
    </section>
  );
});
