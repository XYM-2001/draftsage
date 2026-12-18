import { AlertTriangle, Lock, ShieldCheck } from "lucide-react";
import { memo } from "react";
import type { BanEntry, DraftSlot, EnemySlotInference, TeamCompSummary } from "../types/draft";
import { ChampionPortrait } from "./ChampionPortrait";

interface TeamRailProps {
  side: "blue" | "red";
  title: string;
  slots: DraftSlot[];
  bans: BanEntry[];
  comp?: TeamCompSummary;
  isEnemyComp?: boolean;
  isAram?: boolean;
  anonymized: boolean;
  slotInferences?: Record<string, EnemySlotInference>;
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
  isEnemyComp = false,
  isAram = false,
  anonymized,
  slotInferences,
}: TeamRailProps) {
  const paddedBans: Array<BanEntry | null> = Array.from({ length: 5 }, (_, i) => bans[i] ?? null);

  return (
    <section className="panel" aria-label={title}>
      <div className="panel-header">
        <h2 className={`panel-title panel-title--${side}`}>{title}</h2>
        <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
          {anonymized && (
            <span
              className="role-tag"
              title="Riot Champ Select Anonymity active: non-party Riot IDs are never exposed"
              style={{ display: "inline-flex", alignItems: "center", gap: 4 }}
            >
              <Lock size={10} /> Anon
            </span>
          )}
        </div>
      </div>

      {/* Ban Row (Summoner's Rift Draft only — ARAM / ARAM: Mayhem has no bans) */}
      {!isAram && (
        <div className="ban-strip" aria-label={`${title} Bans`}>
          {paddedBans.map((ban, idx) => (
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
          ))}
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
          ]
            .filter(Boolean)
            .join(" ");
          const refined = slotInferences?.[String(slot.cell_id)];
          const resolvedInferredRole = !slot.assigned_role
            ? refined?.role || slot.inferred_role || ""
            : "";
          const inferredReason =
            refined?.reason || slot.inferred_role_reason || (resolvedInferredRole ? `Inferred ${resolvedInferredRole}` : "");

          return (
            <div key={slot.cell_id} className={rowClasses}>
              <ChampionPortrait
                name={slot.champion_name || slot.intent_champion_name || slot.display_label}
                iconUrl={slot.icon_url}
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
            </div>
          );
        })}
      </div>

      {/* Team Composition / Enemy Threat Profile */}
      {comp && (
        <div className="comp-body" style={{ borderTop: "1px solid var(--border-subtle)" }}>
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 6, flexWrap: "wrap" }}>
            <span className="kpi-label" style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
              {isEnemyComp ? <AlertTriangle size={12} color="var(--red-side)" /> : <ShieldCheck size={12} />}
              {isEnemyComp ? "Enemy Threat Profile" : "Allied Comp Profile"}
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
                  title={comp.gap_summary}
                >
                  {comp.damage_skew_severity === "critical" ? "⚠ " : ""}Need {comp.needed_damage_type}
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
              {comp.threat_tags.map((t) => (
                <span key={t} className="archetype-tag archetype-tag--ban" style={{ fontSize: 10.5 }}>
                  {t}
                </span>
              ))}
            </div>
          )}

          <div className="comp-metrics">
            <div className="comp-stat">
              <span>AD / AP</span>
              <strong>
                {comp.ad_count} / {comp.ap_count}
              </strong>
            </div>
            <div className="comp-stat">
              <span>Frontline</span>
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
          <p className="comp-note">{comp.gap_summary}</p>
        </div>
      )}
    </section>
  );
});
