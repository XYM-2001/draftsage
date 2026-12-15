import { AlertTriangle, Lock, Pencil, Plus, ShieldCheck } from "lucide-react";
import { memo } from "react";
import type { BanEntry, DraftSlot, TeamCompSummary } from "../types/draft";
import { ChampionPortrait } from "./ChampionPortrait";

interface TeamRailProps {
  side: "blue" | "red";
  teamKey: "my" | "their";
  title: string;
  slots: DraftSlot[];
  bans: BanEntry[];
  comp?: TeamCompSummary;
  isEnemyComp?: boolean;
  isAram?: boolean;
  anonymized: boolean;
  editable?: boolean;
  onEditSlot?: (team: "my" | "their", slot: DraftSlot) => void;
  onAddBan?: (team: "my" | "their") => void;
  onRemoveBan?: (team: "my" | "their", championName: string) => void;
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
  teamKey,
  title,
  slots,
  bans,
  comp,
  isEnemyComp = false,
  isAram = false,
  anonymized,
  editable = false,
  onEditSlot,
  onAddBan,
  onRemoveBan,
}: TeamRailProps) {
  const paddedBans: Array<BanEntry | null> = Array.from({ length: 5 }, (_, i) => bans[i] ?? null);

  return (
    <section className="panel" aria-label={title}>
      <div className="panel-header">
        <h2 className={`panel-title panel-title--${side}`}>{title}</h2>
        <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
          {editable && (
            <span className="role-tag" title="Click any champion slot to edit picks">
              Editable
            </span>
          )}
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
            <button
              key={idx}
              type="button"
              className={`ban-slot ${ban ? "ban-slot--filled" : ""} ${editable ? "ban-slot--editable" : ""}`}
              disabled={!editable}
              onClick={() => {
                if (!editable) return;
                if (ban && onRemoveBan) onRemoveBan(teamKey, ban.champion_name);
                else if (!ban && onAddBan) onAddBan(teamKey);
              }}
              title={
                ban
                  ? editable
                    ? `Banned: ${ban.champion_name} (click to remove)`
                    : `Banned: ${ban.champion_name}`
                  : editable
                  ? "Click to add a ban"
                  : "Empty ban slot"
              }
            >
              {ban ? (
                ban.icon_url ? (
                  <img src={ban.icon_url} alt={`Banned ${ban.champion_name}`} />
                ) : (
                  <span>{ban.champion_name.slice(0, 3)}</span>
                )
              ) : editable ? (
                <Plus size={12} />
              ) : (
                <span>B{idx + 1}</span>
              )}
            </button>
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
            editable ? "draft-slot--editable" : "",
          ]
            .filter(Boolean)
            .join(" ");

          return (
            <div
              key={slot.cell_id}
              className={rowClasses}
              role={editable ? "button" : undefined}
              tabIndex={editable ? 0 : undefined}
              onClick={() => editable && onEditSlot && onEditSlot(teamKey, slot)}
              onKeyDown={(e) => {
                if (editable && onEditSlot && (e.key === "Enter" || e.key === " ")) {
                  e.preventDefault();
                  onEditSlot(teamKey, slot);
                }
              }}
              title={editable ? `Click to pick or swap ${slot.display_label}'s champion` : undefined}
            >
              <ChampionPortrait
                name={slot.champion_name || slot.intent_champion_name || slot.display_label}
                iconUrl={slot.icon_url}
              />
              <div className="slot-info">
                <div className="slot-name-row">
                  <span className={`slot-champ ${!slot.champion_name ? "slot-champ--empty" : ""}`}>
                    {champDisplay}
                  </span>
                  {slot.is_acting_now ? (
                    <span className="acting-badge">
                      {slot.action_type === "ban" ? "Banning" : "Picking"}
                    </span>
                  ) : (
                    editable && <Pencil size={11} className="slot-edit-icon" />
                  )}
                </div>
                <div className="slot-meta">
                  {slot.assigned_role && (
                    <span className="role-tag">{ROLE_SHORT[slot.assigned_role] ?? slot.assigned_role}</span>
                  )}
                  <span>{slot.display_label}</span>
                </div>
              </div>
            </div>
          );
        })}
      </div>

      {/* Team Composition / Enemy Threat Profile */}
      {comp && (
        <div className="comp-body" style={{ borderTop: "1px solid var(--border-subtle)" }}>
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 6 }}>
            <span className="kpi-label" style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
              {isEnemyComp ? <AlertTriangle size={12} color="var(--red-side)" /> : <ShieldCheck size={12} />}
              {isEnemyComp ? "Enemy Threat Profile" : "Allied Comp Profile"}
            </span>
            {!isEnemyComp && comp.needed_damage_type && (
              <span className="meta-pill meta-pill--gold">Need {comp.needed_damage_type}</span>
            )}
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
