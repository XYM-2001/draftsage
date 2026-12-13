import { ShieldCheck, Lock } from "lucide-react";
import type { BanEntry, DraftSlot, TeamCompSummary } from "../types/draft";
import { ChampionPortrait } from "./ChampionPortrait";

interface TeamRailProps {
  side: "blue" | "red";
  title: string;
  slots: DraftSlot[];
  bans: BanEntry[];
  comp?: TeamCompSummary;
  anonymized: boolean;
}

const ROLE_SHORT: Record<string, string> = {
  TOP: "TOP",
  JUNGLE: "JGL",
  MIDDLE: "MID",
  BOTTOM: "BOT",
  UTILITY: "SUP",
};

export function TeamRail({ side, title, slots, bans, comp, anonymized }: TeamRailProps) {
  const paddedBans: Array<BanEntry | null> = Array.from({ length: 5 }, (_, i) => bans[i] ?? null);

  return (
    <section className="panel" aria-label={title}>
      <div className="panel-header">
        <h2 className={`panel-title panel-title--${side}`}>{title}</h2>
        {anonymized && (
          <span
            className="role-tag"
            title="Riot Ranked Champ Select Anonymity active: non-party Riot IDs are never exposed"
            style={{ display: "inline-flex", alignItems: "center", gap: 4 }}
          >
            <Lock size={10} /> Anon
          </span>
        )}
      </div>

      {/* Ban Row */}
      <div className="ban-strip" aria-label={`${title} Bans`}>
        {paddedBans.map((ban, idx) => (
          <div
            key={idx}
            className={`ban-slot ${ban ? "ban-slot--filled" : ""}`}
            title={ban ? `Banned: ${ban.champion_name}` : "Empty ban slot"}
          >
            {ban ? (
              ban.icon_url ? (
                <img src={ban.icon_url} alt={`Banned ${ban.champion_name}`} />
              ) : (
                <span>{ban.champion_name.slice(0, 3)}</span>
              )
            ) : (
              <span>B{idx + 1}</span>
            )}
          </div>
        ))}
      </div>

      {/* 5 Player Draft Slots */}
      <div className="team-list">
        {slots.map((slot) => {
          const champDisplay = slot.champion_name || (slot.intent_champion_name ? `Hover: ${slot.intent_champion_name}` : "Selecting...");
          const rowClasses = [
            "draft-slot",
            slot.is_self ? "draft-slot--self" : "",
            slot.is_acting_now ? "draft-slot--acting" : "",
          ]
            .filter(Boolean)
            .join(" ");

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

      {/* Optional Allied Team Composition Balance */}
      {comp && (
        <div className="comp-body" style={{ borderTop: "1px solid var(--border-subtle)" }}>
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
            <span className="kpi-label" style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
              <ShieldCheck size={12} /> Team Comp Profile
            </span>
            {comp.needed_damage_type && (
              <span className="meta-pill meta-pill--gold">Need {comp.needed_damage_type}</span>
            )}
          </div>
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
              <span>Engage</span>
              <strong>{comp.engage_count}</strong>
            </div>
            <div className="comp-stat">
              <span>Peel</span>
              <strong>{comp.peel_count}</strong>
            </div>
          </div>
          <p className="comp-note">{comp.gap_summary}</p>
        </div>
      )}
    </section>
  );
}
