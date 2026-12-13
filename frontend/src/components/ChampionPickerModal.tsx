import { Search, Trash2, X } from "lucide-react";
import { useMemo, useState } from "react";
import type { ChampionCatalogItem } from "../types/draft";
import { ChampionPortrait } from "./ChampionPortrait";

interface ChampionPickerModalProps {
  title: string;
  subtitle?: string;
  champions: ChampionCatalogItem[];
  unavailableNames: Set<string>;
  currentChampion?: string;
  allowClear?: boolean;
  onSelect: (championName: string) => void;
  onClose: () => void;
}

const ROLE_FILTERS = ["ALL", "TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"] as const;
const ROLE_LABELS: Record<string, string> = {
  ALL: "All Roles",
  TOP: "Top",
  JUNGLE: "Jungle",
  MIDDLE: "Mid",
  BOTTOM: "Bot",
  UTILITY: "Support",
};

export function ChampionPickerModal({
  title,
  subtitle,
  champions,
  unavailableNames,
  currentChampion,
  allowClear = true,
  onSelect,
  onClose,
}: ChampionPickerModalProps) {
  const [query, setQuery] = useState("");
  const [roleFilter, setRoleFilter] = useState<string>("ALL");

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return champions.filter((c) => {
      if (roleFilter !== "ALL" && c.roles.length > 0 && !c.roles.includes(roleFilter)) {
        return false;
      }
      if (!q) return true;
      return (
        c.name.toLowerCase().includes(q) ||
        c.key.toLowerCase().includes(q) ||
        c.damage_type.toLowerCase().includes(q)
      );
    });
  }, [champions, query, roleFilter]);

  return (
    <div
      className="backdrop backdrop--center"
      onClick={onClose}
      role="dialog"
      aria-modal="true"
      aria-label={title}
    >
      <div className="modal picker-modal" onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <div>
            <h2>{title}</h2>
            {subtitle && <div className="field-hint">{subtitle}</div>}
          </div>
          <button className="btn btn--ghost btn--icon" onClick={onClose} aria-label="Close picker">
            <X size={16} />
          </button>
        </div>

        <div className="picker-controls">
          <div className="picker-search">
            <Search size={14} color="var(--text-muted)" />
            <input
              id="champion-picker-search"
              autoFocus
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search any champion (e.g. Yasuo, Malphite, Poppy, Galio)..."
            />
          </div>

          <div className="filter-pills">
            {ROLE_FILTERS.map((rf) => (
              <button
                key={rf}
                className={`pill-btn ${roleFilter === rf ? "pill-btn--active" : ""}`}
                onClick={() => setRoleFilter(rf)}
              >
                {ROLE_LABELS[rf]}
              </button>
            ))}
            {allowClear && currentChampion && (
              <button
                className="pill-btn pill-btn--danger"
                onClick={() => onSelect("")}
                title="Clear this slot"
              >
                <Trash2 size={11} /> Clear Slot
              </button>
            )}
          </div>
        </div>

        <div className="picker-grid">
          {filtered.map((champ) => {
            const isTaken =
              unavailableNames.has(champ.name.toLowerCase()) &&
              champ.name.toLowerCase() !== (currentChampion || "").toLowerCase();
            return (
              <button
                key={champ.champion_id}
                className={`picker-tile ${isTaken ? "picker-tile--taken" : ""}`}
                disabled={isTaken}
                onClick={() => onSelect(champ.name)}
                title={isTaken ? `${champ.name} is already picked or banned` : `Assign ${champ.name}`}
              >
                <ChampionPortrait name={champ.name} iconUrl={champ.icon_url} size="sm" />
                <div className="picker-tile-text">
                  <span className="picker-tile-name">{champ.name}</span>
                  <span className="picker-tile-sub">
                    {isTaken ? "Taken" : champ.damage_type || "FLEX"}
                  </span>
                </div>
              </button>
            );
          })}
          {filtered.length === 0 && (
            <div className="loading-state" style={{ gridColumn: "1 / -1" }}>
              No champions matched &ldquo;{query}&rdquo;.
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
