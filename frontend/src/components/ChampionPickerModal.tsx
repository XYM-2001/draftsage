import { AlertTriangle, RefreshCw, Search, Trash2, X } from "lucide-react";
import { memo, useDeferredValue, useMemo, useState } from "react";
import type { ChampionCatalogItem } from "../types/draft";
import { ChampionPortrait } from "./ChampionPortrait";

interface ChampionPickerModalProps {
  title: string;
  subtitle?: string;
  champions: ChampionCatalogItem[];
  catalogError?: string;
  onRetryCatalog?: () => void;
  unavailableNames: Set<string>;
  currentChampionName?: string;
  clearLabel?: string;
  onSelect: (championName: string) => void;
  onClear?: () => void;
  onClose: () => void;
}

const ROLE_FILTERS = [
  { id: "ALL", label: "All" },
  { id: "TOP", label: "TOP" },
  { id: "JUNGLE", label: "JGL" },
  { id: "MIDDLE", label: "MID" },
  { id: "BOTTOM", label: "BOT" },
  { id: "UTILITY", label: "SUP" },
] as const;

export const ChampionPickerModal = memo(function ChampionPickerModal({
  title,
  subtitle,
  champions,
  catalogError = "",
  onRetryCatalog,
  unavailableNames,
  currentChampionName,
  clearLabel,
  onSelect,
  onClear,
  onClose,
}: ChampionPickerModalProps) {
  const [query, setQuery] = useState("");
  const deferredQuery = useDeferredValue(query);
  const [roleFilter, setRoleFilter] = useState<string>("ALL");

  const indexedChampions = useMemo(
    () =>
      champions.map((c) => ({
        item: c,
        nameLow: c.name.toLowerCase(),
        keyLow: c.key.toLowerCase(),
        rolesUpper: new Set((c.roles || []).map((r) => r.toUpperCase())),
      })),
    [champions]
  );

  const filtered = useMemo(() => {
    const q = deferredQuery.trim().toLowerCase();
    return indexedChampions
      .filter((entry) => {
        if (roleFilter !== "ALL" && !entry.rolesUpper.has(roleFilter)) {
          return false;
        }
        if (!q) return true;
        return entry.nameLow.includes(q) || entry.keyLow.includes(q);
      })
      .map((entry) => entry.item);
  }, [indexedChampions, deferredQuery, roleFilter]);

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
            <h2 style={{ margin: 0 }}>{title}</h2>
            {subtitle && (
              <p className="field-hint" style={{ margin: "2px 0 0" }}>
                {subtitle}
              </p>
            )}
          </div>
          <button
            id="picker-close-btn"
            type="button"
            className="btn btn--ghost btn--icon"
            onClick={onClose}
            aria-label="Close champion picker"
          >
            <X size={16} />
          </button>
        </div>

        <div className="picker-controls">
          <div className="picker-search-wrap">
            <Search size={14} />
            <input
              id="picker-search-input"
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") {
                  const q = e.currentTarget.value.trim().toLowerCase();
                  if (!q) return;
                  const currentLow = (currentChampionName || "").toLowerCase();
                  const firstMatch = indexedChampions.find((entry) => {
                    if (roleFilter !== "ALL" && !entry.rolesUpper.has(roleFilter)) {
                      return false;
                    }
                    if (!entry.nameLow.includes(q) && !entry.keyLow.includes(q)) {
                      return false;
                    }
                    return !unavailableNames.has(entry.nameLow) || entry.nameLow === currentLow;
                  });
                  if (firstMatch) {
                    e.preventDefault();
                    onSelect(firstMatch.item.name);
                  }
                } else if (e.key === "Escape") {
                  e.stopPropagation();
                  onClose();
                }
              }}
              placeholder="Search champion..."
              autoFocus
            />
            {query && (
              <button
                type="button"
                className="meta-search-clear"
                onClick={() => setQuery("")}
                aria-label="Clear search"
              >
                <X size={12} />
              </button>
            )}
          </div>

          <div className="filter-pills">
            {ROLE_FILTERS.map((rf) => (
              <button
                key={rf.id}
                type="button"
                className={`pill-btn ${roleFilter === rf.id ? "pill-btn--gold" : ""}`}
                onClick={() => setRoleFilter(rf.id)}
              >
                {rf.label}
              </button>
            ))}
          </div>
        </div>

        <div className="picker-grid-wrap">
          {catalogError && champions.length === 0 ? (
            <div className="empty-state" role="alert" style={{ minHeight: 180 }}>
              <AlertTriangle size={18} color="#fca5a5" />
              <p>{catalogError}</p>
              {onRetryCatalog && (
                <button type="button" className="btn btn--primary" onClick={onRetryCatalog}>
                  <RefreshCw size={12} /> Retry
                </button>
              )}
            </div>
          ) : champions.length === 0 ? (
            <div className="loading-state" style={{ minHeight: 180 }}>
              <div className="spinner" />
              <span>Loading champions...</span>
            </div>
          ) : filtered.length === 0 ? (
            <div className="empty-state" style={{ padding: "28px 16px" }}>
              <p style={{ margin: 0 }}>No champions match &ldquo;{query}&rdquo;.</p>
            </div>
          ) : (
            <div className="picker-grid">
              {filtered.map((c) => {
                const low = c.name.toLowerCase();
                const isCurrent = Boolean(
                  currentChampionName && currentChampionName.toLowerCase() === low
                );
                const isTaken = unavailableNames.has(low) && !isCurrent;
                const dmgUpper = (c.damage_type || "").toUpperCase();
                const dmgLabel = dmgUpper === "MIXED" ? "MIX" : dmgUpper === "UTILITY" ? "UTIL" : dmgUpper;
                return (
                  <button
                    key={c.champion_id}
                    type="button"
                    className={`picker-champ-btn ${isCurrent ? "picker-champ-btn--current" : ""} ${
                      isTaken ? "picker-champ-btn--taken" : ""
                    }`}
                    disabled={isTaken}
                    onClick={() => onSelect(c.name)}
                    title={isTaken ? `${c.name} (unavailable)` : `Select ${c.name}`}
                  >
                    <ChampionPortrait name={c.name} iconUrl={c.icon_url} size="sm" />
                    <div className="picker-champ-meta">
                      <span className="picker-champ-name">{c.name}</span>
                      <span className="picker-champ-tags">
                        {dmgLabel && (
                          <span className={`dmg-cue dmg-cue--${dmgUpper.toLowerCase()}`}>
                            {dmgLabel}
                          </span>
                        )}
                        {isTaken && <span className="taken-tag">On Board</span>}
                        {isCurrent && <span className="picker-current-tag">Selected</span>}
                      </span>
                    </div>
                  </button>
                );
              })}
            </div>
          )}
        </div>

        <div className="modal-footer" style={{ justifyContent: onClear ? "space-between" : "flex-end" }}>
          {onClear && clearLabel && (
            <button
              id="picker-clear-btn"
              type="button"
              className="btn btn--ghost"
              style={{ color: "#fecaca", borderColor: "var(--red-border)" }}
              onClick={onClear}
            >
              <Trash2 size={13} /> {clearLabel}
            </button>
          )}
          <button type="button" className="btn btn--ghost" onClick={onClose}>
            Cancel
          </button>
        </div>
      </div>
    </div>
  );
});
