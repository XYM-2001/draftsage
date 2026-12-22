import {
  Check,
  EyeOff,
  Flame,
  Maximize2,
  Minimize2,
  RefreshCw,
  RotateCcw,
  Scan,
  Sparkles,
  Zap,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api, buildWsUrl } from "../lib/api";
import type {
  EvaluatedAugmentOption,
  LiveGameState,
  MayhemOverlayState,
} from "../types/draft";

function gradeClass(grade: string): string {
  switch (grade) {
    case "S+":
      return "aug-grade aug-grade--splus";
    case "S":
      return "aug-grade aug-grade--s";
    case "A":
      return "aug-grade aug-grade--a";
    case "B":
      return "aug-grade aug-grade--b";
    case "C":
      return "aug-grade aug-grade--c";
    default:
      return "aug-grade aug-grade--d";
  }
}

function rarityClass(rarity: string): string {
  switch (rarity) {
    case "prismatic":
      return "aug-rarity aug-rarity--prismatic";
    case "gold":
      return "aug-rarity aug-rarity--gold";
    case "silver":
      return "aug-rarity aug-rarity--silver";
    default:
      return "aug-rarity";
  }
}

function actionLabel(opt: EvaluatedAugmentOption): { text: string; tone: string } {
  switch (opt.slot_action) {
    case "LOCK_IN":
      return { text: "PICK THIS", tone: "pick" };
    case "REFRESH":
      return { text: "REFRESH", tone: "refresh" };
    case "FREE_ROLL":
      return { text: "FREE ROLL", tone: "free" };
    case "KEEP_BACKUP":
      return { text: "KEEP", tone: "keep" };
    default:
      return { text: "NO REROLL", tone: "muted" };
  }
}

function formatDelta(val: number | undefined): string {
  if (typeof val !== "number" || Math.abs(val) < 0.8) return "";
  return val > 0 ? `+${val.toFixed(1)}` : val.toFixed(1);
}

export function MayhemOverlayHUD() {
  const [overlay, setOverlay] = useState<MayhemOverlayState | null>(null);
  const [liveGame, setLiveGame] = useState<LiveGameState | null>(null);
  const [wsConnected, setWsConnected] = useState(false);
  const [busyAction, setBusyAction] = useState<string>("");
  const lastScanRef = useRef(0);

  const hasWsOverlayRef = useRef(false);

  const syncInitial = useCallback(async () => {
    try {
      const ov = await api.getOverlayState();
      if (!hasWsOverlayRef.current) {
        setOverlay(ov);
      }
    } catch {
      // Initial fetch will retry via WebSocket push
    }
  }, []);

  useEffect(() => {
    const t = window.setTimeout(() => {
      void syncInitial();
    }, 0);
    return () => window.clearTimeout(t);
  }, [syncInitial]);

  useEffect(() => {
    let ws: WebSocket | null = null;
    let reconnectTimer: number | null = null;
    let pingTimer: number | null = null;
    let delay = 1200;
    let disposed = false;

    const connect = () => {
      if (disposed) return;
      ws = new WebSocket(buildWsUrl("overlay"));
      ws.onopen = () => {
        setWsConnected(true);
        delay = 1200;
        if (pingTimer) window.clearInterval(pingTimer);
        pingTimer = window.setInterval(() => {
          if (!document.hidden && ws && ws.readyState === WebSocket.OPEN) ws.send("ping");
        }, 60_000);
      };
      ws.onclose = () => {
        setWsConnected(false);
        if (pingTimer) {
          window.clearInterval(pingTimer);
          pingTimer = null;
        }
        if (!disposed) {
          const wait = delay;
          delay = Math.min(delay * 2, 10_000);
          reconnectTimer = window.setTimeout(connect, wait);
        }
      };
      ws.onmessage = (evt) => {
        try {
          const msg = JSON.parse(evt.data) as { type: string; payload: unknown };
          if (msg.type === "mayhem_overlay_state" && msg.payload) {
            hasWsOverlayRef.current = true;
            setOverlay(msg.payload as MayhemOverlayState);
          } else if (msg.type === "live_game_state" && msg.payload) {
            setLiveGame(msg.payload as LiveGameState);
          }
        } catch {
          // ignore malformed WS frames
        }
      };
    };

    connect();
    return () => {
      disposed = true;
      if (reconnectTimer) window.clearTimeout(reconnectTimer);
      if (pingTimer) window.clearInterval(pingTimer);
      if (ws) ws.close();
    };
  }, []);

  const handleScan = useCallback(async () => {
    const now = Date.now();
    if (now - lastScanRef.current < 400) return;
    lastScanRef.current = now;
    setBusyAction("scan");
    try {
      const next = await api.scanOverlayScreen();
      setOverlay(next);
    } catch {
      // keep previous overlay state
    } finally {
      setBusyAction("");
    }
  }, []);

  const handleHide = useCallback(async () => {
    setBusyAction("hide");
    try {
      const next = await api.hideOverlay();
      setOverlay(next);
      if (!next.native_overlay_supported && !next.visible) {
        window.close();
      }
    } catch {
      window.close();
    } finally {
      setBusyAction("");
    }
  }, []);

  const handleToggleCompact = useCallback(async () => {
    setBusyAction("compact");
    try {
      const next = await api.overlayAction({ action: "toggle_compact" });
      setOverlay(next);
    } catch {
      // ignore transient error
    } finally {
      setBusyAction("");
    }
  }, []);

  const handlePickSlot = useCallback(async (slotIndex: number, augName: string) => {
    if (!augName) return;
    setBusyAction(`pick:${slotIndex}`);
    try {
      const next = await api.overlayAction({
        action: "pick_slot",
        slot_index: slotIndex,
        augment_name: augName,
      });
      setOverlay(next);
    } catch {
      // ignore transient error
    } finally {
      setBusyAction("");
    }
  }, []);

  const handleMarkRerolled = useCallback(async (slotIndex: number) => {
    setBusyAction(`reroll:${slotIndex}`);
    try {
      const next = await api.overlayAction({
        action: "refresh_slot",
        slot_index: slotIndex,
      });
      setOverlay(next);
    } catch {
      // ignore transient error
    } finally {
      setBusyAction("");
    }
  }, []);

  const handleResetMatch = useCallback(async () => {
    setBusyAction("reset");
    try {
      const next = await api.overlayAction({ action: "reset_match" });
      setOverlay(next);
    } catch {
      // ignore transient error
    } finally {
      setBusyAction("");
    }
  }, []);

  const evaluation = overlay?.evaluation ?? null;

  // Preserve League's 3-column screen order (left = slot 0, mid = slot 1, right = slot 2)
  const slotCards = useMemo(() => {
    if (!evaluation) return [];
    const bySlot = new Map<number, EvaluatedAugmentOption>();
    for (const opt of evaluation.ranked_options) {
      bySlot.set(opt.slot_index, opt);
    }
    return [0, 1, 2]
      .map((idx) => bySlot.get(idx) ?? null)
      .filter((x): x is EvaluatedAugmentOption => x !== null);
  }, [evaluation]);

  // Fast HUD keyboard shortcuts: 1/2/3 pick slot, R rescan, Esc hide
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      const tag = document.activeElement?.tagName ?? "";
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (e.key === "Escape") {
        e.preventDefault();
        void handleHide();
      } else if (e.key === "r" || e.key === "R") {
        e.preventDefault();
        void handleScan();
      } else if ((e.key === "1" || e.key === "2" || e.key === "3") && evaluation) {
        const slotIdx = Number(e.key) - 1;
        const target = evaluation.ranked_options.find((o) => o.slot_index === slotIdx);
        if (target?.name) {
          e.preventDefault();
          void handlePickSlot(slotIdx, target.name);
        }
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [evaluation, handleHide, handlePickSlot, handleScan]);

  const opacity = overlay?.opacity ?? 0.94;
  const compact = Boolean(overlay?.compact_mode);
  const champName =
    overlay?.champion_name || (liveGame?.in_game ? liveGame.champion_name : "") || "ARAM: Mayhem";
  const champIcon =
    overlay?.champion_icon_url || (liveGame?.in_game ? liveGame.icon_url : "") || "";

  const verdictTone = useMemo(() => {
    if (!evaluation) return "neutral";
    if (evaluation.verdict === "LOCK_IN") return "lock";
    if (evaluation.verdict === "REFRESH_ALL" || evaluation.verdict === "REFRESH_WEAK_SLOTS") {
      return "refresh";
    }
    return "keep";
  }, [evaluation]);

  return (
    <div
      className={`hud-root ${compact ? "hud-root--compact" : ""}`}
      style={{ opacity }}
      role="region"
      aria-label="DraftSage In-Game Augment HUD"
    >
      {/* Frameless Top Bar (draggable via pywebview-drag-area) */}
      <header className="hud-topbar pywebview-drag-area">
        <div className="hud-brand">
          {champIcon ? (
            <img src={champIcon} alt={champName} className="hud-champ-icon" decoding="async" />
          ) : (
            <span className="hud-champ-fallback">
              <Sparkles size={13} />
            </span>
          )}
          <div className="hud-brand-text">
            <span className="hud-champ-name">{champName}</span>
            <span className={`hud-status-pill ${wsConnected ? "hud-status-pill--live" : ""}`}>
              {overlay?.ocr_scanning
                ? "SCANNING"
                : overlay?.source === "auto_ocr"
                ? `AUTO OCR${overlay.detection_confidence ? ` · ${Math.round(overlay.detection_confidence * 100)}%` : ""}`
                : liveGame?.in_game
                ? `LVL ${liveGame.level} · LIVE`
                : "READY"}
            </span>
          </div>
          {evaluation?.context_summary && evaluation.context_summary.length > 0 && (
            <div className="hud-context-chips">
              {evaluation.context_summary.slice(0, 3).map((chip) => (
                <span key={chip} className="hud-context-chip">
                  {chip}
                </span>
              ))}
            </div>
          )}
        </div>

        <div className="hud-controls">
          <button
            id="hud-scan-btn"
            type="button"
            className="hud-icon-btn"
            onClick={() => void handleScan()}
            disabled={busyAction === "scan" || overlay?.ocr_scanning}
            title="Capture screen & OCR augment cards (R)"
          >
            <Scan size={12} />
            <span>{overlay?.ocr_scanning ? "Scanning" : "Scan"}</span>
          </button>
          <button
            id="hud-compact-btn"
            type="button"
            className="hud-icon-btn"
            onClick={() => void handleToggleCompact()}
            disabled={busyAction === "compact"}
            title={compact ? "Expand full 3-card HUD" : "Compact top bar mode"}
          >
            {compact ? <Maximize2 size={12} /> : <Minimize2 size={12} />}
          </button>
          {(overlay?.picked_augments?.length ?? 0) > 0 && (
            <button
              id="hud-reset-btn"
              type="button"
              className="hud-icon-btn"
              onClick={() => void handleResetMatch()}
              disabled={busyAction === "reset"}
              title="Reset picked augments for new match"
            >
              <RotateCcw size={12} />
            </button>
          )}
          <button
            id="hud-hide-btn"
            type="button"
            className="hud-icon-btn hud-icon-btn--close"
            onClick={() => void handleHide()}
            title="Hide HUD overlay (Esc)"
          >
            <EyeOff size={12} />
          </button>
        </div>
      </header>

      {/* Main Content */}
      {evaluation && slotCards.length > 0 ? (
        <div className="hud-body">
          <div className={`hud-verdict-strip hud-verdict-strip--${verdictTone}`}>
            <div className="hud-verdict-main">
              {evaluation.verdict === "LOCK_IN" ? (
                <Flame size={14} />
              ) : (
                <RefreshCw size={14} />
              )}
              <span className="hud-verdict-headline">{evaluation.headline}</span>
              <span className="hud-engine-tag">
                <Zap size={10} /> Instant · 0 AI
              </span>
            </div>
            {!compact && evaluation.refresh_factors && evaluation.refresh_factors.length > 0 && (() => {
              const hudFactors = evaluation.refresh_factors
                .filter((rf) => !rf.toLowerCase().startsWith("live factors:"))
                .slice(0, 2);
              return hudFactors.length > 0 ? (
                <div className="hud-refresh-factors">
                  {hudFactors.map((rf) => (
                    <span key={rf} className="hud-factor-pill" title={rf}>
                      {rf}
                    </span>
                  ))}
                </div>
              ) : null;
            })()}
          </div>

          {!compact && (
            <div className="hud-cards-grid">
              {slotCards.map((opt) => {
                const effScore = opt.effective_strength_score ?? opt.strength_score;
                const effGrade = opt.effective_grade || opt.grade;
                const isBest = opt.slot_index === evaluation.recommended_pick_slot;
                const isRefresh = evaluation.slots_to_refresh.includes(opt.slot_index);
                const badge = actionLabel(opt);
                const deltaStr = formatDelta(opt.context_delta);

                return (
                  <article
                    key={`${opt.slot_index}-${opt.name}`}
                    className={`hud-card ${isBest ? "hud-card--best" : ""} ${
                      isRefresh ? "hud-card--refresh" : ""
                    }`}
                  >
                    <div className="hud-card-head">
                      <span className="hud-slot-num">#{opt.slot_index + 1}</span>
                      <span className={`hud-action-pill hud-action-pill--${badge.tone}`}>
                        {badge.text}
                      </span>
                      <span className={gradeClass(effGrade)}>{effGrade}</span>
                    </div>

                    <div className="hud-card-title-row">
                      <span className="hud-card-name" title={opt.name}>
                        {opt.name}
                      </span>
                      {opt.rarity !== "unknown" && (
                        <span className={rarityClass(opt.rarity)}>{opt.rarity}</span>
                      )}
                    </div>

                    <div className="hud-meter-row">
                      <div className="mayhem-strength-meter">
                        <div
                          className={`mayhem-strength-fill ${
                            effScore >= 78
                              ? "mayhem-strength-fill--high"
                              : effScore >= 52
                              ? "mayhem-strength-fill--mid"
                              : "mayhem-strength-fill--low"
                          }`}
                          style={{ width: `${Math.max(4, Math.min(100, effScore))}%` }}
                        />
                      </div>
                      <span className="hud-score-val mono">{effScore.toFixed(0)}</span>
                      {deltaStr && (
                        <span
                          className={`mayhem-delta-chip ${
                            (opt.context_delta ?? 0) >= 0
                              ? "mayhem-delta-chip--pos"
                              : "mayhem-delta-chip--neg"
                          }`}
                        >
                          {deltaStr}
                        </span>
                      )}
                    </div>

                    <div className="hud-tags-row">
                      {opt.strength_band && (
                        <span className="hud-band-tag">{opt.strength_band}</span>
                      )}
                      {opt.sample_confidence === "low" && (
                        <span className="hud-low-sample" title="Limited pick sample on OP.GG">
                          Low Sample
                        </span>
                      )}
                      {(opt.factor_tags || []).slice(0, 2).map((tag) => (
                        <span key={tag} className="mayhem-factor-tag">
                          {tag}
                        </span>
                      ))}
                    </div>

                    <div className="hud-card-actions">
                      <button
                        type="button"
                        className={`hud-pick-btn ${isBest ? "hud-pick-btn--primary" : ""}`}
                        onClick={() => void handlePickSlot(opt.slot_index, opt.name)}
                        disabled={Boolean(busyAction)}
                        title={`Mark ${opt.name} picked (Key ${opt.slot_index + 1})`}
                      >
                        <Check size={11} /> Pick ({opt.slot_index + 1})
                      </button>
                      {opt.refresh_available && (
                        <button
                          type="button"
                          className="hud-reroll-btn"
                          onClick={() => void handleMarkRerolled(opt.slot_index)}
                          disabled={Boolean(busyAction)}
                          title="Mark slot refresh used"
                        >
                          <RefreshCw size={11} /> Rerolled
                        </button>
                      )}
                    </div>
                  </article>
                );
              })}
            </div>
          )}
          {!compact && (
            <div className="hud-shortcut-hint">
              <span><kbd>1</kbd>–<kbd>3</kbd> Pick</span>
              <span>·</span>
              <span><kbd>R</kbd> Scan</span>
              <span>·</span>
              <span><kbd>Esc</kbd> Hide</span>
            </div>
          )}
        </div>
      ) : (
        <div className="hud-standby">
          <div className="hud-standby-text">
            <Sparkles size={14} />
            <span>
              {overlay?.ocr_backend === "unavailable"
                ? "Auto screen OCR unavailable on this OS — select cards in DraftSage or enter a live ARAM: Mayhem game to inspect picks here."
                : "Standing by for in-game Augment cards — HUD updates automatically as soon as 3 cards appear."}
            </span>
          </div>
          <div className="hud-standby-meta">
            {(overlay?.picked_augments?.length ?? 0) > 0 && (
              <span className="hud-picked-count">
                Picked: {overlay?.picked_augments.join(" · ")}
              </span>
            )}
            <button
              type="button"
              className="hud-icon-btn"
              onClick={() => void handleScan()}
              disabled={busyAction === "scan" || overlay?.ocr_scanning}
            >
              <Scan size={12} /> Scan Screen Now
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
