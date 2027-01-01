import {
  AlertTriangle,
  Check,
  Flame,
  Layers,
  RefreshCw,
  Scan,
  ShieldCheck,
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

function actionLabel(opt: EvaluatedAugmentOption): { text: string; tone: string } {
  if (!opt.matched) return { text: "UNLISTED", tone: "muted" };
  switch (opt.slot_action) {
    case "LOCK_IN":
      return { text: "PICK", tone: "pick" };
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
  const [actionError, setActionError] = useState<string>("");
  const [failedIconUrl, setFailedIconUrl] = useState<string>("");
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

  const ocrUnavailable = overlay?.ocr_backend === "unavailable";

  const handleScan = useCallback(async () => {
    if (ocrUnavailable) return;
    const now = Date.now();
    if (now - lastScanRef.current < 400) return;
    lastScanRef.current = now;
    setBusyAction("scan");
    setActionError("");
    try {
      const next = await api.scanOverlayScreen();
      setOverlay(next);
    } catch (err) {
      setActionError(err instanceof Error ? err.message : "Screen scan failed.");
    } finally {
      setBusyAction("");
    }
  }, [ocrUnavailable]);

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

  const handlePickSlot = useCallback(async (slotIndex: number, augName: string, matched: boolean) => {
    if (!augName || !matched) return;
    setBusyAction(`pick:${slotIndex}`);
    setActionError("");
    try {
      const next = await api.overlayAction({
        action: "pick_slot",
        slot_index: slotIndex,
        augment_name: augName,
      });
      setOverlay(next);
    } catch (err) {
      setActionError(err instanceof Error ? err.message : "Could not mark augment picked.");
    } finally {
      setBusyAction("");
    }
  }, []);

  const handleMarkRerolled = useCallback(
    async (slotIndex: number) => {
      setBusyAction(`reroll:${slotIndex}`);
      setActionError("");
      try {
        const afterRefresh = await api.overlayAction({
          action: "refresh_slot",
          slot_index: slotIndex,
        });
        const nextOffered = [0, 1, 2].map((i) =>
          i === slotIndex ? "" : afterRefresh.offered[i] || ""
        );
        const nextRefreshes = [0, 1, 2].map((i) =>
          i === slotIndex ? false : Boolean(afterRefresh.refreshes_available?.[i] ?? true)
        );
        const hasRemaining = nextOffered.some((s) => s.trim().length > 0);
        const synced = hasRemaining
          ? await api.overlayAction({
              action: "set_slots",
              offered: nextOffered,
              refreshes_available: nextRefreshes,
            })
          : await api.overlayAction({ action: "clear_offer" });
        setOverlay(synced);
      } catch (err) {
        setActionError(err instanceof Error ? err.message : "Could not clear rerolled slot.");
      } finally {
        setBusyAction("");
      }
    },
    []
  );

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

  // Fast HUD keyboard shortcuts: 1/2/3 pick matched slot, R rescan, Esc hide
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      const tag = document.activeElement?.tagName ?? "";
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (e.key === "Escape") {
        e.preventDefault();
        void handleHide();
      } else if ((e.key === "r" || e.key === "R") && !ocrUnavailable) {
        e.preventDefault();
        void handleScan();
      } else if ((e.key === "1" || e.key === "2" || e.key === "3") && evaluation) {
        const slotIdx = Number(e.key) - 1;
        const target = evaluation.ranked_options.find((o) => o.slot_index === slotIdx);
        if (target?.name && target.matched) {
          e.preventDefault();
          void handlePickSlot(slotIdx, target.name, target.matched);
        }
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [evaluation, handleHide, handlePickSlot, handleScan, ocrUnavailable]);

  const opacity = overlay?.opacity ?? 0.94;
  const compact = Boolean(overlay?.compact_mode);
  const champName =
    overlay?.champion_name || (liveGame?.in_game ? liveGame.champion_name : "") || "Mayhem HUD";
  const champIcon =
    overlay?.champion_icon_url || (liveGame?.in_game ? liveGame.icon_url : "") || "";
  const showIcon = Boolean(champIcon && failedIconUrl !== champIcon);
  const errorText = actionError || overlay?.last_scan_error || "";

  const verdictTone = useMemo(() => {
    if (!evaluation) return "neutral";
    if (evaluation.verdict === "LOCK_IN") return "lock";
    if (evaluation.verdict === "REFRESH_ALL" || evaluation.verdict === "REFRESH_WEAK_SLOTS") {
      return "refresh";
    }
    return "keep";
  }, [evaluation]);

  const renderVerdictIcon = () => {
    if (!evaluation) return null;
    if (evaluation.verdict === "LOCK_IN") return <Flame size={14} />;
    if (evaluation.verdict === "PICK_BEST_NO_REFRESH") return <Check size={14} />;
    if (evaluation.verdict === "KEEP_OR_FREE_ROLL") return <ShieldCheck size={14} />;
    return <RefreshCw size={14} />;
  };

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
          {showIcon ? (
            <img
              src={champIcon}
              alt={champName}
              className="hud-champ-icon"
              decoding="async"
              onError={() => setFailedIconUrl(champIcon)}
            />
          ) : (
            <span className="hud-champ-fallback">
              <Layers size={13} />
            </span>
          )}
          <div className="hud-brand-text">
            <span className="hud-champ-name">{champName}</span>
            <span className={`hud-status-pill ${wsConnected ? "hud-status-pill--live" : ""}`}>
              {overlay?.ocr_scanning
                ? "SCANNING"
                : overlay?.source === "auto_ocr"
                ? `OCR${overlay.detection_confidence ? ` · ${Math.round(overlay.detection_confidence * 100)}%` : ""}`
                : liveGame?.in_game
                ? `LV ${liveGame.level}`
                : "READY"}
            </span>
          </div>
        </div>

        <div className="hud-controls">
          <button
            id="hud-scan-btn"
            type="button"
            className="hud-icon-btn"
            onClick={() => void handleScan()}
            disabled={ocrUnavailable || busyAction === "scan" || overlay?.ocr_scanning}
            title={ocrUnavailable ? "Screen OCR unavailable on this OS" : "Scan screen (R)"}
          >
            <Scan size={12} />
            <span>{overlay?.ocr_scanning ? "Scanning" : "Scan"}</span>
          </button>
          <button
            id="hud-hide-btn"
            type="button"
            className="hud-icon-btn hud-icon-btn--close"
            onClick={() => void handleHide()}
            title="Hide HUD (Esc)"
            aria-label="Hide HUD overlay"
          >
            ×
          </button>
        </div>
      </header>

      {errorText && (
        <div className="hud-error-bar" role="alert">
          <AlertTriangle size={12} style={{ flexShrink: 0 }} />
          <span>{errorText}</span>
        </div>
      )}

      {/* Main Content */}
      {evaluation && slotCards.length > 0 ? (
        <div className="hud-body">
          <div className={`hud-verdict-strip hud-verdict-strip--${verdictTone}`}>
            <div className="hud-verdict-main">
              {renderVerdictIcon()}
              <span className="hud-verdict-headline">{evaluation.headline}</span>
            </div>
          </div>

          {!compact && (
            <div className="hud-cards-grid">
              {slotCards.map((opt) => {
                const effScore = opt.effective_strength_score ?? opt.strength_score;
                const effGrade = opt.effective_grade || opt.grade;
                const isBest = opt.matched && opt.slot_index === evaluation.recommended_pick_slot;
                const isRefresh = opt.matched && evaluation.slots_to_refresh.includes(opt.slot_index);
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
                      {opt.matched && <span className={gradeClass(effGrade)}>{effGrade}</span>}
                    </div>

                    <div className="hud-card-title-row">
                      <span className="hud-card-name" title={opt.name}>
                        {opt.name}
                      </span>
                    </div>

                    {opt.matched && (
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
                    )}

                    <div className="hud-card-actions">
                      <button
                        type="button"
                        className={`hud-pick-btn ${isBest ? "hud-pick-btn--primary" : ""}`}
                        onClick={() => void handlePickSlot(opt.slot_index, opt.name, opt.matched)}
                        disabled={Boolean(busyAction) || !opt.matched}
                        title={
                          opt.matched
                            ? `Mark ${opt.name} picked (${opt.slot_index + 1})`
                            : "Unlisted augment"
                        }
                      >
                        <Check size={11} /> Pick
                      </button>
                      {opt.refresh_available && (
                        <button
                          type="button"
                          className="hud-reroll-btn"
                          onClick={() => void handleMarkRerolled(opt.slot_index)}
                          disabled={Boolean(busyAction)}
                          title="Mark slot rerolled and clear"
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
        </div>
      ) : (
        <div className="hud-standby">
          <div className="hud-standby-text">
            <Layers size={14} />
            <span>
              {ocrUnavailable
                ? "Screen OCR unavailable on this OS. Enter cards in Augments."
                : "Waiting for augment cards."}
            </span>
          </div>
          {(overlay?.picked_augments?.length ?? 0) > 0 && (
            <span className="hud-picked-count">
              Picked: {overlay?.picked_augments.join(" · ")}
            </span>
          )}
        </div>
      )}
    </div>
  );
}
