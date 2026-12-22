import { Clock, Zap } from "lucide-react";
import { memo, useEffect, useState } from "react";

function useCountdownSeconds(
  isMyTurn: boolean,
  timeLeftMs: number,
  draftFingerprint: string
): number {
  const [secondsLeft, setSecondsLeft] = useState<number>(() =>
    isMyTurn && timeLeftMs > 0 ? Math.max(0, Math.ceil(timeLeftMs / 1000)) : 0
  );

  useEffect(() => {
    const targetMs = isMyTurn && timeLeftMs > 0 ? timeLeftMs : 0;
    const deadline = Date.now() + targetMs;
    const syncRemaining = () => {
      const next = targetMs > 0 ? Math.max(0, Math.ceil((deadline - Date.now()) / 1000)) : 0;
      setSecondsLeft((prev) => (prev === next ? prev : next));
    };
    const initTimer = window.setTimeout(syncRemaining, 0);
    if (targetMs <= 0) {
      return () => window.clearTimeout(initTimer);
    }
    const interval = window.setInterval(() => {
      if (!document.hidden) syncRemaining();
    }, 1000);
    const onVisibility = () => {
      if (!document.hidden) syncRemaining();
    };
    document.addEventListener("visibilitychange", onVisibility);
    return () => {
      window.clearTimeout(initTimer);
      window.clearInterval(interval);
      document.removeEventListener("visibilitychange", onVisibility);
    };
  }, [isMyTurn, timeLeftMs, draftFingerprint]);

  return secondsLeft;
}

interface TurnCountdownProps {
  isMyTurn: boolean;
  timeLeftMs: number;
  draftFingerprint: string;
}

export const TurnCountdownPill = memo(function TurnCountdownPill({
  isMyTurn,
  timeLeftMs,
  draftFingerprint,
}: TurnCountdownProps) {
  const secondsLeft = useCountdownSeconds(isMyTurn, timeLeftMs, draftFingerprint);
  if (!isMyTurn || secondsLeft <= 0) return null;
  const isUrgent = secondsLeft <= 10;
  return (
    <>
      <span>·</span>
      <span className={`clock-pill ${isUrgent ? "clock-pill--urgent" : ""}`}>
        <Clock size={11} /> {secondsLeft}s
      </span>
    </>
  );
});

interface TurnTimerProgressBarProps extends TurnCountdownProps {
  isAramMode: boolean;
  isBanTurn: boolean;
}

export const TurnTimerProgressBar = memo(function TurnTimerProgressBar({
  isMyTurn,
  timeLeftMs,
  draftFingerprint,
  isAramMode,
  isBanTurn,
}: TurnTimerProgressBarProps) {
  const secondsLeft = useCountdownSeconds(isMyTurn, timeLeftMs, draftFingerprint);
  if (!isMyTurn) return null;
  const isTimedTurn = timeLeftMs > 0;
  const isUrgent = isTimedTurn && secondsLeft <= 10;
  const timerPct =
    secondsLeft > 0
      ? Math.min(100, Math.max(4, (secondsLeft / (isAramMode ? 60 : 30)) * 100))
      : isTimedTurn
      ? 0
      : 100;
  return (
    <div
      className="timer-track"
      title={isTimedTurn ? `Phase timer: ${secondsLeft}s remaining` : "Active turn"}
    >
      <div
        className={`timer-fill ${isBanTurn || isUrgent ? "timer-fill--ban" : ""}`}
        style={{ width: `${timerPct}%` }}
      />
    </div>
  );
});

interface AiRefiningPillProps {
  active: boolean;
  resetKey?: string;
}

export const AiRefiningPill = memo(function AiRefiningPill({
  active,
  resetKey = "",
}: AiRefiningPillProps) {
  const [refiningSeconds, setRefiningSeconds] = useState(0);

  useEffect(() => {
    const resetTimer = window.setTimeout(() => setRefiningSeconds(0), 0);
    if (!active) {
      return () => window.clearTimeout(resetTimer);
    }
    const startedAt = Date.now();
    const syncElapsed = () => {
      setRefiningSeconds(Math.max(1, Math.floor((Date.now() - startedAt) / 1000)));
    };
    const interval = window.setInterval(() => {
      if (!document.hidden) syncElapsed();
    }, 1000);
    const onVisibility = () => {
      if (!document.hidden) syncElapsed();
    };
    document.addEventListener("visibilitychange", onVisibility);
    return () => {
      window.clearTimeout(resetTimer);
      window.clearInterval(interval);
      document.removeEventListener("visibilitychange", onVisibility);
    };
  }, [active, resetKey]);

  if (!active) return null;
  return (
    <span
      className="meta-pill"
      style={{
        borderColor: "rgba(31, 209, 141, 0.5)",
        color: "var(--emerald)",
        display: "inline-flex",
        alignItems: "center",
        gap: 6,
      }}
    >
      <Zap size={11} />{" "}
      {refiningSeconds > 0
        ? `Instant (Non-LLM) · AI running in background (${refiningSeconds}s)...`
        : "Instant (Non-LLM) · AI running in background..."}
    </span>
  );
});
