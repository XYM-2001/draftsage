import { memo } from "react";
import type { CompScorecard } from "../types/draft";

interface CompScoreCardProps {
  scorecard: CompScorecard;
  mySide: "blue" | "red";
  compact?: boolean;
}

function edgeTone(edge: number): "pos" | "neg" | "even" {
  if (edge >= 3) return "pos";
  if (edge <= -3) return "neg";
  return "even";
}

function formatEdge(edge: number): string {
  if (edge === 0) return "Even";
  return edge > 0 ? `+${edge}` : String(edge);
}

interface FactorRowProps {
  label: string;
  myVal: number;
  enemyVal: number;
  suffix?: string;
}

function FactorRow({ label, myVal, enemyVal, suffix }: FactorRowProps) {
  const sum = Math.max(1, myVal + enemyVal);
  const myPct = Math.round((myVal / sum) * 100);
  const enPct = 100 - myPct;
  return (
    <div className="comp-factor-row">
      <span className={`comp-factor-num mono ${myVal > enemyVal ? "comp-factor-num--lead" : ""}`}>
        {myVal}
      </span>
      <div className="comp-factor-center">
        <div className="comp-factor-label">
          <span>{label}</span>
          {suffix && <span className="comp-factor-sub mono">{suffix}</span>}
        </div>
        <div className="comp-factor-track" aria-hidden="true">
          <div className="comp-factor-fill comp-factor-fill--my" style={{ width: `${myPct}%` }} />
          <div className="comp-factor-fill comp-factor-fill--enemy" style={{ width: `${enPct}%` }} />
        </div>
      </div>
      <span className={`comp-factor-num mono ${enemyVal > myVal ? "comp-factor-num--enemy-lead" : ""}`}>
        {enemyVal}
      </span>
    </div>
  );
}

export const CompScoreCard = memo(function CompScoreCard({
  scorecard,
  mySide,
  compact = false,
}: CompScoreCardProps) {
  const { my_team: my, enemy_team: enemy } = scorecard;
  const tone = edgeTone(scorecard.edge_score);
  const myLabel = mySide === "blue" ? "Blue Team" : "Red Team";
  const enemyLabel = mySide === "blue" ? "Red Team" : "Blue Team";
  const total = Math.max(1, my.score + enemy.score);
  const myShare = Math.round((my.score / total) * 100);
  const enShare = 100 - myShare;

  if (compact) {
    return (
      <section
        id="comp-scorecard"
        className="comp-scorecard comp-scorecard--compact"
        aria-label="5v5 Team Comp Score"
      >
        <div className="comp-score-compact-side">
          <span className="comp-score-compact-lbl">You</span>
          <strong className="mono">{my.score}</strong>
          <span className={`comp-grade-badge comp-grade-badge--${my.grade.toLowerCase()}`}>{my.grade}</span>
        </div>
        <span className={`comp-verdict-pill comp-verdict-pill--${tone}`}>
          {scorecard.verdict} · {formatEdge(scorecard.edge_score)}
        </span>
        <div className="comp-score-compact-side">
          <span className={`comp-grade-badge comp-grade-badge--${enemy.grade.toLowerCase()}`}>
            {enemy.grade}
          </span>
          <strong className="mono">{enemy.score}</strong>
          <span className="comp-score-compact-lbl">Enemy</span>
        </div>
      </section>
    );
  }

  const strengthNote = scorecard.key_matchup_note || my.highlights[0] || enemy.highlights[0] || "";
  const watchNote = my.warnings[0] || (scorecard.edge_score <= -3 ? enemy.highlights[0] : "") || "";

  return (
    <section id="comp-scorecard" className="comp-scorecard" aria-label="5v5 Team Comp Score">
      <div className="comp-scorecard-hero">
        <div className="comp-hero-team comp-hero-team--my">
          <div className="comp-hero-title-row">
            <span className={`comp-hero-name comp-hero-name--${mySide}`}>{myLabel}</span>
            <span className="comp-hero-you">YOU</span>
          </div>
          <div className="comp-hero-score-row">
            <strong className="comp-hero-score mono">{my.score}</strong>
            <span className={`comp-grade-badge comp-grade-badge--${my.grade.toLowerCase()}`}>{my.grade}</span>
          </div>
          {my.archetype && <span className="comp-hero-arch">{my.archetype}</span>}
        </div>

        <div className="comp-hero-mid">
          <span className={`comp-verdict-pill comp-verdict-pill--${tone}`}>{scorecard.verdict}</span>
          <span className={`comp-edge-num mono comp-edge-num--${tone}`}>
            {formatEdge(scorecard.edge_score)}
          </span>
        </div>

        <div className="comp-hero-team comp-hero-team--enemy">
          <div className="comp-hero-title-row comp-hero-title-row--end">
            <span
              className={`comp-hero-name comp-hero-name--${mySide === "blue" ? "red" : "blue"}`}
            >
              {enemyLabel}
            </span>
          </div>
          <div className="comp-hero-score-row comp-hero-score-row--end">
            <span className={`comp-grade-badge comp-grade-badge--${enemy.grade.toLowerCase()}`}>
              {enemy.grade}
            </span>
            <strong className="comp-hero-score mono">{enemy.score}</strong>
          </div>
          {enemy.archetype && <span className="comp-hero-arch">{enemy.archetype}</span>}
        </div>
      </div>

      <div className="comp-scorecard-bar" role="img" aria-label={`Team score ${my.score} to ${enemy.score}`}>
        <div className="comp-scorecard-bar-my" style={{ width: `${myShare}%` }} />
        <div className="comp-scorecard-bar-enemy" style={{ width: `${enShare}%` }} />
      </div>

      <div className="comp-scorecard-factors">
        <FactorRow
          label="Win Rate"
          myVal={my.win_rate_score}
          enemyVal={enemy.win_rate_score}
          suffix={`${my.avg_meta_wr.toFixed(1)}% vs ${enemy.avg_meta_wr.toFixed(1)}%`}
        />
        <FactorRow label="Counters" myVal={my.matchup_score} enemyVal={enemy.matchup_score} />
        <FactorRow label="Synergy" myVal={my.synergy_score} enemyVal={enemy.synergy_score} />
        <FactorRow label="Balance" myVal={my.structure_score} enemyVal={enemy.structure_score} />
      </div>

      {scorecard.personal_note && (
        <div
          id="comp-scorecard-personal"
          className={`comp-scorecard-personal ${
            scorecard.personal_delta < 0 ? "comp-scorecard-personal--warn" : ""
          }`}
        >
          {scorecard.personal_note}
        </div>
      )}

      {(strengthNote || (watchNote && watchNote !== strengthNote)) && (
        <div className="comp-scorecard-notes">
          {strengthNote && <span className="comp-note-item">{strengthNote}</span>}
          {watchNote && watchNote !== strengthNote && (
            <span className="comp-note-item comp-note-item--warn">{watchNote}</span>
          )}
        </div>
      )}
    </section>
  );
});
