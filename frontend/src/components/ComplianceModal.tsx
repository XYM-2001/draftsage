import { AlertTriangle, CheckCircle2, ShieldCheck, X } from "lucide-react";
import type { ComplianceAuditReport } from "../types/draft";

interface ComplianceModalProps {
  report: ComplianceAuditReport | null;
  loading: boolean;
  onClose: () => void;
}

export function ComplianceModal({ report, loading, onClose }: ComplianceModalProps) {
  return (
    <div
      className="backdrop backdrop--center"
      onClick={onClose}
      role="dialog"
      aria-modal="true"
      aria-label="Riot Games Compliance Audit"
    >
      <div className="modal" onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
            <ShieldCheck size={20} color="var(--emerald)" />
            <h2>Riot Games Compliance Audit</h2>
          </div>
          <button id="close-compliance-btn" className="btn btn--ghost btn--icon" onClick={onClose} aria-label="Close modal">
            <X size={16} />
          </button>
        </div>

        <div className="modal-body">
          {loading || !report ? (
            <div className="loading-state">
              <div className="spinner" />
              <span>Running live Riot Games compliance verification...</span>
            </div>
          ) : (
            <>
              <div
                className={`status-chip ${report.passed ? "status-chip--live" : "status-chip--failover"}`}
                style={{ borderRadius: 10, padding: "11px 14px", justifyContent: "space-between", width: "100%" }}
              >
                <span style={{ display: "inline-flex", alignItems: "center", gap: 8, fontWeight: 600 }}>
                  {report.passed ? <CheckCircle2 size={16} /> : <AlertTriangle size={16} />}
                  {report.passed
                    ? "All Riot Developer & Game Integrity Policies Verified"
                    : "Compliance Issues Detected"}
                </span>
                <span className="mono">
                  {report.passed_count}/{report.total_count} PASS
                </span>
              </div>

              <div className="form-section">
                <h3>Strict Read-Only LCU Allowlist (GET Only)</h3>
                <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
                  {report.allowed_lcu_endpoints.map((ep) => (
                    <span key={ep} className="meta-pill">
                      GET {ep}
                    </span>
                  ))}
                </div>
                <span className="field-hint">
                  Zero game memory reading (Oct 6, 2026 Policy), zero auto-pick/ban/accept, zero teammate scouting or
                  de-anonymization in Ranked Solo/Duo Champion Select.
                </span>
              </div>

              <div className="form-section">
                <h3>Automated Policy Verification Checks</h3>
                <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
                  {report.checks.map((c) => (
                    <div key={c.check_id} className="check-row">
                      {c.passed ? (
                        <CheckCircle2 size={16} className="check-icon--pass" />
                      ) : (
                        <AlertTriangle size={16} className="check-icon--fail" />
                      )}
                      <div>
                        <div className="check-title">{c.title}</div>
                        <div className="check-detail">{c.details}</div>
                        <div className="check-ref">
                          {c.category} · {c.reference}
                        </div>
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              <div className="form-section">
                <h3>Required Riot Legal Boilerplate</h3>
                <p className="comp-note" style={{ background: "var(--bg-surface-2)", padding: 12, borderRadius: 8 }}>
                  {report.legal_disclaimer}
                </p>
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
