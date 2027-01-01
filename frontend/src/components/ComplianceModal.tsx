import { AlertTriangle, CheckCircle2, RefreshCw, ShieldCheck, X } from "lucide-react";
import type { ComplianceAuditReport } from "../types/draft";

interface ComplianceModalProps {
  report: ComplianceAuditReport | null;
  loading: boolean;
  error?: string;
  onRetry?: () => void;
  onClose: () => void;
}

export function ComplianceModal({
  report,
  loading,
  error = "",
  onRetry,
  onClose,
}: ComplianceModalProps) {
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
          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <ShieldCheck size={18} color="var(--emerald)" />
            <h2>Compliance Audit</h2>
          </div>
          <button
            id="close-compliance-btn"
            type="button"
            className="btn btn--ghost btn--icon"
            onClick={onClose}
            aria-label="Close modal"
          >
            <X size={16} />
          </button>
        </div>

        <div className="modal-body">
          {loading ? (
            <div className="loading-state">
              <div className="spinner" />
              <span>Running compliance checks...</span>
            </div>
          ) : error || !report ? (
            <div className="empty-state" role="alert">
              <AlertTriangle size={18} color="#fca5a5" />
              <p>{error || "Could not load compliance report."}</p>
              {onRetry && (
                <button type="button" className="btn btn--primary" onClick={onRetry}>
                  <RefreshCw size={12} /> Retry
                </button>
              )}
            </div>
          ) : (
            <>
              <div
                className={`compliance-summary ${
                  report.passed ? "compliance-summary--pass" : "compliance-summary--fail"
                }`}
              >
                <span className="compliance-summary-title">
                  {report.passed ? <CheckCircle2 size={15} /> : <AlertTriangle size={15} />}
                  {report.passed ? "Policies verified" : "Issues detected"}
                </span>
                <span className="mono">
                  {report.passed_count}/{report.total_count} PASS
                </span>
              </div>

              <div className="form-section">
                <h3>Read-Only LCU Allowlist</h3>
                <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
                  {report.allowed_lcu_endpoints.map((ep) => (
                    <span key={ep} className="meta-pill">
                      GET {ep}
                    </span>
                  ))}
                </div>
                <span className="field-hint">
                  GET-only allowlist. No memory reading, auto-pick/ban, or Ranked teammate scouting.
                </span>
              </div>

              <div className="form-section">
                <h3>Policy Checks</h3>
                <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
                  {report.checks.map((c) => (
                    <div key={c.check_id} className="check-row">
                      {c.passed ? (
                        <CheckCircle2 size={15} className="check-icon--pass" />
                      ) : (
                        <AlertTriangle size={15} className="check-icon--fail" />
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
                <h3>Legal Disclaimer</h3>
                <p className="comp-note" style={{ background: "var(--bg-surface-2)", padding: 11, borderRadius: 6 }}>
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
