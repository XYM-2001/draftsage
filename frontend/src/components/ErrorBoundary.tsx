import { Component, type ErrorInfo, type ReactNode } from "react";

interface ErrorBoundaryProps {
  children: ReactNode;
}

interface ErrorBoundaryState {
  hasError: boolean;
  message: string;
}

export class ErrorBoundary extends Component<ErrorBoundaryProps, ErrorBoundaryState> {
  state: ErrorBoundaryState = {
    hasError: false,
    message: "",
  };

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return {
      hasError: true,
      message: error?.message || "An unexpected interface error occurred.",
    };
  }

  componentDidCatch(error: Error, info: ErrorInfo): void {
    console.error("DraftSage UI ErrorBoundary caught an error:", error, info.componentStack);
  }

  private handleReload = () => {
    window.location.reload();
  };

  render() {
    if (this.state.hasError) {
      return (
        <div
          style={{
            minHeight: "100vh",
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            padding: 24,
            background: "var(--bg-canvas)",
            color: "var(--text-primary)",
          }}
          role="alert"
        >
          <div
            style={{
              width: "100%",
              maxWidth: 460,
              padding: 24,
              borderRadius: "var(--radius-lg)",
              background: "var(--bg-surface-1)",
              border: "1px solid var(--gold-border)",
              boxShadow: "var(--shadow-panel)",
              display: "flex",
              flexDirection: "column",
              gap: 12,
            }}
          >
            <span
              className="mono"
              style={{ fontSize: 11, fontWeight: 700, color: "var(--gold-bright)", letterSpacing: "0.06em" }}
            >
              DRAFTSAGE RECOVERY
            </span>
            <h1 style={{ margin: 0, fontFamily: "var(--font-display)", fontSize: 20, fontWeight: 800 }}>
              Something went wrong in the UI
            </h1>
            <p style={{ margin: 0, fontSize: 13, color: "var(--text-secondary)", lineHeight: 1.5 }}>
              DraftSage caught an unexpected display error so your desktop app stays responsive. Reload to
              resume cleanly.
            </p>
            <pre
              className="mono"
              style={{
                margin: 0,
                padding: "10px 12px",
                borderRadius: "var(--radius-sm)",
                background: "var(--bg-canvas)",
                border: "1px solid var(--border-subtle)",
                color: "#fecaca",
                fontSize: 11.5,
                whiteSpace: "pre-wrap",
                wordBreak: "break-word",
                maxHeight: 120,
                overflowY: "auto",
              }}
            >
              {this.state.message}
            </pre>
            <div style={{ display: "flex", justifyContent: "flex-end", marginTop: 4 }}>
              <button type="button" className="btn btn--primary" onClick={this.handleReload}>
                Reload DraftSage
              </button>
            </div>
          </div>
        </div>
      );
    }

    return this.props.children;
  }
}
