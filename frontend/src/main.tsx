import { StrictMode, Suspense, createElement, lazy } from "react";
import { createRoot } from "react-dom/client";
import { ErrorBoundary } from "./components/ErrorBoundary";
import "./styles/tokens.css";
import "./styles/app.css";

const isOverlayMode = new URLSearchParams(window.location.search).get("mode") === "overlay";
if (isOverlayMode) {
  document.documentElement.classList.add("overlay-mode");
  document.body.classList.add("overlay-mode");
}

const rootComponent = isOverlayMode
  ? lazy(() =>
      import("./components/MayhemOverlayHUD").then((m) => ({ default: m.MayhemOverlayHUD }))
    )
  : lazy(() => import("./App"));

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <ErrorBoundary>
      <Suspense fallback={null}>{createElement(rootComponent)}</Suspense>
    </ErrorBoundary>
  </StrictMode>
);
