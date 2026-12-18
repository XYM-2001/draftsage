import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import "./styles/tokens.css";
import "./styles/app.css";
import App from "./App";
import { MayhemOverlayHUD } from "./components/MayhemOverlayHUD";

const isOverlayMode = new URLSearchParams(window.location.search).get("mode") === "overlay";
if (isOverlayMode) {
  document.documentElement.classList.add("overlay-mode");
  document.body.classList.add("overlay-mode");
}

createRoot(document.getElementById("root")!).render(
  <StrictMode>{isOverlayMode ? <MayhemOverlayHUD /> : <App />}</StrictMode>
);
