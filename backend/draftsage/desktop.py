"""Native lightweight GUI desktop shell for DraftSage (Zero Terminal Window).

Uses OS-native WebView via `pywebview`:
  - Windows 10/11: Microsoft Edge WebView2 (pre-installed on Windows — ~45MB RAM vs 300MB Electron)
  - macOS:         Native WKWebView inside `DraftSage.app`
  - Linux:         WebKitGTK (with seamless browser fallback if headless)

Features:
  - Zero black console window (`console=False`) with safe stdout/stderr log redirection
  - Single-instance detection: re-launching focuses the already-open DraftSage window
  - Clean graceful shutdown of Uvicorn, LCU watcher, and HTTP pools when the window closes
  - Full headless/CI support (`--no-open` / `--headless` / `DRAFTSAGE_NO_OPEN=1` / `CI=1`)
"""

from __future__ import annotations

import json
import logging
import os
import inspect
import socket
import sys
import threading
import time
import urllib.request
import webbrowser
from typing import Any, Callable

from draftsage import APP_NAME, __version__

DEFAULT_WEBVIEW2_BROWSER_ARGS = (
    "--disable-background-networking "
    "--disable-component-update "
    "--disable-sync "
    "--disable-default-apps "
    "--disable-extensions "
    "--disable-features=Translate,OptimizationHints,MediaRouter,AutofillServerCommunication,InterestFeedContentSuggestions "
    "--disk-cache-size=20971520 "
    "--js-flags=--max-old-space-size=256"
)


def _configure_webview_low_resource_env() -> None:
    """Apply lean WebView2 browser flags on Windows unless already customized."""
    if sys.platform.startswith("win") and not os.environ.get("WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS", "").strip():
        os.environ["WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS"] = DEFAULT_WEBVIEW2_BROWSER_ARGS


def compute_overlay_geometry(
    position: str = "top",
    compact: bool = False,
    screen_width: int = 1920,
    screen_height: int = 1080,
) -> tuple[int, int, int, int]:
    """Compute (x, y, width, height) for the frameless in-game augment HUD."""
    sw = max(800, int(screen_width))
    sh = max(600, int(screen_height))

    if compact:
        w = min(680, max(500, sw - 80))
        h = min(156, max(128, sh - 200))
    else:
        w = min(840, max(560, sw - 80))
        h = min(286, max(210, sh - 160))

    pos = (position or "top").lower()
    if pos == "top_right":
        x = max(12, sw - w - 18)
        y = 14
    elif pos == "bottom":
        x = max(12, (sw - w) // 2)
        y = max(12, sh - h - 24)
    else:
        x = max(12, (sw - w) // 2)
        y = 14

    return x, y, w, h


def _detect_primary_screen_size(webview_mod: Any) -> tuple[int, int]:
    """Safely detect primary display dimensions from pywebview when available."""
    try:
        screens = getattr(webview_mod, "screens", None) or []
        if screens:
            s0 = screens[0]
            w = int(getattr(s0, "width", 1920) or 1920)
            h = int(getattr(s0, "height", 1080) or 1080)
            if w >= 640 and h >= 480:
                return w, h
    except Exception:
        pass
    return 1920, 1080


class OverlayWindowController:
    """Manages a lazy, reclaimable frameless always-on-top pywebview HUD for in-game augments."""

    def __init__(
        self,
        webview_mod: Any,
        overlay_url: str,
        *,
        main_window: Any | None = None,
        position: str = "top",
        compact: bool = False,
        on_user_hide: Callable[[], None] | None = None,
    ) -> None:
        self._webview = webview_mod
        self._overlay_url = overlay_url
        self._main_window = main_window
        self._position = position
        self._compact = compact
        self._on_user_hide = on_user_hide
        self._visible = False
        self._shutting_down = False
        self._native_supported = callable(getattr(webview_mod, "create_window", None))
        self._creation_failed = False
        self._last_geometry: tuple[int, int, int, int] | None = None
        self._lock = threading.Lock()
        self._window: Any | None = None

        if (
            main_window is not None
            and hasattr(main_window, "events")
            and hasattr(main_window.events, "closed")
        ):
            try:
                main_window.events.closed += self.destroy
            except Exception:
                pass

    def _ensure_window_locked(self) -> Any | None:
        if self._window is not None:
            return self._window
        if self._shutting_down or not self._native_supported or self._creation_failed:
            return None
        try:
            sw, sh = _detect_primary_screen_size(self._webview)
            x, y, w, h = compute_overlay_geometry(
                position=self._position,
                compact=self._compact,
                screen_width=sw,
                screen_height=sh,
            )
            sig_params = set(inspect.signature(self._webview.create_window).parameters.keys())
            kwargs: dict[str, Any] = {
                "title": f"{APP_NAME} — Augment HUD",
                "url": self._overlay_url,
                "width": w,
                "height": h,
                "x": x,
                "y": y,
                "frameless": True,
                "on_top": True,
                "hidden": True,
                "resizable": False,
                "easy_drag": True,
                "background_color": "#0b0f14",
            }
            if "focus" in sig_params:
                kwargs["focus"] = False
            if "shadow" in sig_params:
                kwargs["shadow"] = True
            filtered_kwargs = {k: v for k, v in kwargs.items() if k in sig_params}
            win = self._webview.create_window(**filtered_kwargs)
            self._window = win
            self._last_geometry = (x, y, w, h)

            def _on_closing() -> bool:
                if self._shutting_down:
                    return True
                self.hide()
                if self._on_user_hide is not None:
                    try:
                        self._on_user_hide()
                    except Exception:
                        pass
                return False

            if hasattr(win, "events") and hasattr(win.events, "closing"):
                win.events.closing += _on_closing
            return win
        except Exception:
            self._creation_failed = True
            self._window = None
            self._last_geometry = None
            return None

    @property
    def is_native_supported(self) -> bool:
        return bool(self._native_supported and not self._creation_failed and not self._shutting_down)

    @property
    def is_visible(self) -> bool:
        return self._visible

    def show(self) -> bool:
        with self._lock:
            if self._shutting_down:
                return False
            win = self._ensure_window_locked()
            if win is None:
                return False
            try:
                win.show()
                try:
                    win.on_top = True
                except Exception:
                    pass
                self._visible = True
                return True
            except Exception:
                return False

    def hide(self) -> bool:
        with self._lock:
            self._visible = False
            if self._window is None:
                return True
            try:
                self._window.hide()
                return True
            except Exception:
                return False

    def configure(
        self,
        *,
        position: str | None = None,
        compact: bool | None = None,
    ) -> None:
        with self._lock:
            if position is not None:
                self._position = position
            if compact is not None:
                self._compact = compact
            if self._window is None:
                return
            try:
                sw, sh = _detect_primary_screen_size(self._webview)
                geom = compute_overlay_geometry(
                    position=self._position,
                    compact=self._compact,
                    screen_width=sw,
                    screen_height=sh,
                )
                if geom == self._last_geometry:
                    return
                x, y, w, h = geom
                self._window.resize(w, h)
                self._window.move(x, y)
                self._last_geometry = geom
            except Exception:
                pass

    def release_idle(self) -> bool:
        """Destroy the hidden native overlay WebView so renderer RAM is freed until next show()."""
        with self._lock:
            if self._window is None or self._visible:
                return False
            win = self._window
            self._window = None
            self._last_geometry = None
        try:
            win.destroy()
        except Exception:
            pass
        return True

    def destroy(self) -> None:
        with self._lock:
            self._shutting_down = True
            self._visible = False
            self._last_geometry = None
            win = self._window
            self._window = None
        if win is not None:
            try:
                win.destroy()
            except Exception:
                pass
from draftsage.config import app_storage_dir, bundle_root

logger = logging.getLogger(__name__)


def ensure_windowed_stdio() -> None:
    """Prevent crashes on Windows `console=False` builds where sys.stdout/sys.stderr are None."""
    if sys.stdout is not None and sys.stderr is not None:
        return
    log_dir = app_storage_dir() / "logs"
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        log_file = log_dir / "draftsage.log"
        # Rotate log if it exceeds 512 KB so disk usage stays negligible
        if log_file.is_file() and log_file.stat().st_size > 512 * 1024:
            backup = log_dir / "draftsage.prev.log"
            try:
                log_file.replace(backup)
            except OSError:
                pass
        handle = open(log_file, "a", encoding="utf-8", buffering=1)
    except OSError:
        handle = open(os.devnull, "w", encoding="utf-8")

    if sys.stdout is None:
        sys.stdout = handle
    if sys.stderr is None:
        sys.stderr = handle


def _resolve_icon_path() -> str | None:
    base = bundle_root()
    candidates = [
        base / "packaging" / "assets" / "draftsage.png",
        base / "assets" / "draftsage.png",
        base / "draftsage.png",
    ]
    for path in candidates:
        if path.is_file():
            return str(path)
    return None


def _check_existing_instance(host: str, port: int) -> bool:
    """Return True if another DraftSage instance is already healthy on host:port."""
    connect_host = "127.0.0.1" if host in {"0.0.0.0", "::", ""} else host
    try:
        with urllib.request.urlopen(f"http://{connect_host}:{port}/api/health", timeout=0.6) as resp:
            if resp.status == 200:
                payload = json.loads(resp.read().decode("utf-8"))
                return payload.get("app") == APP_NAME
    except Exception:
        return False
    return False


def _focus_existing_instance(host: str, port: int) -> None:
    """Ask an already-running DraftSage desktop instance to restore and focus its window."""
    connect_host = "127.0.0.1" if host in {"0.0.0.0", "::", ""} else host
    url = f"http://{connect_host}:{port}"
    try:
        req = urllib.request.Request(f"{url}/api/desktop/focus", data=b"{}", method="POST")
        req.add_header("Content-Type", "application/json")
        with urllib.request.urlopen(req, timeout=1.0) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            if body.get("focused"):
                return
    except Exception:
        pass
    try:
        webbrowser.open(url, new=2)
    except Exception:
        pass


def _is_port_available(host: str, port: int) -> bool:
    bind_host = "127.0.0.1" if host in {"0.0.0.0", "::", ""} else host
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind((bind_host, port))
            return True
        except OSError:
            return False


def _pick_free_port(host: str) -> int:
    bind_host = "127.0.0.1" if host in {"0.0.0.0", "::", ""} else host
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((bind_host, 0))
        return int(s.getsockname()[1])


def _wait_for_server(host: str, port: int, timeout_seconds: float = 15.0) -> bool:
    connect_host = "127.0.0.1" if host in {"0.0.0.0", "::", ""} else host
    url = f"http://{connect_host}:{port}/api/health"
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=0.5) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.12)
    return False


def launch_desktop_app(
    host: str = "127.0.0.1",
    port: int = 8765,
    prefer_browser: bool = False,
) -> None:
    """Start the embedded DraftSage backend and display the native OS WebView window."""
    ensure_windowed_stdio()

    # Single-instance guard: focus the already-running app instead of failing on port bind
    if _check_existing_instance(host, port):
        _focus_existing_instance(host, port)
        return

    actual_port = port if _is_port_available(host, port) else _pick_free_port(host)

    import uvicorn
    from draftsage.api.app import app as fastapi_app

    uv_config = uvicorn.Config(
        fastapi_app,
        host=host,
        port=actual_port,
        reload=False,
        access_log=False,
        log_level="warning",
        ws_ping_interval=60.0,
        ws_ping_timeout=30.0,
        timeout_keep_alive=15,
    )
    server = uvicorn.Server(uv_config)
    # Prevent Uvicorn from installing main-thread signal handlers when running in a worker thread
    server.install_signal_handlers = lambda: None  # type: ignore[method-assign]

    server_thread = threading.Thread(
        target=server.run,
        name="draftsage-backend",
        daemon=True,
    )
    server_thread.start()

    connect_host = "127.0.0.1" if host in {"0.0.0.0", "::", ""} else host
    url = f"http://{connect_host}:{actual_port}"
    server_ready = _wait_for_server(host, actual_port, timeout_seconds=15.0)
    if not server_ready and not server_thread.is_alive():
        logger.error("DraftSage local backend failed to start on %s:%s.", host, actual_port)
        return

    if not prefer_browser:
        try:
            _configure_webview_low_resource_env()
            import webview  # type: ignore[import-not-found]

            window = webview.create_window(
                title=f"{APP_NAME} v{__version__} — LoL Tactical Assistant",
                url=url,
                width=1420,
                height=880,
                min_size=(1024, 680),
                background_color="#0b0f14",
                text_select=True,
            )

            def _focus_native_window() -> bool:
                try:
                    window.restore()
                except Exception:
                    pass
                try:
                    window.show()
                except Exception:
                    pass
                if sys.platform.startswith("win"):
                    try:
                        window.on_top = True
                        window.on_top = False
                    except Exception:
                        pass
                return True

            def _request_graceful_shutdown() -> None:
                server.should_exit = True

                def _failsafe_exit() -> None:
                    time.sleep(3.5)
                    os._exit(0)

                threading.Thread(
                    target=_failsafe_exit,
                    name="draftsage-update-exit-watchdog",
                    daemon=True,
                ).start()
                try:
                    window.destroy()
                except Exception:
                    pass

            fastapi_app.state.focus_window = _focus_native_window
            fastapi_app.state.request_shutdown = _request_graceful_shutdown

            container = getattr(fastapi_app.state, "container", None)
            overlay_cfg = getattr(getattr(container, "config", None), "overlay", None)

            def _on_overlay_user_hide() -> None:
                if container is not None and hasattr(container, "notify_overlay_user_hidden"):
                    container.notify_overlay_user_hidden()

            overlay_controller = OverlayWindowController(
                webview,
                f"{url}/?mode=overlay",
                main_window=window,
                position=getattr(overlay_cfg, "position", "top"),
                compact=bool(getattr(overlay_cfg, "compact_mode", False)),
                on_user_hide=_on_overlay_user_hide,
            )
            fastapi_app.state.overlay_controller = overlay_controller
            if container is not None and hasattr(container, "attach_overlay_controller"):
                container.attach_overlay_controller(overlay_controller)

            start_kwargs: dict[str, Any] = {"debug": False}
            if sys.platform.startswith("win"):
                start_kwargs["gui"] = "edgechromium"
            icon_path = _resolve_icon_path()
            if icon_path and not sys.platform.startswith("win") and sys.platform != "darwin":
                start_kwargs["icon"] = icon_path

            webview.start(**start_kwargs)
            overlay_controller.destroy()
            # Native window closed cleanly -> shut down FastAPI + LCU watcher gracefully
            server.should_exit = True
            server_thread.join(timeout=3.5)
            return
        except Exception as exc:
            fastapi_app.state.focus_window = None
            logger.warning("Native WebView unavailable (%s); falling back to default browser.", exc)

    # Graceful fallback: open default browser and keep server alive until interrupted
    def _request_server_shutdown() -> None:
        server.should_exit = True

        def _failsafe_exit() -> None:
            time.sleep(3.5)
            os._exit(0)

        threading.Thread(
            target=_failsafe_exit,
            name="draftsage-update-exit-watchdog",
            daemon=True,
        ).start()

    fastapi_app.state.request_shutdown = _request_server_shutdown
    try:
        webbrowser.open(url, new=2)
    except Exception:
        pass
    try:
        while server_thread.is_alive():
            server_thread.join(timeout=0.5)
    except KeyboardInterrupt:
        server.should_exit = True
        server_thread.join(timeout=3.0)
