"""Cross-platform GitHub Releases auto-updater for DraftSage.

Checks GitHub Releases (`XYM-2001/draftsage`), verifies SHA-256 checksums when published,
downloads matching OS packages in the background, and silently installs + relaunches
DraftSage without interrupting active Champion Select or in-progress matches.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import re
import shlex
import shutil
import stat
import subprocess
import sys
import tarfile
import time
import zipfile
from pathlib import Path
from typing import Any, Awaitable, Callable, Literal
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel

from draftsage import APP_NAME, __version__
from draftsage.config import UpdateConfig, app_storage_dir, is_frozen

logger = logging.getLogger(__name__)

ALLOWED_DOWNLOAD_HOSTS = frozenset(
    {
        "github.com",
        "api.github.com",
        "objects.githubusercontent.com",
        "release-assets.githubusercontent.com",
        "codeload.github.com",
    }
)
_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_SEMVER_RE = re.compile(r"v?(\d+)\.(\d+)\.(\d+)")
_SHA256_LINE_RE = re.compile(r"^([0-9a-fA-F]{64})\s+\*?(.+)$")

UpdateStateName = Literal[
    "idle",
    "checking",
    "up_to_date",
    "available",
    "downloading",
    "verifying",
    "ready_to_install",
    "installing",
    "error",
]
InstallModeName = Literal[
    "windows_installer",
    "windows_portable",
    "macos_dmg",
    "linux_tarball",
    "source",
]


class UpdateStatus(BaseModel):
    state: UpdateStateName = "idle"
    current_version: str = __version__
    latest_version: str = __version__
    update_available: bool = False
    release_name: str = ""
    release_notes: str = ""
    release_url: str = ""
    published_at: str = ""
    asset_name: str = ""
    asset_url: str = ""
    asset_size_bytes: int = 0
    downloaded_bytes: int = 0
    progress_pct: float = 0.0
    sha256_verified: bool = False
    install_mode: InstallModeName = "source"
    can_auto_install: bool = False
    deferred_reason: str = ""
    auto_install_countdown: int = 0
    checked_at: float = 0.0
    error: str = ""


def parse_semver(version: str) -> tuple[int, int, int]:
    """Extract numeric (major, minor, patch) from a version string or git tag."""
    match = _SEMVER_RE.search((version or "").strip())
    if not match:
        return (0, 0, 0)
    return (int(match.group(1)), int(match.group(2)), int(match.group(3)))


def is_newer_version(latest: str, current: str = __version__) -> bool:
    """Return True strictly when `latest` has a higher semantic version than `current`."""
    latest_tuple = parse_semver(latest)
    current_tuple = parse_semver(current)
    return latest_tuple > current_tuple and latest_tuple != (0, 0, 0)


def validate_download_url(url: str) -> bool:
    """Ensure update metadata and binaries are fetched exclusively over HTTPS from GitHub."""
    if not url:
        return False
    parsed = urlparse(url)
    if parsed.scheme != "https":
        return False
    host = (parsed.hostname or "").lower()
    return host in ALLOWED_DOWNLOAD_HOSTS or host.endswith(".githubusercontent.com")


def parse_sha256sums(text: str) -> dict[str, str]:
    """Parse standard `sha256sum` lines into `{filename: lowercase_hex}`."""
    sums: dict[str, str] = {}
    for raw_line in (text or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        match = _SHA256_LINE_RE.match(line)
        if not match:
            continue
        digest = match.group(1).lower()
        name = Path(match.group(2).strip()).name
        sums[name] = digest
    return sums


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest().lower()


def detect_install_mode(
    frozen: bool | None = None,
    platform_name: str | None = None,
    exe_path: Path | None = None,
) -> InstallModeName:
    """Detect how DraftSage is currently packaged so the right release asset is installed."""
    is_pkg = is_frozen() if frozen is None else frozen
    if not is_pkg:
        return "source"
    plat = (platform_name or sys.platform).lower()
    exe = exe_path or Path(sys.executable).resolve()
    exe_dir = exe.parent

    if plat.startswith("win"):
        if (exe_dir / "unins000.exe").is_file():
            return "windows_installer"
        normalized_dir = str(exe_dir).replace("/", "\\").lower()
        if normalized_dir.endswith("\\programs\\draftsage"):
            return "windows_installer"
        if (exe_dir / "_internal").is_dir():
            return "windows_portable"
        return "windows_installer"

    if plat == "darwin":
        return "macos_dmg"
    return "linux_tarball"


def select_release_asset(
    assets: list[dict[str, Any]],
    install_mode: InstallModeName,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Pick the matching binary/installer asset and optional `SHA256SUMS.txt` asset."""
    checksum_asset = next(
        (
            a
            for a in assets
            if str(a.get("name") or "").lower() in {"sha256sums.txt", "checksums.txt"}
        ),
        None,
    )

    preferred_patterns: dict[InstallModeName, tuple[str, ...]] = {
        "windows_installer": (
            "draftsage-setup-windows-x64.exe",
            "setup-windows",
            "draftsage-windows-x64-portable.zip",
            ".exe",
        ),
        "windows_portable": (
            "draftsage-windows-x64-portable.zip",
            "windows-x64-portable.zip",
            "draftsage-setup-windows-x64.exe",
            ".zip",
        ),
        "macos_dmg": (
            "draftsage-macos-arm64.dmg",
            "macos",
            ".dmg",
        ),
        "linux_tarball": (
            "draftsage-linux-x64.tar.gz",
            "linux-x64.tar.gz",
            ".tar.gz",
        ),
        "source": (
            "draftsage-setup-windows-x64.exe",
            "draftsage-macos-arm64.dmg",
            "draftsage-linux-x64.tar.gz",
        ),
    }

    patterns = preferred_patterns.get(install_mode, ())
    for pat in patterns:
        for asset in assets:
            name = str(asset.get("name") or "").lower()
            url = str(asset.get("browser_download_url") or "")
            if not name or not validate_download_url(url):
                continue
            if name == pat or (pat.startswith(".") and name.endswith(pat)) or pat in name:
                return asset, checksum_asset
    return None, checksum_asset


def _safe_extract_zip(zip_path: Path, dest_dir: Path) -> None:
    dest_resolved = dest_dir.resolve()
    dest_resolved.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            member_path = (dest_resolved / info.filename).resolve()
            if not str(member_path).startswith(str(dest_resolved) + os.sep) and member_path != dest_resolved:
                raise ValueError(f"Unsafe zip member path detected: {info.filename}")
        zf.extractall(dest_resolved)


def _safe_extract_tar(tar_path: Path, dest_dir: Path) -> None:
    dest_resolved = dest_dir.resolve()
    dest_resolved.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r:gz") as tf:
        for member in tf.getmembers():
            member_path = (dest_resolved / member.name).resolve()
            if not str(member_path).startswith(str(dest_resolved) + os.sep) and member_path != dest_resolved:
                raise ValueError(f"Unsafe tar member path detected: {member.name}")
            if member.issym() or member.islnk():
                raise ValueError(f"Unexpected link in update archive: {member.name}")
        tf.extractall(dest_resolved)


def _sanitize_cmd_path(path: Path) -> str:
    """Reject control characters/quotes before writing paths into a Windows batch script."""
    raw = str(path)
    if any(ch in raw for ch in ('"', "\r", "\n", "&", "|", "<", ">", "^", "%")):
        raise ValueError(f"Unsupported characters in update path: {raw}")
    return raw


class AutoUpdater:
    """Manages GitHub Release checks, background downloads, SHA-256 checks, and self-install."""

    def __init__(
        self,
        config: UpdateConfig | None = None,
        current_version: str = __version__,
        on_status_change: Callable[[UpdateStatus], Awaitable[None]] | None = None,
        is_match_busy: Callable[[], bool] | None = None,
        request_shutdown: Callable[[], None] | None = None,
        updates_dir: Path | None = None,
        frozen: bool | None = None,
        platform_name: str | None = None,
        exe_path: Path | None = None,
        countdown_seconds: int = 5,
    ) -> None:
        self.config = config or UpdateConfig()
        self.current_version = current_version
        self._on_status_change = on_status_change
        self._is_match_busy = is_match_busy or (lambda: False)
        self._request_shutdown = request_shutdown
        self._frozen = is_frozen() if frozen is None else frozen
        self._platform = (platform_name or sys.platform).lower()
        self._exe_path = exe_path or Path(sys.executable).resolve()
        self._updates_dir = updates_dir or (app_storage_dir() / "updates")
        self._countdown_seconds = max(0, countdown_seconds)

        mode = detect_install_mode(
            frozen=self._frozen,
            platform_name=self._platform,
            exe_path=self._exe_path,
        )
        self.status = UpdateStatus(
            state="idle",
            current_version=self.current_version,
            latest_version=self.current_version,
            install_mode=mode,
            can_auto_install=mode != "source",
        )

        self._client: httpx.AsyncClient | None = None
        self._etag: str = ""
        self._checksum_url: str = ""
        self._expected_sha256: str = ""
        self._downloaded_path: Path | None = None
        self._user_deferred: bool = False
        self._check_lock = asyncio.Lock()
        self._download_lock = asyncio.Lock()
        self._loop_task: asyncio.Task[None] | None = None
        self._download_task: asyncio.Task[None] | None = None
        self._countdown_task: asyncio.Task[None] | None = None
        self._apply_after_download: bool = False

    def set_shutdown_callback(self, cb: Callable[[], None] | None) -> None:
        self._request_shutdown = cb

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(connect=10.0, read=60.0, write=15.0, pool=10.0),
                follow_redirects=True,
                headers={
                    "Accept": "application/vnd.github+json",
                    "User-Agent": f"{APP_NAME}/{self.current_version}",
                },
            )
        return self._client

    async def _emit(self) -> None:
        if self._on_status_change is not None:
            try:
                await self._on_status_change(self.status)
            except Exception as exc:
                logger.debug("Update status listener error: %s", exc)

    def cleanup_old_updates(self) -> None:
        """Remove stale downloaded installers and temp staging folders from prior updates."""
        if not self._updates_dir.is_dir():
            return
        now = time.time()
        for entry in list(self._updates_dir.iterdir()):
            try:
                age = now - entry.stat().st_mtime
                # Keep brand-new files (<60s) in case an active download is underway
                if age < 60 and entry.name.endswith(".part"):
                    continue
                if entry.is_dir():
                    shutil.rmtree(entry, ignore_errors=True)
                else:
                    entry.unlink(missing_ok=True)
            except OSError:
                continue

    def start_background_loop(self, initial_delay_seconds: float = 3.5) -> None:
        """Check for updates shortly after startup and periodically thereafter."""
        if not self.config.enabled:
            return
        if os.getenv("DRAFTSAGE_DISABLE_AUTO_UPDATE", "").strip().lower() in {"1", "true", "yes"}:
            return
        if self._loop_task and not self._loop_task.done():
            return

        async def _loop() -> None:
            try:
                self.cleanup_old_updates()
                await asyncio.sleep(initial_delay_seconds)
                while True:
                    if self.config.enabled:
                        await self.check_for_updates(
                            force=False,
                            trigger_auto_download=self.config.auto_install,
                        )
                        if self.status.state not in {"downloading", "verifying"} and (
                            not self._download_task or self._download_task.done()
                        ):
                            if self._client and not self._client.is_closed:
                                try:
                                    await self._client.aclose()
                                except Exception:
                                    pass
                                self._client = None
                    interval_sec = max(3600, int(self.config.check_interval_hours) * 3600)
                    await asyncio.sleep(interval_sec)
            except asyncio.CancelledError:
                return
            except Exception as exc:
                logger.debug("Auto-updater background loop stopped cleanly: %s", exc)

        self._loop_task = asyncio.create_task(_loop(), name="draftsage-auto-updater")

    async def aclose(self) -> None:
        for task in (self._loop_task, self._download_task, self._countdown_task):
            if task and not task.done():
                task.cancel()
        self._loop_task = None
        self._download_task = None
        self._countdown_task = None
        if self._client and not self._client.is_closed:
            await self._client.aclose()
        self._client = None

    def _validated_repo(self) -> str:
        repo = (self.config.github_repo or "XYM-2001/draftsage").strip()
        if not _REPO_RE.match(repo):
            raise ValueError(f"Invalid GitHub repository format: {repo}")
        return repo

    async def check_for_updates(
        self,
        force: bool = False,
        trigger_auto_download: bool = False,
    ) -> UpdateStatus:
        """Query GitHub Releases for the latest stable version."""
        if self.status.state in {"downloading", "verifying", "installing"}:
            return self.status

        async with self._check_lock:
            now = time.time()
            # Avoid redundant API calls within 5 minutes unless user explicitly clicked Check Now
            if not force and self.status.checked_at > 0 and (now - self.status.checked_at) < 300:
                if (
                    trigger_auto_download
                    and self.status.update_available
                    and self.status.can_auto_install
                    and self.status.state == "available"
                    and not self._user_deferred
                ):
                    self._schedule_download(auto_apply=True)
                return self.status

            prev_state = self.status.state
            self.status.state = "checking"
            self.status.error = ""
            await self._emit()

            try:
                repo = self._validated_repo()
                url = f"https://api.github.com/repos/{repo}/releases/latest"
                headers: dict[str, str] = {}
                if self._etag and not force:
                    headers["If-None-Match"] = self._etag

                client = self._get_client()
                resp = await client.get(url, headers=headers)
                self.status.checked_at = time.time()

                if resp.status_code == 304:
                    self.status.state = (
                        prev_state
                        if prev_state in {"up_to_date", "available", "ready_to_install"}
                        else ("available" if self.status.update_available else "up_to_date")
                    )
                    await self._emit()
                    return self.status

                if resp.status_code == 404:
                    self.status.state = "up_to_date"
                    self.status.update_available = False
                    await self._emit()
                    return self.status

                resp.raise_for_status()
                if etag := resp.headers.get("etag"):
                    self._etag = etag

                payload = resp.json()
                if payload.get("draft") or payload.get("prerelease"):
                    self.status.state = "up_to_date"
                    self.status.update_available = False
                    await self._emit()
                    return self.status

                tag = str(payload.get("tag_name") or "").strip()
                latest_ver = tag.lstrip("vV") or self.current_version
                release_url = str(payload.get("html_url") or "")
                release_name = str(payload.get("name") or f"{APP_NAME} {tag}")
                raw_notes = str(payload.get("body") or "").strip()
                release_notes = raw_notes[:600] + ("…" if len(raw_notes) > 600 else "")
                published_at = str(payload.get("published_at") or "")
                assets = payload.get("assets") or []

                mode = detect_install_mode(
                    frozen=self._frozen,
                    platform_name=self._platform,
                    exe_path=self._exe_path,
                )
                asset, checksum_asset = select_release_asset(assets, mode)
                self._checksum_url = (
                    str(checksum_asset.get("browser_download_url") or "") if checksum_asset else ""
                )

                newer = is_newer_version(latest_ver, self.current_version)
                self.status.latest_version = latest_ver
                self.status.update_available = newer
                self.status.release_name = release_name
                self.status.release_notes = release_notes
                self.status.release_url = release_url if validate_download_url(release_url) else ""
                self.status.published_at = published_at
                self.status.install_mode = mode
                self.status.asset_name = str(asset.get("name") or "") if asset else ""
                self.status.asset_url = str(asset.get("browser_download_url") or "") if asset else ""
                self.status.asset_size_bytes = int(asset.get("size") or 0) if asset else 0
                self.status.can_auto_install = bool(
                    newer and mode != "source" and asset and validate_download_url(self.status.asset_url)
                )

                if not newer:
                    self.status.state = "up_to_date"
                    self.status.deferred_reason = ""
                    self.status.auto_install_countdown = 0
                elif (
                    self._downloaded_path
                    and self._downloaded_path.is_file()
                    and self.status.asset_name
                    and self._downloaded_path.name.startswith(f"{latest_ver}_")
                ):
                    self.status.state = "ready_to_install"
                else:
                    self.status.state = "available"
                    self.status.downloaded_bytes = 0
                    self.status.progress_pct = 0.0
                    self.status.sha256_verified = False

                await self._emit()

                if (
                    newer
                    and trigger_auto_download
                    and self.status.can_auto_install
                    and not self._user_deferred
                ):
                    self._schedule_download(auto_apply=True)

                return self.status
            except Exception as exc:
                logger.warning("Update check failed: %s", exc)
                self.status.state = "error"
                self.status.error = f"Update check failed: {exc}"
                await self._emit()
                return self.status

    def _schedule_download(self, auto_apply: bool, skip_countdown: bool = False) -> None:
        if skip_countdown:
            self._apply_after_download = True
        if self._download_task and not self._download_task.done():
            return
        self._download_task = asyncio.create_task(
            self.download_update(auto_apply=auto_apply, skip_countdown=skip_countdown),
            name="draftsage-update-download",
        )

    async def _fetch_expected_sha256(self, asset_name: str) -> str:
        if not self._checksum_url or not validate_download_url(self._checksum_url):
            return ""
        try:
            client = self._get_client()
            resp = await client.get(self._checksum_url)
            if resp.status_code != 200:
                return ""
            sums = parse_sha256sums(resp.text)
            return sums.get(asset_name, "")
        except Exception as exc:
            logger.debug("Could not fetch SHA256SUMS.txt (%s); proceeding without checksum.", exc)
            return ""

    async def download_update(
        self,
        auto_apply: bool = False,
        skip_countdown: bool = False,
    ) -> UpdateStatus:
        """Stream the release installer/archive to local app storage and verify SHA-256."""
        if not self.status.update_available or not self.status.asset_url:
            await self.check_for_updates(force=True, trigger_auto_download=False)
            if not self.status.update_available or not self.status.asset_url:
                return self.status

        if not validate_download_url(self.status.asset_url):
            self.status.state = "error"
            self.status.error = "Blocked untrusted update download URL."
            await self._emit()
            return self.status

        async with self._download_lock:
            self._updates_dir.mkdir(parents=True, exist_ok=True)
            safe_asset = Path(self.status.asset_name).name
            final_path = self._updates_dir / f"{self.status.latest_version}_{safe_asset}"
            part_path = final_path.with_suffix(final_path.suffix + ".part")

            # Reuse already-verified local download for the same version
            if final_path.is_file() and final_path.stat().st_size > 0:
                expected = self._expected_sha256 or await self._fetch_expected_sha256(safe_asset)
                if not expected or compute_file_sha256(final_path) == expected:
                    self._downloaded_path = final_path
                    self._expected_sha256 = expected
                    self.status.sha256_verified = bool(expected)
                    self.status.downloaded_bytes = final_path.stat().st_size
                    self.status.progress_pct = 100.0
                    self.status.state = "ready_to_install"
                    await self._emit()
                    immediate = skip_countdown or self._apply_after_download
                    self._apply_after_download = False
                    if auto_apply or immediate:
                        if immediate:
                            await self.apply_update()
                        else:
                            await self._maybe_start_auto_install()
                    return self.status
                final_path.unlink(missing_ok=True)

            self.status.state = "downloading"
            self.status.error = ""
            self.status.downloaded_bytes = 0
            self.status.progress_pct = 0.0
            self.status.sha256_verified = False
            await self._emit()

            try:
                expected_sha = await self._fetch_expected_sha256(safe_asset)
                self._expected_sha256 = expected_sha

                client = self._get_client()
                hasher = hashlib.sha256()
                last_emit = time.monotonic()

                async with client.stream("GET", self.status.asset_url) as resp:
                    resp.raise_for_status()
                    # Confirm final redirect target stays on trusted GitHub CDN hosts
                    if not validate_download_url(str(resp.url)):
                        raise ValueError(f"Untrusted redirect host during update download: {resp.url}")

                    total = int(resp.headers.get("content-length") or self.status.asset_size_bytes or 0)
                    if total > 0:
                        self.status.asset_size_bytes = total

                    downloaded = 0
                    with part_path.open("wb") as fh:
                        async for chunk in resp.aiter_bytes(chunk_size=65536):
                            if not chunk:
                                continue
                            fh.write(chunk)
                            hasher.update(chunk)
                            downloaded += len(chunk)
                            self.status.downloaded_bytes = downloaded
                            if total > 0:
                                self.status.progress_pct = round(min(99.9, (downloaded / total) * 100.0), 1)
                            now_mono = time.monotonic()
                            if now_mono - last_emit >= 0.35:
                                last_emit = now_mono
                                await self._emit()

                if downloaded == 0:
                    raise ValueError("Downloaded update package was empty.")

                self.status.state = "verifying"
                await self._emit()

                actual_sha = hasher.hexdigest().lower()
                if expected_sha:
                    if actual_sha != expected_sha:
                        part_path.unlink(missing_ok=True)
                        raise ValueError(
                            f"SHA-256 verification failed for {safe_asset} "
                            f"(expected {expected_sha[:12]}..., got {actual_sha[:12]}...)."
                        )
                    self.status.sha256_verified = True
                else:
                    self.status.sha256_verified = False

                # Retry rename briefly to survive Windows Defender real-time scan locks on freshly written .exe files
                last_replace_err: OSError | None = None
                for attempt in range(6):
                    try:
                        part_path.replace(final_path)
                        last_replace_err = None
                        break
                    except OSError as os_err:
                        last_replace_err = os_err
                        if attempt < 5:
                            await asyncio.sleep(0.35)
                if last_replace_err is not None:
                    raise last_replace_err

                self._downloaded_path = final_path
                self.status.downloaded_bytes = downloaded
                self.status.progress_pct = 100.0
                self.status.state = "ready_to_install"
                await self._emit()

                immediate = skip_countdown or self._apply_after_download
                self._apply_after_download = False
                if auto_apply or immediate:
                    if immediate:
                        await self.apply_update()
                    else:
                        await self._maybe_start_auto_install()
                return self.status

            except asyncio.CancelledError:
                self._apply_after_download = False
                part_path.unlink(missing_ok=True)
                raise
            except Exception as exc:
                self._apply_after_download = False
                part_path.unlink(missing_ok=True)
                logger.warning("Update download failed: %s", exc)
                self.status.state = "error"
                self.status.error = f"Update download failed: {exc}"
                await self._emit()
                return self.status

    async def _maybe_start_auto_install(self) -> None:
        if not self.status.can_auto_install or self._user_deferred:
            return
        if self._is_match_busy():
            self.status.deferred_reason = (
                "Update downloaded — waiting until your draft or match finishes before restarting."
            )
            self.status.auto_install_countdown = 0
            await self._emit()
            return

        if self._countdown_task and not self._countdown_task.done():
            return

        async def _countdown() -> None:
            try:
                self.status.deferred_reason = ""
                for remaining in range(self._countdown_seconds, 0, -1):
                    if self._user_deferred or self._is_match_busy():
                        if self._is_match_busy():
                            self.status.deferred_reason = (
                                "Match started — update paused until you return to Lobby/Standby."
                            )
                        self.status.auto_install_countdown = 0
                        await self._emit()
                        return
                    self.status.auto_install_countdown = remaining
                    await self._emit()
                    await asyncio.sleep(1.0)
                self.status.auto_install_countdown = 0
                if not self._user_deferred and not self._is_match_busy():
                    await self.apply_update()
            except asyncio.CancelledError:
                self.status.auto_install_countdown = 0
                return

        self._countdown_task = asyncio.create_task(_countdown(), name="draftsage-update-countdown")

    async def on_match_idle(self) -> None:
        """Called when the player leaves Champion Select / InProgress so deferred updates proceed."""
        if (
            self.config.auto_install
            and not self._user_deferred
            and self.status.state == "ready_to_install"
            and self.status.deferred_reason
            and not self._is_match_busy()
        ):
            await self._maybe_start_auto_install()

    async def defer_update(self) -> UpdateStatus:
        """Cancel any active auto-restart countdown for this session (user can still install manually)."""
        self._user_deferred = True
        self._apply_after_download = False
        if self._countdown_task and not self._countdown_task.done():
            self._countdown_task.cancel()
        self._countdown_task = None
        self.status.auto_install_countdown = 0
        if self.status.state == "ready_to_install":
            self.status.deferred_reason = "Deferred for this session — click Restart & Update whenever ready."
        await self._emit()
        return self.status

    def _windows_update_log_path(self) -> Path:
        log_dir = app_storage_dir() / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        return log_dir / "updater.log"

    @staticmethod
    def _windows_popen_flags() -> int:
        # IMPORTANT: Never combine CREATE_NO_WINDOW with DETACHED_PROCESS — Win32 CreateProcessW
        # rejects that combination with WinError 87 (The parameter is incorrect).
        return getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(
            subprocess, "CREATE_NEW_PROCESS_GROUP", 0
        )

    def _spawn_windows_installer(self, installer_path: Path) -> None:
        pid = os.getpid()
        exe_str = _sanitize_cmd_path(self._exe_path)
        exe_dir_str = _sanitize_cmd_path(self._exe_path.parent)
        inst_str = _sanitize_cmd_path(installer_path)
        log_str = _sanitize_cmd_path(self._windows_update_log_path())
        inno_log_str = _sanitize_cmd_path(self._windows_update_log_path().with_name("inno_update.log"))
        script_path = self._updates_dir / "apply_update.cmd"

        # Linear, parenthesis-free batch script (safe even for Program Files (x86) & Unicode usernames!):
        # - chcp 65001 for UTF-8 paths
        # - ping instead of timeout (timeout exits immediately when stdin=DEVNULL)
        # - exact CSV PID check + fallback taskkill if WebView2 lingers
        # - start "" /wait + /CURRENTUSER + /SP- so Inno Setup completes before DraftSage relaunches
        script = (
            "@echo off\r\n"
            "chcp 65001 >NUL\r\n"
            "setlocal\r\n"
            f'set "TARGET_PID={pid}"\r\n'
            f'set "EXE_PATH={exe_str}"\r\n'
            f'set "EXE_DIR={exe_dir_str}"\r\n'
            f'set "INST_PATH={inst_str}"\r\n'
            f'set "UPD_LOG={log_str}"\r\n'
            f'set "INNO_LOG={inno_log_str}"\r\n'
            f'echo [%DATE% %TIME%] Starting DraftSage v{self.status.latest_version} installer update (PID %TARGET_PID%) > "%UPD_LOG%"\r\n'
            "set /a RETRIES=0\r\n"
            ":waitloop\r\n"
            'tasklist /NH /FO CSV /FI "PID eq %TARGET_PID%" 2>NUL | findstr /C:",\\"%TARGET_PID%\\"," >NUL\r\n'
            "if errorlevel 1 goto afterwait\r\n"
            "set /a RETRIES+=1\r\n"
            "if %RETRIES% GEQ 15 goto forcekill\r\n"
            "ping -n 2 127.0.0.1 >NUL\r\n"
            "goto waitloop\r\n"
            ":forcekill\r\n"
            'echo [%DATE% %TIME%] Graceful exit timed out; force-closing old PID %TARGET_PID% >> "%UPD_LOG%"\r\n'
            "taskkill /F /T /PID %TARGET_PID% >NUL 2>&1\r\n"
            "ping -n 3 127.0.0.1 >NUL\r\n"
            ":afterwait\r\n"
            "ping -n 2 127.0.0.1 >NUL\r\n"
            'echo [%DATE% %TIME%] Running Inno Setup silently to "%EXE_DIR%" >> "%UPD_LOG%"\r\n'
            'start "" /wait "%INST_PATH%" /VERYSILENT /SUPPRESSMSGBOXES /NORESTART /CURRENTUSER /CLOSEAPPLICATIONS /FORCECLOSEAPPLICATIONS /SP- /DIR="%EXE_DIR%" /LOG="%INNO_LOG%"\r\n'
            'set "INST_RC=%ERRORLEVEL%"\r\n'
            'echo [%DATE% %TIME%] Inno Setup exited with code %INST_RC% >> "%UPD_LOG%"\r\n'
            "ping -n 3 127.0.0.1 >NUL\r\n"
            'if not exist "%EXE_PATH%" goto cleanup\r\n'
            'echo [%DATE% %TIME%] Relaunching "%EXE_PATH%" >> "%UPD_LOG%"\r\n'
            'start "" "%EXE_PATH%"\r\n'
            ":cleanup\r\n"
            'del /f /q "%INST_PATH%" >NUL 2>&1\r\n'
            'del /f /q "%~f0" >NUL 2>&1\r\n'
        )
        script_path.write_text(script, encoding="utf-8")

        subprocess.Popen(
            ["cmd.exe", "/d", "/c", str(script_path)],
            cwd=str(self._updates_dir),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            close_fds=True,
            creationflags=self._windows_popen_flags(),
        )

    def _spawn_windows_portable(self, zip_path: Path) -> None:
        stage_dir = self._updates_dir / f"stage_{self.status.latest_version}"
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
        _safe_extract_zip(zip_path, stage_dir)

        source_dir = stage_dir
        if (stage_dir / "DraftSage" / "DraftSage.exe").is_file():
            source_dir = stage_dir / "DraftSage"

        pid = os.getpid()
        exe_str = _sanitize_cmd_path(self._exe_path)
        exe_dir_str = _sanitize_cmd_path(self._exe_path.parent)
        src_str = _sanitize_cmd_path(source_dir)
        stage_str = _sanitize_cmd_path(stage_dir)
        zip_str = _sanitize_cmd_path(zip_path)
        log_str = _sanitize_cmd_path(self._windows_update_log_path())
        script_path = self._updates_dir / "apply_update.cmd"

        script = (
            "@echo off\r\n"
            "chcp 65001 >NUL\r\n"
            "setlocal\r\n"
            f'set "TARGET_PID={pid}"\r\n'
            f'set "EXE_PATH={exe_str}"\r\n'
            f'set "EXE_DIR={exe_dir_str}"\r\n'
            f'set "SRC_DIR={src_str}"\r\n'
            f'set "STAGE_DIR={stage_str}"\r\n'
            f'set "ZIP_PATH={zip_str}"\r\n'
            f'set "UPD_LOG={log_str}"\r\n'
            f'echo [%DATE% %TIME%] Starting DraftSage v{self.status.latest_version} portable update (PID %TARGET_PID%) > "%UPD_LOG%"\r\n'
            "set /a RETRIES=0\r\n"
            ":waitloop\r\n"
            'tasklist /NH /FO CSV /FI "PID eq %TARGET_PID%" 2>NUL | findstr /C:",\\"%TARGET_PID%\\"," >NUL\r\n'
            "if errorlevel 1 goto afterwait\r\n"
            "set /a RETRIES+=1\r\n"
            "if %RETRIES% GEQ 15 goto forcekill\r\n"
            "ping -n 2 127.0.0.1 >NUL\r\n"
            "goto waitloop\r\n"
            ":forcekill\r\n"
            'echo [%DATE% %TIME%] Graceful exit timed out; force-closing old PID %TARGET_PID% >> "%UPD_LOG%"\r\n'
            "taskkill /F /T /PID %TARGET_PID% >NUL 2>&1\r\n"
            "ping -n 3 127.0.0.1 >NUL\r\n"
            ":afterwait\r\n"
            "ping -n 2 127.0.0.1 >NUL\r\n"
            'robocopy "%SRC_DIR%" "%EXE_DIR%" /E /IS /IT /R:8 /W:1 >NUL\r\n'
            'set "COPY_RC=%ERRORLEVEL%"\r\n'
            'echo [%DATE% %TIME%] Robocopy finished with code %COPY_RC% >> "%UPD_LOG%"\r\n'
            "ping -n 2 127.0.0.1 >NUL\r\n"
            'if not exist "%EXE_PATH%" goto cleanup\r\n'
            'echo [%DATE% %TIME%] Relaunching "%EXE_PATH%" >> "%UPD_LOG%"\r\n'
            'start "" "%EXE_PATH%"\r\n'
            ":cleanup\r\n"
            'rmdir /s /q "%STAGE_DIR%" >NUL 2>&1\r\n'
            'del /f /q "%ZIP_PATH%" >NUL 2>&1\r\n'
            'del /f /q "%~f0" >NUL 2>&1\r\n'
        )
        script_path.write_text(script, encoding="utf-8")

        subprocess.Popen(
            ["cmd.exe", "/d", "/c", str(script_path)],
            cwd=str(self._updates_dir),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            close_fds=True,
            creationflags=self._windows_popen_flags(),
        )

    def _spawn_linux_tarball(self, tar_path: Path) -> None:
        stage_dir = self._updates_dir / f"stage_{self.status.latest_version}"
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
        _safe_extract_tar(tar_path, stage_dir)

        source_dir = stage_dir / "DraftSage" if (stage_dir / "DraftSage").is_dir() else stage_dir
        script_path = self._updates_dir / "apply_update.sh"
        pid = os.getpid()

        script = (
            "#!/bin/sh\n"
            f"TARGET_PID={pid}\n"
            "i=0\n"
            "while kill -0 \"$TARGET_PID\" 2>/dev/null; do\n"
            "  i=$((i + 1))\n"
            "  [ \"$i\" -ge 20 ] && kill -9 \"$TARGET_PID\" 2>/dev/null && break\n"
            "  sleep 1\n"
            "done\n"
            "sleep 1\n"
            f"cp -Rf {shlex.quote(str(source_dir))}/. {shlex.quote(str(self._exe_path.parent))}/\n"
            f"chmod +x {shlex.quote(str(self._exe_path))}\n"
            f"nohup {shlex.quote(str(self._exe_path))} >/dev/null 2>&1 &\n"
            f"rm -rf {shlex.quote(str(stage_dir))} {shlex.quote(str(tar_path))} \"$0\"\n"
        )
        script_path.write_text(script, encoding="utf-8")
        script_path.chmod(script_path.stat().st_mode | stat.S_IXUSR)

        subprocess.Popen(
            ["/bin/sh", str(script_path)],
            cwd=str(self._updates_dir),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            close_fds=True,
            start_new_session=True,
        )

    def _spawn_macos_dmg(self, dmg_path: Path) -> None:
        exe_str = str(self._exe_path)
        app_marker = ".app/Contents/MacOS/"
        if app_marker in exe_str:
            target_app = Path(exe_str.split(app_marker, 1)[0] + ".app")
        else:
            target_app = Path("/Applications/DraftSage.app")

        mount_point = self._updates_dir / f"mnt_{self.status.latest_version}"
        script_path = self._updates_dir / "apply_update.sh"
        pid = os.getpid()

        script = (
            "#!/bin/sh\n"
            f"TARGET_PID={pid}\n"
            "i=0\n"
            "while kill -0 \"$TARGET_PID\" 2>/dev/null; do\n"
            "  i=$((i + 1))\n"
            "  [ \"$i\" -ge 20 ] && kill -9 \"$TARGET_PID\" 2>/dev/null && break\n"
            "  sleep 1\n"
            "done\n"
            "sleep 1\n"
            f"mkdir -p {shlex.quote(str(mount_point))}\n"
            f"if hdiutil attach -nobrowse -quiet -mountpoint {shlex.quote(str(mount_point))} {shlex.quote(str(dmg_path))}; then\n"
            f"  if [ -d {shlex.quote(str(mount_point / 'DraftSage.app'))} ]; then\n"
            f"    rm -rf {shlex.quote(str(target_app))}\n"
            f"    ditto {shlex.quote(str(mount_point / 'DraftSage.app'))} {shlex.quote(str(target_app))}\n"
            "  fi\n"
            f"  hdiutil detach -quiet {shlex.quote(str(mount_point))} || true\n"
            "fi\n"
            f"open -n {shlex.quote(str(target_app))}\n"
            f"rm -rf {shlex.quote(str(mount_point))} {shlex.quote(str(dmg_path))} \"$0\"\n"
        )
        script_path.write_text(script, encoding="utf-8")
        script_path.chmod(script_path.stat().st_mode | stat.S_IXUSR)

        subprocess.Popen(
            ["/bin/sh", str(script_path)],
            cwd=str(self._updates_dir),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            close_fds=True,
            start_new_session=True,
        )

    async def apply_update(self, wait_for_download: bool = True) -> UpdateStatus:
        """Download (if needed), spawn detached OS updater, and trigger graceful app exit.

        When `wait_for_download=False` (used by the REST button click), if the package is not
        downloaded yet, kicks off a background download with live WebSocket progress and applies
        immediately once SHA-256 verification finishes (avoiding HTTP timeouts on slow networks).
        """
        if self.status.state == "installing":
            return self.status

        self._user_deferred = False
        if self._countdown_task and not self._countdown_task.done():
            self._countdown_task.cancel()
            self._countdown_task = None
        self.status.auto_install_countdown = 0
        self.status.deferred_reason = ""

        if not self.status.can_auto_install:
            if not self.status.update_available:
                await self.check_for_updates(force=True, trigger_auto_download=False)
            if not self.status.can_auto_install:
                self.status.error = (
                    "Self-update is only active in packaged desktop builds. "
                    "When running from source, update with `git pull` or download from GitHub Releases."
                )
                await self._emit()
                return self.status

        if not self._downloaded_path or not self._downloaded_path.is_file():
            if not wait_for_download:
                self._schedule_download(auto_apply=True, skip_countdown=True)
                await asyncio.sleep(0)
                return self.status
            await self.download_update(auto_apply=False)
            if self.status.state != "ready_to_install" or not self._downloaded_path:
                return self.status

        try:
            if self._expected_sha256:
                actual = compute_file_sha256(self._downloaded_path)
                if actual != self._expected_sha256:
                    raise ValueError("Update file integrity check failed before install.")

            mode = self.status.install_mode
            pkg_path = self._downloaded_path

            if mode == "windows_installer" or pkg_path.suffix.lower() == ".exe":
                self._spawn_windows_installer(pkg_path)
            elif mode == "windows_portable" or pkg_path.suffix.lower() == ".zip":
                self._spawn_windows_portable(pkg_path)
            elif mode == "macos_dmg" or pkg_path.suffix.lower() == ".dmg":
                self._spawn_macos_dmg(pkg_path)
            elif mode == "linux_tarball" or pkg_path.name.lower().endswith(".tar.gz"):
                self._spawn_linux_tarball(pkg_path)
            else:
                raise ValueError(f"Unsupported install package format: {pkg_path.name}")

            self.status.state = "installing"
            self.status.deferred_reason = ""
            self.status.error = ""
            await self._emit()

            if self._request_shutdown is not None:
                loop = asyncio.get_running_loop()
                loop.call_later(0.45, self._request_shutdown)

            return self.status
        except Exception as exc:
            logger.exception("Failed to launch update installer: %s", exc)
            self.status.state = "error"
            self.status.error = f"Could not launch update installer: {exc}"
            await self._emit()
            return self.status
