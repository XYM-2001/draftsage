"""Unit and integration tests for DraftSage's GitHub Releases Auto-Updater."""

from __future__ import annotations

import asyncio
import hashlib
import zipfile
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import pytest
from fastapi.testclient import TestClient

from draftsage.api.app import create_app
from draftsage.config import AppConfig, SecretStore, UpdateConfig
from draftsage.services.updater import (
    AutoUpdater,
    _safe_extract_zip,
    detect_install_mode,
    is_newer_version,
    parse_semver,
    parse_sha256sums,
    select_release_asset,
    validate_download_url,
)


def _mock_transport(handlers: dict[str, tuple[int, Any, dict[str, str] | None]]):
    def _handle(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        for key, (status, body, headers) in handlers.items():
            if url == key or url.endswith(key):
                hdrs = headers or {}
                if isinstance(body, bytes):
                    return httpx.Response(status, content=body, headers=hdrs, request=request)
                if isinstance(body, str):
                    return httpx.Response(status, text=body, headers=hdrs, request=request)
                return httpx.Response(status, json=body, headers=hdrs, request=request)
        return httpx.Response(404, json={"message": "Not Found"}, request=request)

    return httpx.MockTransport(_handle)


def test_semver_and_url_security() -> None:
    assert parse_semver("v0.4.3") == (0, 4, 3)
    assert parse_semver("1.2.10-beta.1") == (1, 2, 10)
    assert is_newer_version("v0.4.4", "0.4.3") is True
    assert is_newer_version("0.4.3", "0.4.3") is False
    assert is_newer_version("0.4.2", "0.4.3") is False

    assert validate_download_url("https://github.com/XYM-2001/draftsage/releases/download/v0.4.4/DraftSage-Setup-windows-x64.exe")
    assert validate_download_url("https://objects.githubusercontent.com/github-production-release-asset/foo")
    assert not validate_download_url("http://github.com/XYM-2001/draftsage/releases/latest")
    assert not validate_download_url("https://evil.example.com/DraftSage-Setup-windows-x64.exe")


def test_sha256sums_and_install_mode_detection(tmp_path: Path) -> None:
    parsed = parse_sha256sums(
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa  DraftSage-Setup-windows-x64.exe\n"
        "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb *dist/DraftSage-linux-x64.tar.gz\n"
    )
    assert parsed["DraftSage-Setup-windows-x64.exe"] == "a" * 64
    assert parsed["DraftSage-linux-x64.tar.gz"] == "b" * 64

    # Source mode
    assert detect_install_mode(frozen=False, platform_name="win32") == "source"

    # Windows installed via Inno Setup (has unins000.exe)
    win_inst = tmp_path / "inst"
    win_inst.mkdir()
    (win_inst / "unins000.exe").write_bytes(b"unins")
    assert detect_install_mode(frozen=True, platform_name="win32", exe_path=win_inst / "DraftSage.exe") == "windows_installer"

    # Windows portable zip (has _internal/ and no unins000.exe)
    win_port = tmp_path / "port"
    (win_port / "_internal").mkdir(parents=True)
    assert detect_install_mode(frozen=True, platform_name="win32", exe_path=win_port / "DraftSage.exe") == "windows_portable"

    # macOS & Linux
    assert detect_install_mode(frozen=True, platform_name="darwin", exe_path=tmp_path / "DraftSage") == "macos_dmg"
    assert detect_install_mode(frozen=True, platform_name="linux", exe_path=tmp_path / "DraftSage") == "linux_tarball"

    assets = [
        {
            "name": "DraftSage-Setup-windows-x64.exe",
            "browser_download_url": "https://github.com/XYM-2001/draftsage/releases/download/v0.4.4/DraftSage-Setup-windows-x64.exe",
            "size": 50_000_000,
        },
        {
            "name": "DraftSage-windows-x64-portable.zip",
            "browser_download_url": "https://github.com/XYM-2001/draftsage/releases/download/v0.4.4/DraftSage-windows-x64-portable.zip",
            "size": 52_000_000,
        },
        {
            "name": "SHA256SUMS.txt",
            "browser_download_url": "https://github.com/XYM-2001/draftsage/releases/download/v0.4.4/SHA256SUMS.txt",
            "size": 256,
        },
    ]
    a_inst, chk = select_release_asset(assets, "windows_installer")
    assert a_inst is not None and a_inst["name"] == "DraftSage-Setup-windows-x64.exe"
    assert chk is not None and chk["name"] == "SHA256SUMS.txt"

    a_port, _ = select_release_asset(assets, "windows_portable")
    assert a_port is not None and a_port["name"] == "DraftSage-windows-x64-portable.zip"


def test_safe_extract_zip_blocks_path_traversal(tmp_path: Path) -> None:
    bad_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../../outside.txt", "pwned")
    with pytest.raises(ValueError, match="Unsafe zip member path"):
        _safe_extract_zip(bad_zip, tmp_path / "extract")


@pytest.mark.asyncio
async def test_auto_updater_check_verify_sha256_and_match_safe_defer(tmp_path: Path) -> None:
    installer_bytes = b"MZ-FAKE-DRAFTSAGE-SETUP-v0.4.4-PAYLOAD" * 64
    good_sha = hashlib.sha256(installer_bytes).hexdigest()

    release_payload = {
        "tag_name": "v0.4.4",
        "name": "DraftSage v0.4.4",
        "body": "Bug fixes and improvements",
        "html_url": "https://github.com/XYM-2001/draftsage/releases/tag/v0.4.4",
        "published_at": "2026-12-16T00:00:00Z",
        "draft": False,
        "prerelease": False,
        "assets": [
            {
                "name": "DraftSage-Setup-windows-x64.exe",
                "browser_download_url": "https://github.com/XYM-2001/draftsage/releases/download/v0.4.4/DraftSage-Setup-windows-x64.exe",
                "size": len(installer_bytes),
            },
            {
                "name": "SHA256SUMS.txt",
                "browser_download_url": "https://github.com/XYM-2001/draftsage/releases/download/v0.4.4/SHA256SUMS.txt",
                "size": 120,
            },
        ],
    }

    transport = _mock_transport(
        {
            "https://api.github.com/repos/XYM-2001/draftsage/releases/latest": (200, release_payload, {"etag": '"v044"'}),
            "DraftSage-Setup-windows-x64.exe": (200, installer_bytes, {"content-length": str(len(installer_bytes))}),
            "SHA256SUMS.txt": (200, f"{good_sha}  DraftSage-Setup-windows-x64.exe\n", None),
        }
    )

    install_dir = tmp_path / "app"
    install_dir.mkdir()
    (install_dir / "unins000.exe").write_bytes(b"unins")
    exe_path = install_dir / "DraftSage.exe"
    exe_path.write_bytes(b"old-exe")

    match_busy = {"busy": True}
    shutdown_called = {"count": 0}
    spawned_cmds: list[list[str]] = []

    updater = AutoUpdater(
        config=UpdateConfig(enabled=True, auto_install=True),
        current_version="0.4.3",
        is_match_busy=lambda: match_busy["busy"],
        request_shutdown=lambda: shutdown_called.__setitem__("count", shutdown_called["count"] + 1),
        updates_dir=tmp_path / "updates",
        frozen=True,
        platform_name="win32",
        exe_path=exe_path,
        countdown_seconds=0,
    )
    updater._client = httpx.AsyncClient(transport=transport, follow_redirects=True)

    try:
        st = await updater.check_for_updates(force=True, trigger_auto_download=False)
        assert st.state == "available"
        assert st.update_available is True
        assert st.latest_version == "0.4.4"
        assert st.can_auto_install is True
        assert st.install_mode == "windows_installer"

        # While in a live match/ChampSelect, auto-apply must DEFER and never spawn or shut down
        with patch("draftsage.services.updater.subprocess.Popen") as mock_popen:
            st_dl = await updater.download_update(auto_apply=True)
            assert st_dl.state == "ready_to_install"
            assert st_dl.sha256_verified is True
            assert st_dl.progress_pct == 100.0
            assert "waiting until your draft or match finishes" in st_dl.deferred_reason.lower()
            mock_popen.assert_not_called()

        # Once the match ends and player returns to Standby, on_match_idle() applies silently!
        match_busy["busy"] = False

        def _fake_popen(cmd, **_kwargs):
            spawned_cmds.append(list(cmd))
            return None

        with patch("draftsage.services.updater.subprocess.Popen", side_effect=_fake_popen):
            await updater.on_match_idle()
            await asyncio.sleep(0.05)
            assert updater.status.state == "installing"
            assert len(spawned_cmds) == 1
            assert spawned_cmds[0][0] == "cmd.exe"
            script_text = (tmp_path / "updates" / "apply_update.cmd").read_text(encoding="utf-8")
            assert "/VERYSILENT" in script_text
            assert "/CLOSEAPPLICATIONS" in script_text
            assert str(install_dir) in script_text

            # Wait briefly for the scheduled 0.45s graceful shutdown callback
            await asyncio.sleep(0.55)
            assert shutdown_called["count"] == 1
    finally:
        await updater.aclose()


@pytest.mark.asyncio
async def test_auto_updater_rejects_corrupted_sha256(tmp_path: Path) -> None:
    installer_bytes = b"CORRUPTED-PAYLOAD"
    release_payload = {
        "tag_name": "v0.4.4",
        "name": "DraftSage v0.4.4",
        "html_url": "https://github.com/XYM-2001/draftsage/releases/tag/v0.4.4",
        "assets": [
            {
                "name": "DraftSage-linux-x64.tar.gz",
                "browser_download_url": "https://github.com/XYM-2001/draftsage/releases/download/v0.4.4/DraftSage-linux-x64.tar.gz",
                "size": len(installer_bytes),
            },
            {
                "name": "SHA256SUMS.txt",
                "browser_download_url": "https://github.com/XYM-2001/draftsage/releases/download/v0.4.4/SHA256SUMS.txt",
                "size": 100,
            },
        ],
    }
    transport = _mock_transport(
        {
            "https://api.github.com/repos/XYM-2001/draftsage/releases/latest": (200, release_payload, None),
            "DraftSage-linux-x64.tar.gz": (200, installer_bytes, None),
            "SHA256SUMS.txt": (200, f"{'0' * 64}  DraftSage-linux-x64.tar.gz\n", None),
        }
    )

    updater = AutoUpdater(
        current_version="0.4.3",
        updates_dir=tmp_path / "updates",
        frozen=True,
        platform_name="linux",
        exe_path=tmp_path / "DraftSage",
    )
    updater._client = httpx.AsyncClient(transport=transport, follow_redirects=True)
    try:
        await updater.check_for_updates(force=True, trigger_auto_download=False)
        st = await updater.download_update(auto_apply=True)
        assert st.state == "error"
        assert "SHA-256 verification failed" in st.error
        assert st.sha256_verified is False
    finally:
        await updater.aclose()


def test_updates_rest_endpoints_and_config_roundtrip(tmp_path: Path) -> None:
    app = create_app(
        config=AppConfig(),
        secrets=SecretStore(),
        cache_path=tmp_path / "cache.db",
        start_lcu=False,
    )
    with TestClient(app) as client:
        boot = client.get("/api/bootstrap")
        assert boot.status_code == 200
        body = boot.json()
        assert "update_status" in body
        assert body["config"]["updates"]["enabled"] is True
        assert body["config"]["updates"]["auto_install"] is True

        st_res = client.get("/api/updates/status")
        assert st_res.status_code == 200
        assert st_res.json()["install_mode"] == "source"

        cfg_res = client.put(
            "/api/config",
            json={"updates": {"enabled": True, "auto_install": False}, "persist": False},
        )
        assert cfg_res.status_code == 200
        assert cfg_res.json()["config"]["updates"]["auto_install"] is False

        defer_res = client.post("/api/updates/defer")
        assert defer_res.status_code == 200
        assert defer_res.json()["auto_install_countdown"] == 0
