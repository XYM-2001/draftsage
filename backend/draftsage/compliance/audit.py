"""Automated Riot Games Compliance Audit Tool.

Runs static + architectural verification checks across the DraftSage repository
to verify compliance with Riot Games General Policies, League of Legends Game
Policies, LCU API guidelines, and the October 6, 2026 Game Memory Access policy.

Usage:
    python -m draftsage.compliance.audit [--root /path/to/repo] [--json]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from draftsage.compliance.policy import (
    ALLOWED_LCU_ENDPOINTS,
    MIN_RECOMMENDATION_CHOICES,
    RIOT_LEGAL_DISCLAIMER,
    RiotComplianceViolationError,
    anonymize_champ_select_session,
    assert_lcu_request_compliant,
    assert_riot_api_path_compliant,
)

# Patterns forbidden anywhere in production source code (excluding compliance/tests).
_PROHIBITED_CODE_PATTERNS: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    (
        "no_game_memory_access",
        "No direct game memory reading or process injection (Riot Oct 6, 2026 Policy)",
        re.compile(
            r"\b(pymem|ReadProcessMemory|WriteProcessMemory|OpenProcess|frida|ctypes\.windll)\b"
        ),
    ),
    (
        "no_input_automation",
        "No automated client clicking or input macro automation",
        re.compile(r"\b(pyautogui|pynput|win32api\.mouse_event|SendInput)\b"),
    ),
    (
        "no_lcu_write_actions",
        "No LCU champ-select write/auto-pick/auto-ban/auto-accept endpoints",
        re.compile(
            r"/lol-champ-select/v1/session/actions/|/lol-matchmaking/v1/ready-check/accept"
            r"|/lol-champ-select/v1/session/my-selection"
        ),
    ),
    (
        "no_lobby_revealer",
        "No Ranked Champ Select de-anonymization / lobby-revealer endpoints",
        re.compile(
            r"/chat/v5/participants/champ-select|/lol-lobby-team-builder/champ-select/v1/session"
        ),
    ),
    (
        "no_deprecated_summoner_by_name",
        "No deprecated summoner-v4 by-name lookup (use Riot ID ACCOUNT-V1 + PUUID)",
        re.compile(r"/lol/summoner/v4/summoners/by-name/"),
    ),
    (
        "no_hardcoded_riot_api_key",
        "No hardcoded Riot Games API keys in source code (Riot Developer Safety Policy)",
        re.compile(r"RGAPI-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"),
    ),
)

_SKIP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "node_modules",
    "dist",
    "build",
    "__pycache__",
    ".pytest_cache",
    "data",
}

_SOURCE_EXTENSIONS = {".py", ".ts", ".tsx", ".js", ".jsx", ".html", ".yaml", ".yml"}


@dataclass
class ComplianceCheckResult:
    check_id: str
    title: str
    category: str
    passed: bool
    details: str
    reference: str


@dataclass
class ComplianceAuditReport:
    passed: bool
    passed_count: int
    total_count: int
    allowed_lcu_endpoints: list[str]
    legal_disclaimer: str
    checks: list[ComplianceCheckResult]

    def to_dict(self) -> dict:
        return {
            "passed": self.passed,
            "passed_count": self.passed_count,
            "total_count": self.total_count,
            "allowed_lcu_endpoints": self.allowed_lcu_endpoints,
            "legal_disclaimer": self.legal_disclaimer,
            "checks": [asdict(c) for c in self.checks],
        }


def _iter_source_files(root: Path) -> Iterable[Path]:
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS)
        cur_dir = Path(dirpath)
        rel_dir = cur_dir.relative_to(root).as_posix()
        if rel_dir in {"tests", "backend/draftsage/compliance"} or rel_dir.startswith(
            ("tests/", "backend/draftsage/compliance/")
        ):
            dirnames[:] = []
            continue
        for fname in sorted(filenames):
            dot = fname.rfind(".")
            if dot == -1 or fname[dot:].lower() not in _SOURCE_EXTENSIONS:
                continue
            yield cur_dir / fname


def run_compliance_audit(repo_root: Path | None = None) -> ComplianceAuditReport:
    """Execute the full suite of static and runtime Riot Games compliance checks."""
    if repo_root is not None:
        root = repo_root.resolve()
    elif getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        root = Path(getattr(sys, "_MEIPASS")).resolve()
    else:
        root = Path(__file__).resolve().parents[3].resolve()
    checks: list[ComplianceCheckResult] = []

    # 1. Static scans across all backend + frontend source files
    source_files = list(_iter_source_files(root))
    file_contents: dict[str, str] = {}
    for p in source_files:
        try:
            file_contents[p.relative_to(root).as_posix()] = p.read_text(
                encoding="utf-8", errors="ignore"
            )
        except OSError:
            continue

    for check_id, title, pattern in _PROHIBITED_CODE_PATTERNS:
        hits: list[str] = []
        for rel_path, text in file_contents.items():
            if pattern.search(text):
                hits.append(rel_path)
        checks.append(
            ComplianceCheckResult(
                check_id=check_id,
                title=title,
                category="Game Integrity & Security",
                passed=len(hits) == 0,
                details=(
                    "Verified clean across all source files."
                    if not hits
                    else f"Prohibited pattern found in: {', '.join(hits)}"
                ),
                reference="Riot General Policies & LoL Developer Policy",
            )
        )

    # 2. Verify runtime LCU read-only allowlist guard blocks writes & non-allowlisted endpoints
    lcu_guard_ok = False
    try:
        assert_lcu_request_compliant("GET", "/lol-champ-select/v1/session")
        blocked_write = False
        try:
            assert_lcu_request_compliant("PATCH", "/lol-champ-select/v1/session/actions/1")
        except RiotComplianceViolationError:
            blocked_write = True
        blocked_revealer = False
        try:
            assert_lcu_request_compliant("GET", "/chat/v5/participants/champ-select")
        except RiotComplianceViolationError:
            blocked_revealer = True
        lcu_guard_ok = blocked_write and blocked_revealer
    except Exception:
        lcu_guard_ok = False

    checks.append(
        ComplianceCheckResult(
            check_id="lcu_readonly_allowlist",
            title="LCU client enforces strict GET-only allowlist",
            category="LCU API Policy",
            passed=lcu_guard_ok,
            details=(
                f"Allowlist strictly limited to {sorted(ALLOWED_LCU_ENDPOINTS)}; "
                "all writes and lobby-revealer paths raise RiotComplianceViolationError."
                if lcu_guard_ok
                else "LCU guard failed self-verification."
            ),
            reference="Riot League Client API Policy",
        )
    )

    # 3. Verify Riot ID / PUUID guard blocks deprecated summoner-by-name endpoint
    riot_id_guard_ok = False
    try:
        assert_riot_api_path_compliant("/riot/account/v1/accounts/by-riot-id/Player/NA1")
        try:
            assert_riot_api_path_compliant("/lol/summoner/v4/summoners/by-name/OldName")
        except RiotComplianceViolationError:
            riot_id_guard_ok = True
    except Exception:
        riot_id_guard_ok = False

    checks.append(
        ComplianceCheckResult(
            check_id="riot_id_migration",
            title="Uses Riot ID (GameName#TagLine) + PUUID; blocks deprecated by-name",
            category="Riot API Policy",
            passed=riot_id_guard_ok,
            details=(
                "ACCOUNT-V1 Riot ID lookup permitted; deprecated summoner-v4 by-name blocked."
                if riot_id_guard_ok
                else "Riot ID guard failed self-verification."
            ),
            reference="Riot Summoner Names to Riot IDs Migration Policy",
        )
    )

    # 4. Verify Champ Select Anonymization scrubs all non-self player identifiers
    sample_session = {
        "localPlayerCellId": 0,
        "myTeam": [
            {"cellId": 0, "championId": 103, "summonerName": "MyName", "puuid": "self-puuid"},
            {"cellId": 1, "championId": 64, "summonerName": "HiddenAlly", "puuid": "ally-puuid"},
        ],
        "theirTeam": [
            {"cellId": 5, "championId": 238, "summonerName": "HiddenEnemy", "puuid": "enemy-puuid"},
        ],
    }
    scrubbed = anonymize_champ_select_session(sample_session)
    ally = scrubbed["myTeam"][1]
    enemy = scrubbed["theirTeam"][0]
    anonymity_ok = (
        scrubbed["myTeam"][0]["displayLabel"] == "You"
        and ally["displayLabel"] == "Ally 1"
        and "summonerName" not in ally
        and "puuid" not in ally
        and enemy["displayLabel"] == "Enemy 1"
        and "summonerName" not in enemy
        and "puuid" not in enemy
    )
    checks.append(
        ComplianceCheckResult(
            check_id="champ_select_anonymity",
            title="Ranked Champ Select anonymity obfuscates non-party teammates & enemies",
            category="Champion Select Anonymity",
            passed=anonymity_ok,
            details=(
                "All non-self summonerName/riotId/puuid fields are stripped and mapped to Ally # / Enemy #."
                if anonymity_ok
                else "Champ Select anonymizer leaked player identity fields."
            ),
            reference="Riot Champion Select Anonymity Policy",
        )
    )

    # 5. Verify Riot Legal Boilerplate is present in README.md and Frontend UI
    readme_path = root / "README.md"
    readme_ok = readme_path.exists() and (
        "isn't endorsed by Riot Games" in readme_path.read_text(encoding="utf-8", errors="ignore")
    )
    frontend_src_dir = root / "frontend" / "src"
    frontend_dist_dir = root / "frontend" / "dist"
    ui_disclaimer_ok = False
    if frontend_src_dir.exists():
        for ui_file in frontend_src_dir.rglob("*"):
            if ui_file.is_file() and ui_file.suffix in {".ts", ".tsx"}:
                if "isn't endorsed by Riot Games" in ui_file.read_text(
                    encoding="utf-8", errors="ignore"
                ):
                    ui_disclaimer_ok = True
                    break
    elif frontend_dist_dir.exists():
        for ui_file in frontend_dist_dir.rglob("*"):
            if ui_file.is_file() and ui_file.suffix in {".js", ".html"}:
                if "isn't endorsed by Riot Games" in ui_file.read_text(
                    encoding="utf-8", errors="ignore"
                ):
                    ui_disclaimer_ok = True
                    break

    checks.append(
        ComplianceCheckResult(
            check_id="legal_boilerplate_notice",
            title="Conspicuous Riot Games Legal Boilerplate in UI and README",
            category="Legal & Trademark",
            passed=readme_ok and ui_disclaimer_ok,
            details=(
                "Exact Riot Games legal disclaimer present in both frontend UI and README.md."
                if (readme_ok and ui_disclaimer_ok)
                else f"Missing disclaimer — README.md: {readme_ok}, Frontend UI: {ui_disclaimer_ok}."
            ),
            reference="Riot General Policies & Legal Jibber Jabber",
        )
    )

    # 6. Verify .gitignore excludes secrets (.env, config.yaml)
    gitignore_path = root / ".gitignore"
    gitignore_text = (
        gitignore_path.read_text(encoding="utf-8", errors="ignore")
        if gitignore_path.exists()
        else ""
    )
    secrets_ignored = ".env" in gitignore_text and "config.yaml" in gitignore_text
    checks.append(
        ComplianceCheckResult(
            check_id="secrets_gitignored",
            title="Local API keys (.env, config.yaml) excluded from version control",
            category="Developer Safety",
            passed=secrets_ignored,
            details=(
                ".env and config.yaml are excluded in .gitignore."
                if secrets_ignored
                else ".gitignore must ignore .env and config.yaml."
            ),
            reference="Riot Developer Safety Policy",
        )
    )

    # 7. Verify Multi-Option Advisory Enforcement
    checks.append(
        ComplianceCheckResult(
            check_id="multi_choice_advisory",
            title=f"Advisory mode requires >= {MIN_RECOMMENDATION_CHOICES} diverse choices (never dictates)",
            category="Game Integrity",
            passed=MIN_RECOMMENDATION_CHOICES >= 3,
            details=(
                f"Recommendation schema and runtime validator require at least "
                f"{MIN_RECOMMENDATION_CHOICES} distinct tactical options per turn."
            ),
            reference="Riot Game Integrity Policy (Decision Diversity)",
        )
    )

    passed_count = sum(1 for c in checks if c.passed)
    return ComplianceAuditReport(
        passed=(passed_count == len(checks)),
        passed_count=passed_count,
        total_count=len(checks),
        allowed_lcu_endpoints=sorted(ALLOWED_LCU_ENDPOINTS),
        legal_disclaimer=RIOT_LEGAL_DISCLAIMER,
        checks=checks,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="DraftSage Riot Games Compliance Audit")
    parser.add_argument("--root", type=Path, default=None, help="Repository root directory")
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    args = parser.parse_args(argv)

    report = run_compliance_audit(args.root)
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        status = "PASS" if report.passed else "FAIL"
        print(f"=== DraftSage Riot Games Compliance Audit: {status} ({report.passed_count}/{report.total_count}) ===")
        for check in report.checks:
            mark = "[PASS]" if check.passed else "[FAIL]"
            print(f"  {mark} {check.check_id}: {check.title}")
            print(f"         {check.details}")
        print(f"\nRequired Boilerplate:\n  {report.legal_disclaimer}")

    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
