"""Tests verifying Riot Games Developer Policy & Game Integrity compliance."""

from pathlib import Path

import pytest

from draftsage.compliance.audit import run_compliance_audit
from draftsage.compliance.policy import (
    RIOT_LEGAL_DISCLAIMER,
    RiotComplianceViolationError,
    anonymize_champ_select_session,
    assert_lcu_request_compliant,
    assert_riot_api_path_compliant,
    validate_recommendation_bundle,
)


def test_lcu_guard_allows_readonly_allowlist():
    assert_lcu_request_compliant("GET", "/lol-champ-select/v1/session")
    assert_lcu_request_compliant("GET", "/lol-gameflow/v1/gameflow-phase")
    assert_lcu_request_compliant("GET", "/lol-summoner/v1/current-summoner")


@pytest.mark.parametrize(
    "method,path",
    [
        ("POST", "/lol-champ-select/v1/session"),
        ("PATCH", "/lol-champ-select/v1/session/actions/1"),
        ("POST", "/lol-matchmaking/v1/ready-check/accept"),
        ("GET", "/chat/v5/participants/champ-select"),
        ("GET", "/lol-match-history/v1/products/lol/current-summoner/matches"),
    ],
)
def test_lcu_guard_blocks_writes_and_disallowed_paths(method: str, path: str):
    with pytest.raises(RiotComplianceViolationError):
        assert_lcu_request_compliant(method, path)


def test_riot_api_guard_blocks_deprecated_summoner_by_name():
    assert_riot_api_path_compliant("/riot/account/v1/accounts/by-riot-id/Faker/KR1")
    with pytest.raises(RiotComplianceViolationError):
        assert_riot_api_path_compliant("/lol/summoner/v4/summoners/by-name/Faker")


def test_champ_select_anonymizer_scrubs_all_non_self_identifiers():
    raw = {
        "localPlayerCellId": 2,
        "myTeam": [
            {"cellId": 0, "championId": 516, "summonerName": "TopSecret", "puuid": "p0", "riotId": "Top#NA1"},
            {"cellId": 1, "championId": 59, "summonerName": "JgSecret", "puuid": "p1", "summonerId": "s1"},
            {"cellId": 2, "championId": 103, "summonerName": "Me", "puuid": "self-p"},
        ],
        "theirTeam": [
            {"cellId": 5, "championId": 517, "summonerName": "EnemyMid", "puuid": "e5", "gameName": "Bad"},
        ],
    }
    clean = anonymize_champ_select_session(raw)
    assert clean["anonymized"] is True

    labels = [m["displayLabel"] for m in clean["myTeam"]]
    assert labels == ["Ally 1", "Ally 2", "You"]

    for member in (*clean["myTeam"], *clean["theirTeam"]):
        for sensitive in ("summonerName", "puuid", "riotId", "summonerId", "gameName", "tagLine"):
            assert sensitive not in member

    assert clean["theirTeam"][0]["displayLabel"] == "Enemy 1"


def test_recommendation_bundle_enforces_diversity_and_legality():
    # Too few choices violates Riot's "do not dictate player decisions" rule
    single = [{"champion_name": "Ahri", "rationale": "Only pick Ahri."}]
    violations = validate_recommendation_bundle(single, set())
    assert any("multiple choices" in v for v in violations)

    # Recommending an already banned champion is caught
    three_with_banned = [
        {"champion_name": "Ahri", "rationale": "Good comfort pick."},
        {"champion_name": "Sylas", "rationale": "Strong skirmisher."},
        {"champion_name": "Galio", "rationale": "Anti-AP tank."},
    ]
    violations_banned = validate_recommendation_bundle(three_with_banned, {"Sylas"})
    assert any("already banned or picked" in v for v in violations_banned)

    # Prohibited Arena Augment win rate / MMR calculator phrasing is caught
    prohibited = [
        {"champion_name": "Ahri", "rationale": "Check augment win rate and estimated MMR."},
        {"champion_name": "Orianna", "rationale": "Control mage."},
        {"champion_name": "Galio", "rationale": "Anti-AP."},
    ]
    violations_text = validate_recommendation_bundle(prohibited, set())
    assert len(violations_text) >= 2


def test_full_repository_compliance_audit_passes():
    repo_root = Path(__file__).resolve().parents[1]
    report = run_compliance_audit(repo_root)
    failed = [c for c in report.checks if not c.passed]
    assert report.passed, f"Compliance checks failed: {failed}"
    assert "isn't endorsed by Riot Games" in RIOT_LEGAL_DISCLAIMER
