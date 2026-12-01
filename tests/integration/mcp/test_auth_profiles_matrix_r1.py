import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Final

import pytest
from integration._support.client import Gateway
from integration._support.mcp_profile_matrix import (
    ALPHA,
    BRAVO,
    BROKEN_GRANTS,
    DEFAULT_CREDENTIAL,
    DEFAULT_TENANT,
    PROFILE_UNAVAILABLE_MARKER,
    RUNTIME_ENTRIES,
    SECRET_MARK,
    CallerKind,
    Carriers,
    Entry,
    Grant,
    Kind,
    Rig,
    Verdict,
    assert_refused,
    assert_served,
    break_stored_profile,
    build_callers,
    hashed,
    profile_fixture,
    profile_peer,
    register_profiled_server,
    run_entry,
    scan_proxy_logs,
    sweep_responses,
    verdict,
    withdraw_server_reach,
)
from integration._support.oauth_server import AuthorizationServer, oauth_server


@dataclass(frozen=True, slots=True)
class Cell:
    caller: CallerKind
    carriers: Carriers
    kind: Kind
    entry: Entry


SOURCES: Final = (
    ("agent-only", CallerKind.AGENT_KEY, lambda held: Carriers(agent=held)),
    ("key-only", CallerKind.KEY, lambda held: Carriers(key=held)),
    ("team-only", CallerKind.TEAM_KEY, lambda held: Carriers(team=held)),
    ("key-over-team", CallerKind.TEAM_KEY, lambda held: Carriers(key=held, team=Grant.VALID)),
    ("agent-over-key", CallerKind.AGENT_KEY, lambda held: Carriers(agent=held, key=Grant.VALID)),
)
OVERRIDES: Final = ("key-over-team", "agent-over-key")
STATES_ON_OVERRIDES: Final = (Grant.REMOVED, Grant.UNREADABLE)


def _cells() -> Iterator[object]:
    for source, caller, carriers in SOURCES:
        for held in (Grant.DEFAULT, Grant.VALID, *sorted(BROKEN_GRANTS, key=list(Grant).index)):
            if source in OVERRIDES and held in BROKEN_GRANTS and held not in STATES_ON_OVERRIDES:
                continue
            for kind in (Kind.BEARER, Kind.OAUTH2_CLIENT_CREDENTIALS) if held is Grant.VALID else (Kind.BEARER,):
                for entry in RUNTIME_ENTRIES:
                    yield pytest.param(
                        Cell(caller, carriers(held), kind, entry),
                        id=f"{source}-{held.value}-{kind.value}-{entry.value}",
                    )
    for caller in (CallerKind.KEY, CallerKind.TEAM_KEY, CallerKind.AGENT_KEY):
        for entry in RUNTIME_ENTRIES:
            yield pytest.param(
                Cell(caller, Carriers(), Kind.BEARER, entry), id=f"no-grant-{caller.value}-{entry.value}"
            )
    for entry in (Entry.REST_LIST, Entry.REST_CALL):
        yield pytest.param(
            Cell(CallerKind.DASHBOARD, Carriers(team=Grant.VALID), Kind.BEARER, entry),
            id=f"team-only-valid-{CallerKind.DASHBOARD.value}-{entry.value}",
        )


@pytest.fixture(scope="module")
def issuer() -> Iterator[AuthorizationServer]:
    with oauth_server(mint=lambda grant: f"{SECRET_MARK}-token-{uuid.uuid4().hex}") as server:
        yield server


@pytest.fixture(scope="module", autouse=True)
def proxy_logs_stay_clean() -> Iterator[None]:
    yield
    scan_proxy_logs()


@pytest.mark.parametrize("cell", _cells())
def test_the_credential_the_upstream_sees_follows_the_callers_grant(
    gateway: Gateway, issuer: AuthorizationServer, cell: Cell
) -> None:
    expected: Final = verdict(
        has_profiles=True, carriers=Carriers() if cell.caller is CallerKind.DASHBOARD else cell.carriers
    )
    with sweep_responses(gateway), profile_peer() as peer, gateway.scenario() as scenario:
        selected: Final = profile_fixture(cell.kind, ALPHA, issuer)
        alias: Final = "r1" + uuid.uuid4().hex[:8]
        server_id: Final = register_profiled_server(
            scenario, peer.url, alias, (selected, profile_fixture(Kind.BEARER, BRAVO))
        )
        key, headers = build_callers(scenario, server_id, cell.caller, cell.carriers)
        stored_state: Final = cell.carriers.effective
        if stored_state in BROKEN_GRANTS and stored_state is not Grant.UNREADABLE:
            break_stored_profile(server_id, stored_state)
        rig: Final = Rig(gateway, server_id, alias, peer, key, headers)
        peer.drain()

        observed: Final = run_entry(rig, cell.entry)
        seen: Final = peer.drain()

        if expected is Verdict.REFUSED:
            assert seen == ()
            assert_refused(cell.entry, observed)
            return
        if expected is Verdict.DEFAULT:
            assert_served(observed, seen, lambda credential: credential == DEFAULT_CREDENTIAL, tenant=DEFAULT_TENANT)
        else:
            assert_served(observed, seen, selected.accepts, tenant=None)


@pytest.mark.parametrize("entry", RUNTIME_ENTRIES, ids=lambda entry: entry.value)
def test_a_request_with_no_credential_reaches_no_upstream(gateway: Gateway, entry: Entry) -> None:
    with sweep_responses(gateway), profile_peer() as peer, gateway.scenario() as scenario:
        alias: Final = "r1" + uuid.uuid4().hex[:8]
        server_id: Final = register_profiled_server(scenario, peer.url, alias, (profile_fixture(Kind.BEARER, ALPHA),))
        rig: Final = Rig(gateway, server_id, alias, peer, None, {})
        peer.drain()

        observed: Final = run_entry(rig, entry)

        assert peer.drain() == ()
        assert all(outcome.status in (401, 403) or outcome.is_error for outcome in observed), observed


@pytest.mark.parametrize("entry", RUNTIME_ENTRIES, ids=lambda entry: entry.value)
def test_a_grant_on_a_server_the_key_cannot_reach_changes_nothing_and_reaches_no_upstream(
    gateway: Gateway, entry: Entry
) -> None:
    with sweep_responses(gateway), profile_peer() as peer, gateway.scenario() as scenario:
        alias: Final = "r1" + uuid.uuid4().hex[:8]
        server_id: Final = register_profiled_server(
            scenario, peer.url, alias, (profile_fixture(Kind.BEARER, ALPHA), profile_fixture(Kind.BEARER, BRAVO))
        )
        key, headers = build_callers(scenario, server_id, CallerKind.KEY, Carriers(key=Grant.VALID))
        withdraw_server_reach("LiteLLM_VerificationToken", "token", hashed(str(key)))
        peer.drain()

        observed: Final = run_entry(Rig(gateway, server_id, alias, peer, key, headers), entry)

        assert verdict(has_profiles=True, carriers=Carriers(key=Grant.VALID), reaches=False) is Verdict.DEFAULT
        assert peer.drain() == ()
        assert not any(outcome.tags or PROFILE_UNAVAILABLE_MARKER in outcome.text for outcome in observed), observed
