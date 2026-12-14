import json

import pytest

from ddplab.agent_trace.network import (
    LOOKUP_MAX_NS,
    annotate_network,
    connect_detail,
    host_class,
    parse_dest,
    unix_class,
)
from ddplab.agent_trace.parse import parse_line
from ddplab.agent_trace.schema import Event
from ddplab.agent_trace.sessions import load_run
from ddplab.agent_trace.tokenization import event_token


def ev(ts, kind, a1="", a2="", pid=10, tid=10, comm="python3"):
    return Event(ts, kind, pid, tid, comm, a1, a2)


@pytest.mark.parametrize(
    "dest, expected",
    [
        ("inet:151.101.0.223:443", ("inet", "151.101.0.223", 443)),
        ("inet6:[2a04:4e42::223]:443", ("inet6", "2a04:4e42::223", 443)),
        ("unix:/var/run/nscd/socket", ("unix", "/var/run/nscd/socket", None)),
        ("unix:", ("unix", "", None)),
        ("unspec", ("unspec", "", None)),
        ("fam:16", ("other", "", None)),
        ("7", ("unknown", "", None)),  # v1 trace: a file descriptor
    ],
)
def test_parse_dest(dest, expected):
    assert parse_dest(dest) == expected


@pytest.mark.parametrize(
    "host, cls",
    [
        ("api.anthropic.com", "llm"),
        ("bedrock-runtime.us-east-1.amazonaws.com", "llm"),
        ("files.pythonhosted.org", "pkg"),
        ("registry.npmjs.org", "pkg"),
        ("codeload.github.com", "vcs"),
        ("notgithub.com", "other"),  # suffix match stops at a label boundary
        ("o123.ingest.sentry.io", "telemetry"),
        ("DESKTOP-EXAMPLE1", "local"),
        ("localhost", "local"),
        ("10.0.0.5", "ip_private"),
        ("example.org.", "other"),
        ("", "empty"),
    ],
)
def test_host_class(host, cls):
    assert host_class(host) == cls


def test_unix_class():
    assert unix_class("/var/run/nscd/socket") == "nscd"
    assert unix_class("/run/systemd/userdb/io.systemd.DynamicUser") == "systemd"
    assert unix_class("") == "abstract"
    assert unix_class("/dev/log") == "dev"


def test_connect_detail():
    assert connect_detail("inet:151.101.0.223:443", "pypi.org") == "https:pkg"
    assert connect_detail("inet:151.101.0.223:443") == "https:public"  # no lookup seen
    assert connect_detail("inet:10.255.255.254:53") == "dns:private"
    assert connect_detail("inet6:[::1]:8080") == "highport:loopback"
    assert connect_detail("unix:/var/run/nscd/socket") == "unix:nscd"
    assert connect_detail("7") == ""  # v1 traces keep the old "connect:" token


def test_parse_line_reads_v2_kinds():
    e = parse_line("5\tdns\t10\t11\tBun DNS 6\tapi.anthropic.com\t\n")
    assert e is not None and e.kind == "dns" and e.a1 == "api.anthropic.com" and e.tid == 11
    e = parse_line("6\tconnect\t10\t10\tcurl\tinet6:[2a04:4e42::223]:443\t\n")
    assert e is not None and e.a1 == "inet6:[2a04:4e42::223]:443"


def test_annotate_drops_resolver_connects_and_names_hosts():
    events = [
        ev(1, "dns", "pypi.org", tid=11),
        ev(2, "connect", "unix:/var/run/nscd/socket", tid=11),
        ev(3, "connect", "inet:10.255.255.254:53", tid=11),
        ev(4, "connect", "inet:151.101.0.223:0", tid=11),  # address-sorting probe
        ev(5, "connect", "unspec", tid=11),
        ev(6, "connect", "unix:/run/dbus/system_bus_socket", tid=10),  # other thread: kept
        ev(7, "dnsret", "0", tid=11),
        ev(8, "dnsaddr", "151.101.0.223", tid=11),
        ev(9, "dnsaddr", "2a04:4e42::223", tid=11),
        ev(10, "connect", "inet:151.101.0.223:443", tid=10),  # resolved on 11, used on 10
        ev(11, "connect", "inet6:[2a04:4e42::223]:443", tid=11),
        ev(12, "connect", "inet:1.1.1.1:443", tid=10),  # never looked up
    ]
    out = annotate_network(events)
    assert [e.ts for e in out] == [1, 6, 10, 11, 12]
    assert out[2].a2 == "pypi.org" and out[3].a2 == "pypi.org" and out[4].a2 == ""
    assert [event_token(e) for e in out] == [
        "dns:pkg", "connect:unix:dbus", "connect:https:pkg", "connect:https:pkg",
        "connect:https:public",
    ]  # fmt: skip


def test_annotate_marks_failed_lookups_and_ignores_orphans():
    events = [
        ev(1, "dnsret", "0"),  # lookup started before the session: nothing to pair
        ev(2, "dnsaddr", "9.9.9.9"),
        ev(3, "dns", "nope.invalid"),
        ev(4, "dnsret", "-2"),
        ev(5, "connect", "inet:9.9.9.9:443"),
    ]
    out = annotate_network(events)
    assert [(e.kind, e.a2) for e in out] == [("dns", "fail"), ("connect", "")]


def test_annotate_drops_musl_sorting_probes():
    # a static musl program: no dns event, a sorting probe per returned address, then the connect
    events = [
        ev(1, "connect", "inet6:[2606:4700::6810:1]:65535"),
        ev(2, "connect", "inet:104.18.0.1:65535"),
        ev(3, "connect", "inet:104.18.0.1:443"),
    ]
    out = annotate_network(events)
    assert [event_token(e) for e in out] == ["connect:https:public"]


def test_lost_dnsret_does_not_hide_connects_forever():
    events = [
        ev(1, "dns", "pypi.org"),
        ev(2, "connect", "inet:10.255.255.254:53"),
        ev(2 + LOOKUP_MAX_NS, "connect", "inet:151.101.0.223:443"),
    ]
    assert [e.ts for e in annotate_network(events)] == [1, 2 + LOOKUP_MAX_NS]


def test_load_run_annotates_v2_trace(tmp_path):
    trace = (
        "#ddp-lab-trace v2\n"
        "100\tfork\t900\t900\tpython3\t1000\tpython3\n"
        "110\texec\t1000\t1000\tpython3\t/usr/bin/python3\t\n"
        "120\tdns\t1000\t1000\tpython3\tpypi.org\t\n"
        "121\tconnect\t1000\t1000\tpython3\tinet:10.255.255.254:53\t\n"
        "122\tdnsret\t1000\t1000\tpython3\t0\t\n"
        "122\tdnsaddr\t1000\t1000\tpython3\t151.101.0.223\t\n"
        "130\tconnect\t1000\t1000\tpython3\tinet:151.101.0.223:443\t\n"
        "150\texit\t1000\t1000\tpython3\t\t\n"
    )
    (tmp_path / "trace.tsv").write_text(trace)
    meta = {
        "run_id": "r1", "label": "benign", "category": "install", "workload": "w", "host": "h",
        "root_pid": 1000, "t_start_ns": 105, "t_end_ns": 200,
    }  # fmt: skip
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    s = load_run(str(tmp_path))
    assert [event_token(e) for e in s.events] == [
        "exec:python", "dns:pkg", "connect:https:pkg", "exit:",
    ]  # fmt: skip
