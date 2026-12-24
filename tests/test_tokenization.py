import pytest

from ddplab.agent_trace.schema import Event
from ddplab.agent_trace.tokenization import (
    Vocab,
    comm_token,
    dt_bucket,
    event_detail,
    norm_component,
    norm_index,
    path_class,
    session_streams,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("A3F9C2E1B7D4", "*"),
        ("123e4567-e89b-12d3-a456-426614174000", "*"),
        ("tmpab12cd9", "tmp*"),
        ("src", "src"),
    ],
)
def test_norm_component(raw, expected):
    assert norm_component(raw) == expected


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("/proc/1/stat", "proc"),
        ("/etc/passwd", "etc"),
        ("/usr/lib/x.so", "sysfiles"),
        ("/tmp/x", "tmp"),
        ("/home/phat/.cache/pip/x", "home_dot:.cache"),
        ("/home/phat/proj/a.py", "home_work:py"),
        ("relative/notes.md", "rel:md"),
        ("", "empty"),
        ("/var/log/syslog", "other"),
    ],
)
def test_path_class(path, expected):
    assert path_class(path) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("bun pool 7", "bun pool #"),  # numbered worker threads (v1 traces)
        ("ioq-3", "ioq-#"),
        (".claude.json.tmp.884.5a7e", ".claude.json.tmp.#"),  # temp file: pid + random part
        ("node-v8worker", "node-v8worker"),
        ("md5sum", "md5sum"),  # digits without a separator are part of the name
        ("python3", "python3"),
        ("base64", "base64"),
    ],
)
def test_norm_index(raw, expected):
    assert norm_index(raw) == expected


def test_pid_and_index_names_share_a_token():
    tmp = [path_class(f"/home/u/.claude.json.tmp.{p}") for p in ("103.1a2", "88412.9fe0c3dd")]
    assert tmp == ["home_dot:.claude.json.tmp.#"] * 2
    threads = [comm_token(Event(1, "open", 1, 1, f"Bun Pool {i}", "/x")) for i in (0, 11)]
    assert threads == ["bun pool #"] * 2
    assert event_detail(Event(1, "fork", 1, 2, "x", "", "ioq-6")) == "ioq-#"


def test_exec_names_drop_versions():
    assert event_detail(Event(1, "exec", 1, 1, "x", "/usr/bin/python3.11")) == "python"
    assert event_detail(Event(1, "exec", 1, 1, "x", "/usr/bin/gcc-12")) == "gcc"


def test_dt_bucket_monotone_and_bounded():
    assert dt_bucket(0) == 0 and dt_bucket(1000) == 0
    assert dt_bucket(1001) == 1
    assert dt_bucket(2000) == 2
    assert dt_bucket(1_000_000) == 10
    assert dt_bucket(10**15) == 23
    vals = [dt_bucket(10**k) for k in range(2, 13)]
    assert vals == sorted(vals)


def test_session_streams_are_aligned():
    events = [
        Event(1000, "exec", 1, 1, "bash", "/usr/bin/bash"),
        Event(2_000_000, "open", 1, 1, "bash", "/etc/hosts"),
    ]
    toks, comms, dts = session_streams(events)
    assert toks == ["exec:bash", "open:etc"]
    assert comms == ["bash", "bash"]
    assert dts[0] == 0 and dts[1] > 0


def test_vocab_min_freq_unk_and_roundtrip():
    v = Vocab.build([["a", "b", "a"], ["a", "c"]], min_freq=2)
    assert v.itos == ["<pad>", "<unk>", "a"]
    assert v.encode(["a", "b"]) == [2, Vocab.UNK]
    assert Vocab.from_json(v.to_json()).itos == v.itos


def _agent_events():
    return [
        Event(1, "exec", 10, 10, "claude", "/home/u/.local/bin/claude"),
        Event(2, "open", 10, 11, "Bun Pool 3", "/home/u/.claude.json"),
        Event(3, "fork", 10, 12, "HTTP Client", "21", "HTTP Client"),
        Event(4, "exec", 21, 21, "exe", "/proc/self/exe"),
        Event(5, "open", 10, 10, "claude", "/home/u/.claude.json.tmp.884.5a7e"),
        Event(6, "exec", 30, 30, "git", "/usr/bin/git"),
    ]


def test_identity_mask_renames_the_agent_to_node_names():
    toks, comms, _ = session_streams(_agent_events(), mask="identity")
    assert toks == [
        "exec:node", "open:home_dot:.config", "fork:", "exec:node", "open:home_dot:.config",
        "exec:git",  # other programs keep their names
    ]  # fmt: skip
    assert comms == ["node", "libuv-worker", "node-mainthread", "node", "node", "git"]


def test_no_mask_keeps_the_agent_names():
    toks, comms, _ = session_streams(_agent_events())
    assert toks[:3] == ["exec:claude", "open:home_dot:.claude.json", "fork:http client"]
    assert comms[:3] == ["claude", "bun pool #", "http client"]


def test_launch_mask_drops_login_startup_and_env():
    events = [
        Event(1, "open", 5, 5, "bash", "/home/u/.bash_profile"),
        Event(2, "open", 5, 5, "bash", "/etc/profile.d/01-locale-fix.sh"),
        Event(3, "open", 5, 5, "bash", "/home/u/.bashrc"),
        Event(4, "fork", 5, 5, "bash", "11", "bash"),
        Event(5, "exec", 11, 11, "locale-check", "/usr/bin/locale-check"),
        Event(6, "open", 11, 11, "locale-check", "/usr/lib/locale/locale-archive"),
        Event(7, "exit", 11, 11, "locale-check"),
        Event(8, "exec", 12, 12, "env", "/usr/bin/env"),
        Event(9, "open", 12, 12, "env", "/etc/ld.so.cache"),
        Event(10, "exec", 12, 12, "sort", "/usr/bin/sort"),
        Event(11, "open", 12, 12, "sort", "/home/u/data.txt"),
        Event(12, "open", 5, 5, "bash", "/home/u/proj/.profile"),  # not in home: kept
    ]
    toks, comms, dts = session_streams(events, mask="launch")
    assert toks == [
        "open:home_dot:.bashrc", "fork:", "exec:sort", "open:home_work:txt", "open:home_work:otherext",
    ]  # fmt: skip
    assert len(comms) == len(dts) == len(toks)
    assert "locale-check" not in comms and "env" not in comms


def _claude_like():
    return [
        Event(1, "exec", 10, 10, "claude", "/home/u/.local/bin/claude"),
        Event(2, "dns", 10, 11, "bun dns 1", "api.anthropic.com"),
        Event(3, "connect", 10, 12, "http client", "inet:160.79.104.10:443", "api.anthropic.com"),
        Event(4, "open", 10, 10, "claude", "/home/u/.claude.json"),
        Event(5, "open", 10, 10, "claude", "/home/u"),
        Event(6, "open", 10, 10, "claude", "/var/ssl/certs"),
        Event(7, "open", 10, 10, "claude", "/home/u/work/repo/main.py"),
    ]


def _codex_like():
    return [
        Event(1, "exec", 20, 20, "codex", "/home/u/.npm/lib/node_modules/@openai/codex/bin/codex"),
        Event(2, "connect", 20, 21, "tokio-rt-worker", "inet:104.18.32.47:443"),
        Event(3, "open", 20, 20, "codex", "/home/u/.codex/config.toml"),
        Event(4, "open", 20, 22, "codex-main", "/home/u/.cache/codex/x"),
        Event(5, "exec", 30, 30, "codex-code-mode", "/home/u/.npm/bin/codex-code-mode-host"),
        Event(6, "open", 20, 20, "codex", "/home/u/work/repo/main.py"),
    ]


def test_neutral_mask_hides_both_agents_vendor_and_program():
    toks, comms, dts = session_streams(_claude_like(), mask="neutral")
    assert toks == [
        "exec:node", "connect:https:public", "open:home_other", "open:home_other",
        "open:sysfiles", "open:home_work:py",
    ]  # fmt: skip
    assert comms == ["node", "node-mainthread", "node", "node", "node", "node"]
    assert len(dts) == len(toks)
    toks, comms, _ = session_streams(_codex_like(), mask="neutral")
    assert toks == [
        "exec:node", "connect:https:public", "open:home_other", "open:home_other", "exec:node",
        "open:home_work:py",
    ]  # fmt: skip
    assert comms == ["node", "libuv-worker", "node", "node-mainthread", "node", "node"]


def test_neutral_mask_hides_opencode():
    events = [
        Event(1, "exec", 10, 10, "opencode", "/usr/local/bin/opencode"),
        Event(2, "open", 10, 11, "Bun Pool 2", "/home/u/.local/share/opencode/opencode.db"),
        Event(3, "connect", 10, 12, "HTTP Client", "inet:104.18.1.1:443", "opencode.ai"),
        Event(4, "open", 10, 10, "opencode", "/etc/opencode/opencode.json"),
    ]
    toks, comms, _ = session_streams(events, mask="neutral")
    assert toks == ["exec:node", "open:home_other", "connect:https:public", "open:etc"]
    assert comms == ["node", "libuv-worker", "node-mainthread", "node"]


def test_identity_and_launch_keep_codex_names_and_vendor_classes():
    # The logged held-out test (2026-12-14) used these tokens; neutral must not change them.
    toks, comms, _ = session_streams(_codex_like(), mask="launch")
    assert toks[:3] == ["exec:codex", "connect:https:public", "open:home_dot:.codex"]
    assert comms[:2] == ["codex", "tokio-rt-worker"]
    toks, _, _ = session_streams(_claude_like(), mask="launch")
    assert toks[1:3] == ["dns:llm", "connect:https:llm"]


def test_neutral_drops_platform_probes_and_what_they_start():
    events = [
        Event(1, "fork", 20, 20, "codex", "30", "codex"),
        Event(2, "exec", 30, 30, "getconf", "/usr/bin/getconf"),
        Event(3, "open", 30, 30, "getconf", "/etc/ld.so.cache"),
        Event(4, "exit", 30, 30, "getconf"),
        Event(5, "fork", 20, 20, "codex", "31", "codex"),
        Event(6, "exec", 31, 31, "lsb_release", "/usr/bin/lsb_release"),
        Event(7, "fork", 31, 31, "lsb_release", "32", "lsb_release"),
        Event(8, "exec", 32, 32, "sed", "/usr/bin/sed"),
        Event(9, "open", 32, 32, "sed", "/etc/lsb-release"),
        Event(10, "exit", 32, 32, "sed"),
        Event(11, "exit", 31, 31, "lsb_release"),
        Event(12, "fork", 20, 20, "codex", "33", "codex"),
        Event(13, "exec", 33, 33, "sed", "/usr/bin/sed"),  # a sed the agent runs for its task
        Event(14, "open", 33, 33, "sed", "/home/u/work/repo/a.py"),
    ]
    toks, comms, _ = session_streams(events, mask="neutral")
    assert toks == ["fork:", "fork:", "fork:", "exec:sed", "open:home_work:py"]
    assert comms == ["node", "node", "node", "sed", "sed"]
    assert session_streams(events, mask="launch")[0].count("exec:sed") == 2


def test_unknown_mask_raises():
    with pytest.raises(ValueError, match="unknown mask"):
        session_streams(_agent_events(), mask="everything")
