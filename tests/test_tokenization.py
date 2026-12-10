import pytest

from ddplab.agent_trace.schema import Event
from ddplab.agent_trace.tokenization import (
    Vocab,
    dt_bucket,
    event_detail,
    norm_component,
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
