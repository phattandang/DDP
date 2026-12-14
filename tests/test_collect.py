"""Collector helpers: command construction and trace checks (no tracing, runs on any OS)."""

import pytest

from ddplab.agent_trace.collect import (
    MAX_STRLEN,
    bpftrace_command,
    count_truncated,
    parse_meta_pairs,
    wait_for_trace_header,
    workload_command,
)

REL = "6.0.0-test"
BASE = ["sudo", "-n", "env", f"BPFTRACE_MAX_STRLEN={MAX_STRLEN}"]


def _btf(tmp_path):
    p = tmp_path / "vmlinux"
    p.write_text("")
    return str(p)


def _modules(tmp_path, with_kconfig: bool) -> str:
    inc = tmp_path / "modules" / REL / "build" / "include" / "linux"
    inc.mkdir(parents=True)
    if with_kconfig:
        (inc / "kconfig.h").write_text("")
    return str(tmp_path / "modules")


def test_usable_headers_only_raise_strlen(tmp_path):
    cmd = bpftrace_command("t.bt", REL, _modules(tmp_path, True), _btf(tmp_path))
    assert cmd == BASE + ["bpftrace", "t.bt"]


def test_partial_headers_with_btf_force_btf(tmp_path):
    # the WSL2 case: build/ exists but has no kconfig.h
    cmd = bpftrace_command("t.bt", REL, _modules(tmp_path, False), _btf(tmp_path))
    assert cmd == BASE + ["BPFTRACE_KERNEL_SOURCE=", "BPFTRACE_KERNEL_BUILD=", "bpftrace", "t.bt"]


def test_no_btf_keeps_default_header_behaviour(tmp_path):
    cmd = bpftrace_command("t.bt", REL, _modules(tmp_path, False), str(tmp_path / "missing"))
    assert cmd == BASE + ["bpftrace", "t.bt"]


def test_count_truncated_finds_only_cut_fields(tmp_path):
    cut = "/" + "a" * (MAX_STRLEN - 2) + ".."  # bpftrace keeps MAX_STRLEN - 1 chars, adds ".."
    p = tmp_path / "trace.tsv"
    p.write_text(
        "#ddp-lab-trace v1\n"
        f"1\topen\t5\t5\tpy\t{cut}\t\n"
        "2\topen\t5\t5\tpy\t/etc/hosts\t\n"
        "3\topen\t5\t5\tpy\t/tmp/a..\t\n"  # ends with .. but is short: a real name, not cut
    )
    assert count_truncated(str(p)) == 1


def test_workload_runs_as_is_without_as_user():
    assert workload_command(["pytest", "-q"], None, "/tmp/x") == ["pytest", "-q"]


def test_workload_as_other_user_goes_through_sudo_and_env_chdir():
    cmd = workload_command(["claude", "-p", "fix it"], "ddpwork", "/home/ddpwork/work/repoA")
    assert cmd == [
        "sudo", "-n", "-H", "-u", "ddpwork",
        "env", "-C", "/home/ddpwork/work/repoA",
        "claude", "-p", "fix it",
    ]  # fmt: skip


def test_meta_pairs():
    got = parse_meta_pairs(["agent=claude-code", "agent_version=2.1.341 (Claude Code)", "note="])
    assert got == {"agent": "claude-code", "agent_version": "2.1.341 (Claude Code)", "note": ""}
    with pytest.raises(ValueError):
        parse_meta_pairs(["no-equals-sign"])


class _FakeTracer:
    def __init__(self, exited: bool) -> None:
        self.exited = exited

    def poll(self):
        return 1 if self.exited else None


def test_wait_for_trace_header(tmp_path):
    trace = tmp_path / "trace.tsv"
    trace.write_bytes(b"Attaching 9 probes...\n#ddp-lab-trace v2\n")
    assert wait_for_trace_header(trace, _FakeTracer(exited=False), timeout=5) is not None
    trace.write_bytes(b"Attaching 9 probes...\n")  # still attaching
    assert wait_for_trace_header(trace, _FakeTracer(exited=False), timeout=0.3) is None
    assert wait_for_trace_header(trace, _FakeTracer(exited=True), timeout=5) is None
