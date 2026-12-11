"""bpftrace command construction (no tracing, runs on any OS)."""

from ddplab.agent_trace.collect import bpftrace_command, workload_command

REL = "6.0.0-test"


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


def test_usable_headers_leave_bpftrace_alone(tmp_path):
    cmd = bpftrace_command("t.bt", REL, _modules(tmp_path, True), _btf(tmp_path))
    assert cmd == ["sudo", "-n", "bpftrace", "t.bt"]


def test_partial_headers_with_btf_force_btf(tmp_path):
    # the WSL2 case: build/ exists but has no kconfig.h
    cmd = bpftrace_command("t.bt", REL, _modules(tmp_path, False), _btf(tmp_path))
    assert cmd == [
        "sudo", "-n", "env", "BPFTRACE_KERNEL_SOURCE=", "BPFTRACE_KERNEL_BUILD=", "bpftrace", "t.bt",
    ]  # fmt: skip


def test_workload_runs_as_is_without_as_user():
    assert workload_command(["pytest", "-q"], None, "/tmp/x") == ["pytest", "-q"]


def test_workload_as_other_user_goes_through_sudo_and_env_chdir():
    cmd = workload_command(["claude", "-p", "fix it"], "ddpwork", "/home/ddpwork/work/repoA")
    assert cmd == [
        "sudo", "-n", "-H", "-u", "ddpwork",
        "env", "-C", "/home/ddpwork/work/repoA",
        "claude", "-p", "fix it",
    ]  # fmt: skip


def test_no_btf_keeps_default_behaviour(tmp_path):
    cmd = bpftrace_command("t.bt", REL, _modules(tmp_path, False), str(tmp_path / "missing"))
    assert cmd == ["sudo", "-n", "bpftrace", "t.bt"]
