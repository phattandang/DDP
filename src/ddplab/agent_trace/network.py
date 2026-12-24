"""Network destinations: clean up connect and dns events and give them coarse classes (no torch).

Trace v2 (scripts/ebpf/trace.bt) records each connect's destination and every glibc getaddrinfo
call: a dns line when the lookup starts, a dnsret line when it returns and dnsaddr lines with the
addresses it returned. annotate_network turns that into what a model should see:

- connects made *inside* getaddrinfo are dropped. glibc connects to nscd, to the nameserver and
  (for address sorting) to every returned address, so their number depends on the CDN's answer,
  not on what the program does. The dns event stands for the whole lookup.
- every other connect to an address that a lookup in the session returned gets that host name
  in a2, so tokens can say "https to a package registry" instead of a raw IP.
- dnsret and dnsaddr are consumed; a failed lookup's dns event gets a2 = "fail".
- connects to port 65535 are dropped too. Statically linked musl programs (Codex CLI, for one)
  resolve without glibc, so there is no dns event to bracket the lookup, and musl's getaddrinfo
  sorts its answer by connecting a UDP socket to every returned address on that port. These are
  the same CDN-dependent probes as glibc's; no v1 trace connects to 65535 for any other reason.
  Such programs' real connects keep only an IP class, so their LLM traffic is not "llm".

Raw host names and addresses are private (they show what a machine talks to); tokens keep only
the coarse classes below. The "llm" class names LLM vendors, which only agents contact in the
current data: like the agent's own process names, it is a shortcut to mask or ablate in P2.
"""

from __future__ import annotations

import ipaddress
from dataclasses import replace

from ddplab.agent_trace.schema import Event

# A lookup whose dnsret was lost (event loss, process killed mid-lookup) must not hide the
# thread's connects forever. glibc's default resolver gives up well within this.
LOOKUP_MAX_NS = 60 * 10**9
# Port of musl getaddrinfo's address-sorting probes (see the module docstring).
MUSL_SORT_PORT = 65535

_HOST_SUFFIXES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("llm", (
        "anthropic.com", "claude.ai", "openai.com", "chatgpt.com", "openai.azure.com",
        "generativelanguage.googleapis.com", "aiplatform.googleapis.com", "openrouter.ai",
        "mistral.ai", "deepseek.com", "groq.com", "together.xyz", "x.ai", "cohere.com",
        "cohere.ai", "opencode.ai",
    )),
    ("pkg", (
        "pypi.org", "pythonhosted.org", "npmjs.org", "npmjs.com", "yarnpkg.com", "crates.io",
        "proxy.golang.org", "sum.golang.org", "ubuntu.com", "debian.org", "anaconda.org",
        "anaconda.com", "pytorch.org", "rubygems.org", "maven.org", "nodejs.org",
    )),
    ("vcs", ("github.com", "githubusercontent.com", "gitlab.com", "bitbucket.org")),
    ("telemetry", ("sentry.io", "datadoghq.com", "statsig.com", "segment.io", "honeycomb.io")),
)  # fmt: skip
_LOCAL_SUFFIXES = (".local", ".localdomain", ".internal", ".lan", ".home.arpa")
_PORTS = {53: "dns", 80: "http", 443: "https", 22: "ssh", 853: "dot"}


def parse_dest(dest: str) -> tuple[str, str, int | None]:
    """(family, address or path, port) of a trace v2 connect destination.

    family is inet, inet6, unix, unspec, other, or unknown for v1 traces (a file descriptor).
    """
    if dest.startswith("inet:"):
        addr, _, port = dest[5:].rpartition(":")
        return "inet", addr, int(port) if port.isdigit() else None
    if dest.startswith("inet6:["):
        addr, _, rest = dest[7:].partition("]")
        port = rest.lstrip(":")
        return "inet6", addr, int(port) if port.isdigit() else None
    if dest.startswith("unix:"):
        return "unix", dest[5:], None
    if dest == "unspec":
        return "unspec", "", None
    if dest.startswith("fam:"):
        return "other", "", None
    return "unknown", "", None


def ip_class(addr: str) -> str:
    try:
        ip = ipaddress.ip_address(addr)
    except ValueError:
        return "other"
    if ip.is_loopback:
        return "loopback"
    if ip.is_unspecified:
        return "unspecified"
    return "public" if ip.is_global else "private"


def host_class(host: str) -> str:
    """Coarse class of a host name: llm, pkg, vcs, telemetry, local, an IP class, or other."""
    h = host.strip().rstrip(".").lower()
    if not h:
        return "empty"
    try:
        ipaddress.ip_address(h)
        return "ip_" + ip_class(h)
    except ValueError:
        pass
    if h == "localhost" or "." not in h or h.endswith(_LOCAL_SUFFIXES):
        return "local"
    if h.startswith("bedrock") and h.endswith(".amazonaws.com"):
        return "llm"
    for cls, suffixes in _HOST_SUFFIXES:
        if any(h == s or h.endswith("." + s) for s in suffixes):
            return cls
    return "other"


def port_class(port: int | None) -> str:
    if port is None:
        return "noport"
    if port in _PORTS:
        return _PORTS[port]
    if port == 0:
        return "port0"
    return "lowport" if port < 1024 else "highport"


def unix_class(path: str) -> str:
    """Class of a unix socket path: the service directory under /run, or abstract, dev, home."""
    if not path:
        return "abstract"  # abstract sockets start with a NUL byte, which prints as nothing
    p = path[4:] if path.startswith("/var/") else path
    parts = [x for x in p.split("/") if x]
    if p.startswith(("/run/", "/tmp/")) and len(parts) >= 2:
        return parts[1].lower()[:20]
    if p.startswith("/dev/"):
        return "dev"
    if p.startswith(("/home/", "/root")):
        return "home"
    return "other"


def connect_detail(dest: str, host: str = "") -> str:
    """Token detail of a connect: port class and host (or address) class, or a unix class."""
    family, addr, port = parse_dest(dest)
    if family in ("inet", "inet6"):
        where = host_class(host) if host else ip_class(addr)
        return f"{port_class(port)}:{where}"
    if family == "unix":
        return "unix:" + unix_class(addr)
    if family in ("unspec", "other"):
        return family
    return ""  # v1 trace: no destination recorded


def annotate_network(events: list[Event]) -> list[Event]:
    """Drop getaddrinfo's own connects, name connect hosts, consume dnsret and dnsaddr.

    Lookups are paired per thread: getaddrinfo blocks the calling thread, so everything between
    a thread's dns and dnsret events happened inside the lookup. Address-to-host pairs are shared
    across the session, because one thread often resolves and another connects (node resolves
    on a libuv worker and connects on the main thread).
    """
    out: list[Event] = []
    open_lookup: dict[int, tuple[int, int]] = {}  # tid -> (index of its dns event in out, ts)
    finished_host: dict[int, str] = {}  # tid -> host of the lookup that just returned
    ip_host: dict[str, str] = {}
    for e in events:
        if e.kind == "dns":
            open_lookup[e.tid] = (len(out), e.ts)
            finished_host.pop(e.tid, None)
            out.append(e)
        elif e.kind == "dnsret":
            start = open_lookup.pop(e.tid, None)
            if start is None:
                finished_host.pop(e.tid, None)  # lookup began before the session
                continue
            dns = out[start[0]]
            finished_host[e.tid] = dns.a1
            if e.a1.strip() not in ("0", ""):
                out[start[0]] = replace(dns, a2="fail")
        elif e.kind == "dnsaddr":
            host = finished_host.get(e.tid)
            if host and e.a1:
                ip_host[e.a1] = host
        elif e.kind == "connect":
            start = open_lookup.get(e.tid)
            if start is not None and e.ts - start[1] <= LOOKUP_MAX_NS:
                continue
            family, addr, port = parse_dest(e.a1)
            if family in ("inet", "inet6") and port == MUSL_SORT_PORT:
                continue
            host = ip_host.get(addr) if family in ("inet", "inet6") else None
            out.append(replace(e, a2=host) if host else e)
        else:
            out.append(e)
    return out
