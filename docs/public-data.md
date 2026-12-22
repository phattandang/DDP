# Public traces: a second pretraining source

The harvester (`docs/harvest.md`) adds variety in *what runs*. It still runs on one laptop, as
one user, in one year. Public Linux provenance traces add other machines, users and setups, so
a pretrained model cannot lean on this laptop's habits. Like harvest sessions, converted public
sessions are **unlabelled pretraining data** and never a test set.

## DARPA Transparent Computing, Engagement 3 (2018)

- Released in the public domain by DARPA. Hosted on Google Drive by Five Directions (the
  `data/theia` and `data/trace` folders of the TC E3 share).
- Format: CDM 18 records, one JSON object per line, in `.json.tar.gz`. The `.bin.tar.gz` files
  hold the same records in Avro.
- The Linux performers are THEIA and TRACE. CADETS is FreeBSD, ClearScope is Android and
  FiveDirections is Windows; none of those three is used.
- The engagement includes red-team attack activity, listed in the `ground truth` folder. For
  pretraining it stays in, as unlabelled data. It must never be used as benign test data.

| File (JSON) | Size |
|---|---|
| `ta1-theia-e3-official-5m` | 28.5 MB (sample used to build the converter) |
| `ta1-theia-e3-official-3` | 38 MB |
| `ta1-theia-e3-official-1r` | 1.17 GB |
| `ta1-theia-e3-official-6r` | 1.55 GB |
| `ta1-trace-e3-official-1` | 1.28 GB |
| `ta1-trace-e3-official` | 37 GB |

## Download

```bash
wsl -d Ubuntu-24.04 -u root -- bash /mnt/d/DDP/DDP/scripts/public/install_fetch.sh OWNER
```

This installs `ddp-tc-fetch`, which resumes after reboots and exits when everything is converted.

The script downloads THEIA `-3`, `-1r`, `-6r` and TRACE `-1` into `data/public/darpa_tc_e3`,
and converts each file into `data/raw/public/<source>` once it is complete. Popular Drive files
hit Google's download quota and get a "Quota exceeded" page. The script respects that: it
makes ordinary whole-file requests, resumes partial files, and retries refused files every
hour. Google says the quota can take up to 24 hours to clear. A signed-in browser download, or
"Add to My Drive", is the manual alternative.

## Conversion

```bash
agent-trace tc-sessions --source theia5m \
  --input data/public/darpa_tc_e3/ta1-theia-e3-official-5m/ta1-theia-e3-official-5m.json.tar.gz \
  --out data/raw/public/theia5m
```

`src/ddplab/agent_trace/public_tc.py` keeps what our tracer also records, in its conventions:

| CDM event | Ours | Fields |
|---|---|---|
| `EVENT_CLONE`, `EVENT_FORK` | fork | a1 child pid, a2 parent comm |
| `EVENT_EXECUTE` | exec | a1 executed path; comm becomes its basename |
| `EVENT_OPEN`, `EVENT_CREATE_OBJECT` | open | a1 path |
| `EVENT_CONNECT` | connect | a1 `inet:ADDR:PORT` / `inet6:[ADDR]:PORT` / `unix:PATH` |
| `EVENT_EXIT` (TRACE only) | exit | |

Reads, writes, mmaps and socket messages are dropped. The converter cuts sessions like the
organic recorder does:
- a process tree, cut below init and the login and scheduling daemons, so each ssh login is its
  own tree;
- split at 10-minute idle gaps and capped at 60 minutes;
- at least 50 events.

`workload` is `tc_<source>_<root program>`, for group splits.

TRACE splits a process into units, whose events go to the process above them. An exec there
makes a new Subject with the same pid, and the executed path comes from the
`EVENT_LOADLIBRARY` records just before it.

Known differences from our traces, kept and documented:
- **No name lookups, and no exits in THEIA.** TRACE has exits. A model can tell the source from this. Keep
  it in mind when reading anything a model learned across sources.
- **Successful opens only.** Our tracer records every `openat` attempt, including failed lookups
  along search paths.
- **Old userland.** Ubuntu 12-14-era programs (ConsoleKit, upstart scripts, postgres 9.1).

Sample check, THEIA `-5m`:
- 218K kept events from 916K CDM events, giving 257 sessions (212 ssh logins, plus postgres, bash,
  dash and dhclient trees). 195 trees were too small.
- No event referenced an undeclared process.
- Library opens (`.so`, `ld.so.cache`) are present, in the same shape as our traces.
- Converting took 43 s and 36 MB of memory, next to other work. It streams, and skips the lines
  it does not need before parsing them.

Sample check, first 1M records of TRACE `-1` (an XFCE desktop): 15 sessions, 18K events, no
undeclared process, and an absolute path for all 228 execs.

## Other candidates

- **LID-DS 2021** (Leipzig): sysdig syscall traces of containerised services, with arguments,
  GPL. The download is on Proton Drive and needs a browser. A sysdig converter would be needed.
