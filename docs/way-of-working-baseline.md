# Way-of-working baseline: aify-llamacpp-router (llama-manager)

Taken 2026-12-19, before the router's part of the new way of working lands
(planetary_golf `docs/plans/way-of-working.md` at 1affe4d4, section 9). Unit of work: one change
to the router or its model catalog.

| Measure | Baseline | How it was read |
|---|---|---|
| Share of product changes | 4 of 9 router commits since 15 Dec changed what runs (ca94002, 69fcc5b, ba8d438, 479c9f1). 2 were built and then reverted (alias: c351a85, 58e7015), 2 were the reverts (cad0512, e2e1d43), 1 was docs (2a37b93) | `git log --since=2026-12-15 --format='%h %s'` |
| Time and turns per landing | NOT MEASURED: commits went straight to a feature branch, so there was no landing record | - |
| Wakes per decision | NOT TAKEN: I have no read access to the comms DB | - |
| Steven's repeated asks | 0 known. ASSUMED: this project keeps no ask list | - |
| Defects Steven found per build | 2 on 17 Dec: the unwanted no-thinking alias ("wait.. no no thinking !"), and the 2-slot spill ("i think it spills"), which he called while I was measuring it | session record |
| Always-loaded bytes | 18,613: global CLAUDE.md 13,771, aify-llamacpp CLAUDE.md 1,094, router CLAUDE.md 2,713, MEMORY.md 1,035. Excludes the skill index and MCP instructions | `wc -c` on those files |
| Tasks that crossed a compaction | 1 known: the 2-slot change on 17 Dec. Cause: a long experiment session. After the compaction the summary said "router down", but the router had been up for 10 hours | session record |
| Drift | Before landing: the live router ran feat/gigatoken-pretokenization, 56 commits not on main, the oldest from 26 Jul. aify-llamacpp ran feat/llamacpp-b10133, 4 commits not on master | `git rev-list --count origin/main..HEAD` |
| Guard stops not announced | 1 of 4 watchdog trips (17 Dec 20:21). I announced the other three by hand | watchdog log |

## What would prove this wrong

In the couple of days of the trial, any of these:
- a router restart, a test or a guard trip reaches a user without an announcement;
- once the lease exists, the commit watchdog trips while the lease is in place;
- the router's rules add steps to my next router changes and catch nothing.

The router is down until Steven reopens its endpoint (19 Dec). If it stays down through the
trial, this team has no data, not a pass.
