# Baseline service bug reproduction and causes

This historical review used baseline annotations, events, and cached tracks from `queue_video.MOV`. The close-ups showed duplicate staff labels, early counter labels, premature served labels, and placeholder durations. Later strict replay results are documented in [RESULTS.md](RESULTS.md).

| Bug | Baseline cause |
|---|---|
| B1, B3, B7 — Customers labeled STAFF and multiple staff shown | The baseline renderer considered any box bottom inside `staff_zone`, and `StaffZoneRegistry.observe` persisted zone-born and long-dwelling IDs. |
| B2, B5 — Next customer labeled AT COUNTER while the desk was occupied | Talking-radius and reach logic made separate ownership decisions. Visit 2’s baseline service timestamp moved from 9.04 to 24.75 seconds between baseline revisions. |
| B4 — Customer marked SERVED while walking away | Close approach could trigger a served event. Tracks 32 and 80 were simultaneously visible near 24 seconds, complicating identity recovery. |
| B6 — Brief service of approximately 0.8 seconds | The reach-slot path could mark service independently of the stopped-dwell rule. The original timing audit lacked a dedicated frame replay for this case. |
| B8 — Inconsistent event fields | Queue exit and service could share a timestamp, and separate finalization paths populated counter and service fields differently. |

The strict replay is implemented in `src/queue_abandonment/fixed_replay.py` and writes isolated `*_fixed` artifacts. The baseline `main.py`/`VisitMachine` assignment path remains available for the original assignment workflow; run the strict replay command in README to get the locked-staff, observed-dwell output described in `docs/RESULTS.md`.
