# Strict cached replay results

The saved `queue_video.MOV` cache contains 2,019 frames over about 67.32 seconds. The replay produced nine queue visits, including seven `SERVED`, two `ABANDONED`, and zero `PASS_THROUGH`. The comparison with the nine labeled visits produced seven service and two abandonment true positives, with zero false positives and false negatives for either outcome. The thresholds, polygons, and identity links were tuned on this clip.

| Visit | Outcome | Final track and aliases | Queue entry (s) | Counter arrival (s) | Service start (s) | Confirmed (s) |
|---|---|---|---:|---:|---:|---:|
| visit_0001 | SERVED | 20 | 4.871 | 9.508 | 9.508 | 11.476 |
| visit_0002 | SERVED | 75, aliases 25 and 55 | 7.206 | 11.509 | 11.509 | 13.478 |
| visit_0003 | SERVED | 197, aliases 32, 80 and 113 | 10.742 | 33.260 | 42.234 | 44.203 |
| visit_0004 | SERVED | 193, aliases 39 and 138 | 12.877 | 26.455 | 28.223 | 30.191 |
| visit_0005 | ABANDONED | 47 | 19.216 | — | — | 34.461 |
| visit_0006 | SERVED | 53 | 25.354 | 35.863 | 35.863 | 37.831 |
| visit_0007 | ABANDONED | 117, alias 97 | 31.259 | — | — | 37.330 |
| visit_0008 | SERVED | 265, alias 217 | 49.741 | 54.711 | 54.711 | 56.680 |
| visit_0009 | SERVED | 263 | 57.000 | 61.050 | 61.050 | 63.018 |

The `Confirmed` column shows service confirmation or the end of the abandonment grace period, according to the outcome. `counter_occupant_by_frame.csv` recorded one staff identity, track 1, and at most one active service occupant per frame. All served rows recorded 2.0016 seconds of qualifying dwell, counting the first observation as one video frame interval.

## Timing and calibration limits

- `counter_arrival_time` records the first qualifying service sample. `service_start` records the start of the dwell that ultimately qualified the visit, and `service_confirmed` records when it reached the threshold. The strict replay accepts samples from a returning visit within the service polygon and front radius even when its speed exceeds the usual threshold. Visit 3 used this rule and its arrival needs particular care during review.
- `service_end` tracks the end of the counter interaction. The active counter lock normally releases on service confirmation. The service polygon covers several standing positions, so holding the lock until full polygon exit can delay later visits when a served customer lingers.
- All `service_start_time` values in `data/ground_truth.csv` are blank. Timing error remains unmeasured, and the outcome comparison describes this tuned clip.

## Reproduce

Use the strict replay and evaluator commands in the README. Preserve the original paired `tracks_cache.json` and `events.csv` when comparing against the table above. In the strict output directory, `counter_occupant_by_frame.csv` reports occupancy and accumulated dwell, while `before_after_by_visit.csv` compares the baseline and replay outcomes against the labels. The workflow also generates arrival, service, and time-based debug images. [Commands](../README.md#replay-and-evaluate)
