"""Compare visit event output with manually labeled ground truth."""
import argparse
import json
from math import inf, isfinite
from pathlib import Path
from typing import Any
from .config_loader import load_config
from .event_logger import read_csv

SERVED_OUTCOMES = {"SERVED", "CANCELLED_THEN_SERVED"}

def event_track_ids(event: dict[str, Any]) -> set[str]:
    """Include historical tracker IDs so recovered identities can match labels."""
    raw = event.get("previous_track_ids", "[]")
    try:
        prior = json.loads(raw) if isinstance(raw, str) else raw
    except (json.JSONDecodeError, TypeError):
        prior = []
    aliases = {str(item) for item in prior} if isinstance(prior, list) else set()
    return {str(event.get("track_id", "")), *aliases} - {""}

def time_difference(start: Any, event: dict[str, Any]) -> float:
    """Return the entry-time difference, with missing timestamps ranked last."""
    try:
        delta = abs(float(start) - float(event.get("queue_entry_time") or event.get("queue_exit_time")))
    except (TypeError, ValueError):
        return inf
    return delta if isfinite(delta) else inf

def match_track_visits(truth: list[dict[str, Any]], events: list[dict[str, Any]], labelled: list[int]) -> dict[int, dict[str, Any]]:
    """Pair labeled visits one-to-one by track and then by visit ID or entry time."""
    tracks = [event_track_ids(event) for event in events]
    candidates = []
    for truth_index in labelled:
        reference = truth[truth_index]
        visit_id = reference.get("visit_id")
        for event_index, event in enumerate(events):
            if str(reference.get("track_id", "")) in tracks[event_index]:
                same_visit = bool(visit_id) and visit_id == event.get("visit_id")
                start = reference.get("start_time", reference.get("visit_start_time"))
                candidates.append((not same_visit, time_difference(start, event), truth_index, event_index))
    matched = {}
    used_events = set()
    for _, _, truth_index, event_index in sorted(candidates):
        if truth_index not in matched and event_index not in used_events:
            matched[truth_index] = events[event_index]
            used_events.add(event_index)
    return matched

def evaluate(events_path: str, truth_path: str, tolerance: float | None = None, config_path: str = "config/config.yaml") -> dict[str, Any]:
    """Compare manual labels with visit output, supporting legacy and track templates."""
    config = load_config(config_path)
    if tolerance is None:
        tolerance = float(config["evaluation_tolerance_seconds"])
    if not isfinite(tolerance) or tolerance < 0:
        raise ValueError("Evaluation tolerance must be finite and non-negative.")
    events = read_csv(Path(events_path))
    truth = read_csv(Path(truth_path))
    yes = {"true", "1", "yes", "y"}; no = {"false", "0", "no", "n"}
    track_schema = bool(truth and "track_id" in truth[0] and "really_left" in truth[0])
    timing_labels = {i for i, row in enumerate(truth) if row.get("service_start_time")}
    served_metrics = None
    if track_schema:
        actual = [i for i, row in enumerate(truth) if str(row.get("really_left", "")).strip().lower() in yes]
        labelled = [i for i, row in enumerate(truth) if i in timing_labels or any(
            str(row.get(key, "")).strip().lower() in yes | no
            for key in ("really_joined", "really_served", "really_left")
        )]
        matched_visits = match_track_visits(truth, events, labelled)
        predicted = [row for row in events if row.get("event_outcome") == "ABANDONED"]
        matched_truth: set[int] = set(); matched_pred: set[int] = set(); pairs = []
        for pi, prediction in enumerate(predicted):
            candidates = []
            track_ids = event_track_ids(prediction)
            for ti in actual:
                reference = truth[ti]
                if ti in matched_truth or str(reference.get("track_id", "")) not in track_ids:
                    continue
                delta = time_difference(reference.get("start_time"), prediction)
                if delta <= tolerance: candidates.append((delta, ti))
            if candidates:
                delta, ti = min(candidates); matched_truth.add(ti); matched_pred.add(pi); pairs.append((ti, pi, delta))
        false_positive_rows = [predicted[i] for i in range(len(predicted)) if i not in matched_pred]
        false_negative_rows = [truth[i] for i in actual if i not in matched_truth]
        tp = len(pairs); fp = len(false_positive_rows); fn = len(false_negative_rows)
        mismatches = []
        for index in labelled:
            row = truth[index]
            event = matched_visits.get(index)
            expected = {"really_served": (event is not None and event.get("event_outcome") in SERVED_OUTCOMES),
                        "really_left": (event is not None and event.get("event_outcome") == "ABANDONED"),
                        "really_joined": (event is not None and event.get("visit_type", "QUEUE") == "QUEUE")}
            for key, actual_value in expected.items():
                value = str(row.get(key, "")).strip().lower()
                if value in yes | no and (value in yes) != actual_value:
                    mismatches.append({"track_id": row.get("track_id"), "field": key, "labeled": value, "predicted": actual_value})
        served_truth = [i for i, row in enumerate(truth) if str(row.get("really_served", "")).strip().lower() in yes]
        served_tp = sum(matched_visits.get(i, {}).get("event_outcome") in SERVED_OUTCOMES for i in served_truth)
        served_fp = sum(row.get("event_outcome") in SERVED_OUTCOMES for row in events) - served_tp
        served_fn = len(served_truth) - served_tp
        served_metrics = {"true_positives": served_tp, "false_positives": served_fp, "false_negatives": served_fn,
                          "agreement": served_tp / max(1, len(served_truth))}
    else:
        matched_visits = match_track_visits(truth, events, sorted(timing_labels)) if timing_labels else {}
        predicted = [row for row in events if row["event_outcome"] == "ABANDONED"]
        actual = [row for row in truth if str(row.get("ended_in_abandonment", "")).strip().lower() in yes]
        unmatched = set(range(len(predicted))); pairs = []
        for index, reference in enumerate(actual):
            try: start = float(reference["visit_start_time"])
            except (KeyError, ValueError): continue
            candidates = [(abs(float(predicted[i]["queue_entry_time"]) - start), i) for i in unmatched if predicted[i].get("queue_entry_time") not in (None, "")]
            if candidates and min(candidates)[0] <= tolerance:
                error, found = min(candidates); unmatched.remove(found); pairs.append((index, found, error))
        tp = len(pairs); fp = len(unmatched); fn = len(actual) - tp
        false_positive_rows = [predicted[i] for i in unmatched]
        false_negative_rows = [actual[i] for i in range(len(actual)) if i not in {p[0] for p in pairs}]
        mismatches = []
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    service_matches = 0; service_total = 0
    for index, ref in enumerate(truth):
        service_field = "really_served" if track_schema else "service_completed"
        value = str(ref.get(service_field, "")).strip().lower()
        if value not in yes | no: continue
        try: start = float(ref.get("start_time", ref.get("visit_start_time", "")))
        except (TypeError, ValueError): continue
        target = value in yes
        if track_schema:
            matched_event = matched_visits.get(index)
            matches = [matched_event] if matched_event is not None else []
        else:
            matches = [row for row in events if row.get("queue_entry_time") not in (None, "") and abs(float(row["queue_entry_time"]) - start) <= tolerance]
        if matches:
            service_total += 1
            predicted_service = matches[0].get("event_outcome") in SERVED_OUTCOMES if track_schema else str(matches[0]["reached_service"]).lower() == "true"
            service_matches += predicted_service == target
    service_time_errors = []
    service_time_tolerance = float(config["service_time_tolerance_seconds"])
    for index, reference in enumerate(truth):
        raw_target = str(reference.get("service_start_time", "")).strip()
        if not raw_target:
            continue
        try:
            target_time = float(raw_target)
        except (TypeError, ValueError):
            continue
        event = matched_visits.get(index, {})
        if event.get("event_outcome") in SERVED_OUTCOMES:
            try:
                error = abs(float(event.get("served_time")) - target_time)
            except (TypeError, ValueError):
                continue
            if isfinite(error):
                service_time_errors.append(error)
    service_time_summary = {"matched": len(service_time_errors), "mean_absolute_error_seconds":
                            sum(service_time_errors) / len(service_time_errors) if service_time_errors else None,
                            "within_3_seconds": sum(error <= service_time_tolerance for error in service_time_errors),
                            "errors_seconds": service_time_errors}
    mistakes = [{"type": "FALSE_NEGATIVE", "timestamp": row.get("start_time", row.get("visit_start_time")), "person_label": row.get("person_label")} for row in false_negative_rows]
    mistakes += [{"type": "FALSE_POSITIVE", "timestamp": row.get("queue_entry_time"), "visit_id": row.get("visit_id")} for row in false_positive_rows]
    result = {"true_positives": tp, "false_positives": fp, "false_negatives": fn, "precision": precision, "recall": recall,
              "abandonment_agreement": {"true_positives": tp, "false_positives": fp, "false_negatives": fn, "precision": precision, "recall": recall} if track_schema else None,
              "served_agreement": served_metrics, "service_completion_agreement": service_matches / service_total if service_total else None,
              "service_time_error": service_time_summary,
              "mistakes": mistakes, "mismatches": mismatches, "unmatched_open_visits": sum(row["event_outcome"] in {"STILL_IN_QUEUE_AT_END", "PENDING_AT_END"} for row in events)}
    print(f"Abandonment: TP={tp} FP={fp} FN={fn} precision={precision:.3f} recall={recall:.3f}")
    if served_metrics is not None:
        print(f"Served agreement: TP={served_metrics['true_positives']} FP={served_metrics['false_positives']} FN={served_metrics['false_negatives']} agreement={served_metrics['agreement']:.3f}")
    print(f"Service-completion agreement: {result['service_completion_agreement'] if result['service_completion_agreement'] is not None else 'PENDING (no matched labels)'}")
    print(f"Service-time error: matched={service_time_summary['matched']} MAE={service_time_summary['mean_absolute_error_seconds'] if service_time_summary['mean_absolute_error_seconds'] is not None else 'PENDING'} within_3s={service_time_summary['within_3_seconds']}")
    print(f"Open visits not counted as abandoned: {result['unmatched_open_visits']}")
    for mistake in mistakes: print(f"{mistake['type']} at {mistake['timestamp']}: {mistake}")
    for mismatch in mismatches: print(f"MISMATCH: {mismatch}")
    return result

def main() -> None:
    """Read paths and tolerance from the command line."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--events", default="output/events.csv")
    parser.add_argument("--ground-truth", default="data/ground_truth.csv")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--tolerance", type=float, default=None)
    args = parser.parse_args()
    evaluate(args.events, args.ground_truth, args.tolerance, args.config)

if __name__ == "__main__": main()
