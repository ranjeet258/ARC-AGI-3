"""Compare ARC3 public-development runs without conflating them with Kaggle scores.

Usage: python tools/evaluate_final_pair.py CONTROL_DIR CANDIDATE_DIR --output pair.json
Only recorded benchmark final_score values are used; puzzle scores are not reimplemented.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random
import re
import statistics


def number(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (ValueError, TypeError):
        return None


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def notebook_events(root):
    events = []
    for path in sorted(root.glob("*.log")):
        if path.name == "serve.log":
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        try:
            data = json.loads(text)
        except (ValueError, TypeError):
            data = None
        if isinstance(data, list):
            events.extend(x for x in data if isinstance(x, dict) and "data" in x)
        else:
            events.append({"data": text, "time": None})
    return events


def extract_marker(events, marker):
    rows = []
    decoder = json.JSONDecoder()
    for event in events:
        for line in event.get("data", "").splitlines():
            pos = line.find(marker)
            if pos < 0:
                continue
            suffix = line[pos + len(marker):].lstrip(" :")
            try:
                value, _ = decoder.raw_decode(suffix)
            except ValueError:
                continue
            if isinstance(value, dict):
                rows.append(value)
    return rows


def serving_diagnostics(root):
    path = root / "serve.log"
    if not path.exists():
        return {"decode_lines": 0, "failure_strings": {}, "throughput_source": "unavailable"}
    text = path.read_text(encoding="utf-8", errors="replace")
    samples = []
    for line in text.splitlines():
        match = re.search(r"Decode batch, #running-req:\s*(\d+).*?accept len:\s*([\d.]+).*?gen throughput \(token/s\):\s*([\d.]+)", line)
        if match:
            samples.append((int(match[1]), float(match[2]), float(match[3])))
    failure_text = "\n".join(line for line in text.splitlines() if "server_args=" not in line)
    failures = {name: len(re.findall(pattern, failure_text, re.I)) for name, pattern in {
        "out_of_memory": r"CUDA out of memory|torch\.OutOfMemoryError",
        "worker_exit": r"worker.*(?:died|exited unexpectedly)|EngineDeadError",
        "watchdog_timeout": r"watchdog.*(?:timeout|timed out)",
    }.items()}
    busy = [row[2] for row in samples if row[0] >= 8]
    return {
        "decode_lines": len(samples),
        "median_tok_s": statistics.median(row[2] for row in samples) if samples else None,
        "median_tok_s_8plus_running": statistics.median(busy) if busy else None,
        "median_accept_len": statistics.median(row[1] for row in samples) if samples else None,
        "failure_strings": failures, "throughput_source": "serve.log decode lines",
    }


def summarize_run(directory, expected_families=25, expected_seconds=1500):
    root = Path(directory).resolve()
    benchmark = read_json(root / "benchmark.json")
    games = benchmark.get("game_runs", benchmark.get("runs"))
    if isinstance(games, dict):
        games = list(games.values())
    if not isinstance(games, list) or not games:
        raise ValueError(f"{root}: benchmark has no game_runs/runs list")
    events = notebook_events(root)
    configs = extract_marker(events, "OFFLINE_VALIDATION")
    config = configs[-1] if configs else {}
    ready = [number(x.get("time")) for x in events
             if re.search(r"(?:V\d+_VALIDATION_SERVER_READY|FINAL_SERVER_READY)", x.get("data", ""))]
    starts = [number(x.get("time")) for x in events if "Starting benchmark" in x.get("data", "")]
    ready = [x for x in ready if x is not None]
    starts = [x for x in starts if x is not None]
    ready_before = min(ready) <= min(starts) if ready and starts else None
    timings = {str(x.get("game_id")): x for x in extract_marker(events, "FINAL_SESSION_TIMING")
               if x.get("game_id") is not None}
    by_family = defaultdict(list)
    rows = []
    for game in games:
        game_id = str(game.get("game_id", game.get("id", "")))
        if not game_id:
            raise ValueError(f"{root}: game without game_id")
        score = number(game.get("final_score", game.get("score")))
        if score is None:
            raise ValueError(f"{root}: {game_id} has no finite final_score")
        history = game.get("history") or []
        def action_id(item):
            action = item.get("action", {})
            return action.get("id", action.get("name", "")) if isinstance(action, dict) else str(action)
        actions = [h for h in history if action_id(h) != "RESET"]
        first = number(actions[0].get("wallclock_seconds")) if actions else None
        elapsed = number(game.get("final_wallclock_seconds", game.get("elapsed_seconds")))
        tokens = sum(number(h.get("generated_tokens")) or 0 for h in history)
        tokens += number(game.get("final_generated_tokens")) or 0
        timing = timings.get(game_id, {})
        row = {
            "game_id": game_id, "score": score,
            "levels_completed": number(game.get("levels_completed")) or 0,
            "state": str(game.get("state", "unknown")),
            "actions": len(actions), "resets": len(history) - len(actions),
            "generated_tokens": tokens,
            "first_action_elapsed_including_queue_s": first,
            "final_elapsed_including_queue_s": elapsed,
            "span_from_first_action_to_end_s": max(0, elapsed - first) if first is not None and elapsed is not None else None,
            "active_elapsed_s": number(timing.get("active_elapsed_s")),
            "session_budget_s": number(timing.get("budget_s")),
            "solver_note": game.get("solver_note"),
        }
        rows.append(row)
        by_family[game_id].append(row)
    families = {gid: {
        "score": statistics.mean(x["score"] for x in rs),
        "levels_completed": statistics.mean(x["levels_completed"] for x in rs),
        "actions": statistics.mean(x["actions"] for x in rs),
        "passes": len(rs),
    } for gid, rs in sorted(by_family.items())}
    text_parts = []
    transcript_files = sorted((root / "transcripts").glob("*.txt"))
    for path in transcript_files:
        text_parts.append(path.read_text(encoding="utf-8", errors="replace"))
    text = "\n".join(text_parts)
    errors = Counter(re.findall(r"(?:^|\n)([A-Za-z]+Error):", text))
    telemetry = extract_marker([{"data": text}, *events], "FINAL_EXECUTION")
    weighted_score = None
    weights = benchmark.get("game_weights")
    warnings = []
    if weights is None:
        weighted_score = statistics.mean(x["score"] for x in families.values())
    else:
        warnings.append("Non-null game_weights: aggregate intentionally omitted; inspect framework aggregation.")
    if len(families) != expected_families:
        warnings.append(f"Expected {expected_families} families; found {len(families)}.")
    if any(x["passes"] != 1 for x in families.values()):
        warnings.append("Repeated passes detected; family scores are averaged before comparison.")
    configured_seconds = number(config.get("seconds_per_admitted_game"))
    if configured_seconds != expected_seconds:
        warnings.append(f"Active budget config is {configured_seconds}; expected {expected_seconds}.")
    if number(config.get("concurrent_game_sessions")) != 10:
        warnings.append("Ten-session offline admission not verified in run log.")
    if ready_before is not True:
        warnings.append("Server readiness before benchmark start is not verified.")
    zero_actions = [x["game_id"] for x in rows if x["actions"] == 0]
    if zero_actions:
        warnings.append("Zero-action runs exist; inspect queue starvation, failures or legitimate terminal initialization.")
    if len(timings) < len(families):
        warnings.append("Per-family active elapsed is not fully instrumented; benchmark elapsed includes queue time.")
    throughput = read_json(root / "throughput.json") if (root / "throughput.json").exists() else None
    official = read_json(root / "submission_result.json") if (root / "submission_result.json").exists() else None
    return {
        "directory": str(root), "score_kind": "public development; not a Kaggle leaderboard prediction",
        "mean_recorded_final_score": weighted_score,
        "families": families, "runs": rows, "family_count": len(families),
        "levels_completed_total": sum(x["levels_completed"] for x in rows),
        "actions_total": sum(x["actions"] for x in rows),
        "generated_tokens_total": sum(x["generated_tokens"] for x in rows),
        "zero_action_game_ids": zero_actions, "offline_config": config,
        "server_ready_before_benchmark": ready_before,
        "throughput": throughput or serving_diagnostics(root), "serving_diagnostics": serving_diagnostics(root),
        "official_submission_result_if_present": official,
        "transcript_files": len(transcript_files), "python_calls": text.count("[TOOL CALL: python]"),
        "exception_strings": dict(sorted(errors.items())),
        "namespace_failure_strings": {name: len(re.findall(r"NameError: name [\\\'\\\"]" + name + r"[\\\'\\\"] is not defined", text)) for name in ("globals", "locals", "vars", "dir")},
        "execution_telemetry_records": telemetry,
        "warnings": warnings,
    }


def compare_runs(control, candidate, bootstrap_samples=5000):
    common = sorted(set(control["families"]) & set(candidate["families"]))
    if not common:
        raise ValueError("No shared game families to compare")
    paired = [{"game_id": gid,
               "control_score": control["families"][gid]["score"],
               "candidate_score": candidate["families"][gid]["score"],
               "score_difference": candidate["families"][gid]["score"] - control["families"][gid]["score"],
               "level_difference": candidate["families"][gid]["levels_completed"] - control["families"][gid]["levels_completed"]}
              for gid in common]
    diffs = [x["score_difference"] for x in paired]
    rng = random.Random(20261101)
    samples = sorted(statistics.mean(rng.choices(diffs, k=len(diffs))) for _ in range(bootstrap_samples))
    interval = [samples[int(.025 * len(samples))], samples[min(len(samples)-1, int(.975 * len(samples)))]]
    comparable = (set(control["families"]) == set(candidate["families"]) and all(
        arm["server_ready_before_benchmark"] is True
        and number(arm["offline_config"].get("seconds_per_admitted_game")) == 1500
        and number(arm["offline_config"].get("concurrent_game_sessions")) == 10
        and arm["family_count"] == 25 and not arm["zero_action_game_ids"]
        for arm in (control, candidate)))
    return {
        "control": control, "candidate": candidate, "paired_family_results": paired,
        "shared_family_count": len(common), "paired_mean_score_difference": statistics.mean(diffs),
        "improved_families": sum(x > 1e-9 for x in diffs),
        "worsened_families": sum(x < -1e-9 for x in diffs),
        "tied_families": sum(abs(x) <= 1e-9 for x in diffs),
        "family_bootstrap_95pct_interval": interval,
        "basic_fair_comparison_requirements_met": comparable,
        "interpretation": "One draw per arm is a screening experiment. Bootstrap resamples families, not stochastic reruns; it cannot establish hidden-test improvement. Review source/config equality, actual execution telemetry, timing warnings and serving failures before promotion.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control")
    parser.add_argument("candidate")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = compare_runs(summarize_run(args.control), summarize_run(args.candidate))
    Path(args.output).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({key: result[key] for key in (
        "shared_family_count", "paired_mean_score_difference", "improved_families",
        "worsened_families", "family_bootstrap_95pct_interval", "basic_fair_comparison_requirements_met")}, indent=2))
    print("Full evidence:", str(Path(args.output).resolve()))


if __name__ == "__main__":
    main()
