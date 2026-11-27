import json
from pathlib import Path
import tempfile
import unittest
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from evaluate_final_pair import compare_runs, serving_diagnostics, summarize_run


class PairEvaluationTests(unittest.TestCase):
    def fixture(self, directory, *, seconds=1500, late_ready=False, score=10, empty=False):
        root = Path(directory)
        games = [{"game_id": f"g{i:02d}", "final_score": score,
                  "levels_completed": 1, "state": "gave_up",
                  "final_wallclock_seconds": 3000 if i >= 10 else 1500,
                  "history": [] if empty else [
                      {"action": {"id": "RESET"}, "generated_tokens": 0, "wallclock_seconds": 0},
                      {"action": {"id": "ACTION1"}, "generated_tokens": 50,
                       "wallclock_seconds": 1510 if i >= 10 else 10}]} for i in range(25)]
        (root / "benchmark.json").write_text(json.dumps({"game_runs": games, "game_weights": None}))
        config = {"seconds_per_admitted_game": seconds, "concurrent_game_sessions": 10}
        events = [{"time": 110 if late_ready else 90, "data": "V24_VALIDATION_SERVER_READY"},
                  {"time": 99, "data": "OFFLINE_VALIDATION " + json.dumps(config)},
                  {"time": 100, "data": "Starting benchmark..."}]
        (root / "notebook.log").write_text(json.dumps(events))

    def test_queue_elapsed_is_not_active_elapsed(self):
        with tempfile.TemporaryDirectory() as directory:
            self.fixture(directory)
            run = summarize_run(directory)
            row = run["runs"][12]
            self.assertEqual(row["final_elapsed_including_queue_s"], 3000)
            self.assertIsNone(row["active_elapsed_s"])
            self.assertEqual(row["span_from_first_action_to_end_s"], 1490)
            self.assertEqual(run["mean_recorded_final_score"], 10)

    def test_smoke_and_late_ready_cannot_pass_fairness(self):
        with tempfile.TemporaryDirectory() as c, tempfile.TemporaryDirectory() as t:
            self.fixture(c)
            self.fixture(t, seconds=300, late_ready=True, score=20)
            result = compare_runs(summarize_run(c), summarize_run(t), bootstrap_samples=100)
            self.assertFalse(result["basic_fair_comparison_requirements_met"])
            self.assertEqual(result["paired_mean_score_difference"], 10)
            self.assertEqual(result["improved_families"], 25)

    def test_zero_actions_cannot_pass_fairness(self):
        with tempfile.TemporaryDirectory() as c, tempfile.TemporaryDirectory() as t:
            self.fixture(c)
            self.fixture(t, empty=True)
            result = compare_runs(summarize_run(c), summarize_run(t), bootstrap_samples=100)
            self.assertFalse(result["basic_fair_comparison_requirements_met"])
            self.assertEqual(len(result["candidate"]["zero_action_game_ids"]), 25)

    def test_serving_metrics_and_configuration_are_not_failures(self):
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "serve.log").write_text(
                "server_args={'watchdog_timeout': 1800}\n"
                "Decode batch, #running-req: 10, accept len: 2.70, gen throughput (token/s): 740.50\n"
                "Decode batch, #running-req: 5, accept len: 2.50, gen throughput (token/s): 400.50\n"
            )
            metrics = serving_diagnostics(Path(directory))
            self.assertEqual(metrics["decode_lines"], 2)
            self.assertEqual(metrics["median_tok_s_8plus_running"], 740.50)
            self.assertEqual(sum(metrics["failure_strings"].values()), 0)

    def test_missing_score_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "benchmark.json").write_text(json.dumps({"game_runs": [{"game_id": "a"}]}))
            with self.assertRaisesRegex(ValueError, "finite final_score"):
                summarize_run(directory)


if __name__ == "__main__":
    unittest.main()
