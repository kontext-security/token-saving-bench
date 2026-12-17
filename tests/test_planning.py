import copy
from pathlib import Path
import tempfile
import unittest

from efficiency_bench.planning import (
    ConfigurationError, SOURCES, build_plan, load_json, validate_configuration,
)


ROOT = Path(__file__).resolve().parents[1]


class PlanningTests(unittest.TestCase):
    def setUp(self):
        self.config = load_json(ROOT / "configs/profiles.json")
        self.suite = load_json(ROOT / "suites/selection.json")
        # Planner tests use a deliberately empty fixture, independently of the
        # reviewed production selection.
        self.suite['tasks'] = []
        self.suite['sessions'] = []
        self.suite['status'] = 'draft'

    def populate(self, profile):
        settings = self.config["profiles"][profile]
        for source in SOURCES:
            for index in range(settings["target_tasks_per_source"]):
                self.suite["tasks"].append({
                    "id": source + "-" + str(index), "source": source,
                    "repository": "fixture/repo" if source == "swe-atlas" else None,
                    "upstream_id": "upstream-" + str(index), "duration_band": "medium",
                    "tags": ["test-log"], "profiles": [profile], "reason": "Test fixture",
                })
        for index in range(settings["target_sessions"]):
            ticket_ids = []
            for ticket in range(5):
                local_id = "session-" + str(index) + "-ticket-" + str(ticket)
                ticket_ids.append(local_id)
                self.suite["tasks"].append({
                    "id": local_id, "source": "swe-atlas", "upstream_id": local_id,
                    "repository": "fixture/repo",
                    "duration_band": "long", "tags": ["source-read"], "profiles": [],
                    "reason": "Session-only test fixture",
                })
            self.suite["sessions"].append({
                "id": "session-" + str(index), "source": "swe-atlas", "repository": "fixture/repo",
                "ticket_ids": ticket_ids, "profiles": [profile],
            })
        for source in self.suite["sources"].values():
            source["revision"] = "a" * 40
        self.suite["status"] = "frozen"

    def test_empty_selection_is_provisional_and_never_invents_trials(self):
        plan = build_plan(self.config, self.suite, "iterate", ["model"], ["candidate"])
        self.assertFalse(plan["selection_complete"])
        self.assertFalse(plan["planner_checks_pass"])
        self.assertTrue(plan["live_runner_available"])
        self.assertEqual(plan["trials"], [])
        self.assertEqual(plan["trial_count"], 28)
        self.assertEqual(plan["ticket_attempt_count"], 44)

    def test_sessions_are_not_counted_as_single_ticket_attempts(self):
        self.populate("confirm")
        plan = build_plan(self.config, self.suite, "confirm", ["model"], ["candidate"])
        self.assertEqual(plan["trial_count"], 140)
        self.assertEqual(plan["ticket_attempt_count"], 220)
        self.assertEqual(plan["matrix_agent_and_method_ceiling_usd"], 110)
        self.assertEqual(plan["grading_ceiling_usd"], 11)
        self.assertEqual(plan["infrastructure_ceiling_usd"], 4)
        self.assertEqual(plan["full_matrix_ceiling_usd"], 125)
        self.assertEqual(len(plan["trials"]), 140)
        self.assertTrue(plan["planner_checks_pass"])

    def test_additional_models_can_exceed_budget_without_dropping_repetitions(self):
        plan = build_plan(self.config, self.suite, "confirm", ["model-a", "model-b"], ["candidate"])
        self.assertFalse(plan["full_matrix_fits_cost_ceiling"])
        self.assertEqual(plan["trial_count"], 280)
        self.assertEqual(plan["repetitions"], 5)
        self.assertEqual(plan["matrix_agent_and_method_ceiling_usd"], 220)

    def test_multiple_methods_share_exactly_one_baseline(self):
        self.populate("smoke")
        plan = build_plan(self.config, self.suite, "smoke", ["model"], ["a", "b"])
        self.assertEqual(plan["trial_count"], 9)
        self.assertEqual(sum(t["arm"] == "baseline" for t in plan["trials"]), 3)
        self.assertEqual(plan["matrix_agent_and_method_ceiling_usd"], 4.5)

    def test_baseline_calibration_has_no_candidate_trials(self):
        self.populate("smoke")
        plan = build_plan(self.config, self.suite, "smoke", ["model"], [])
        self.assertEqual(plan["trial_count"], 3)
        self.assertEqual(plan["arms"], ["baseline"])
        self.assertEqual(plan["full_matrix_ceiling_usd"], 2.65)
        self.assertTrue(all(t["arm"] == "baseline" for t in plan["trials"]))

    def test_trial_order_is_repeatable_and_each_pair_exists(self):
        self.populate("confirm")
        first = build_plan(self.config, self.suite, "confirm", ["model"], ["a"], seed=17)
        second = build_plan(self.config, self.suite, "confirm", ["model"], ["a"], seed=17)
        self.assertEqual(first["trials"], second["trials"])
        pairs = {}
        for trial in first["trials"]:
            key = (trial["model"], trial["repeat"], trial["unit_id"])
            pairs.setdefault(key, []).append(trial["arm"])
        self.assertTrue(all(sorted(arms) == ["a", "baseline"] for arms in pairs.values()))

    def test_duplicate_identifiers_and_unpinned_frozen_suite_are_rejected(self):
        self.populate("smoke")
        self.suite["tasks"].append(copy.deepcopy(self.suite["tasks"][0]))
        with self.assertRaises(ConfigurationError):
            validate_configuration(self.config, self.suite)
        self.suite["tasks"].pop()
        self.suite["sources"]["swe-atlas"]["revision"] = None
        with self.assertRaises(ConfigurationError):
            validate_configuration(self.config, self.suite)

    def test_duplicate_missing_or_wrong_source_session_tickets_are_rejected(self):
        self.populate("iterate")
        original = self.suite["sessions"][0]["ticket_ids"][:]
        for bad in [original[:4], original[:4] + [original[0]], original[:4] + ["missing"],
                    original[:4] + ["swe-bench-0"]]:
            with self.subTest(tickets=bad):
                self.suite["sessions"][0]["ticket_ids"] = bad
                with self.assertRaises(ConfigurationError):
                    validate_configuration(self.config, self.suite)
        self.suite["sessions"][0]["ticket_ids"] = original

    def test_zero_negative_fractional_and_nonfinite_limits_are_rejected(self):
        for field, bad in [("repetitions", 0), ("repetitions", 2.5), ("concurrency", True),
                           ("max_run_usd", -1), ("max_run_usd", float("nan")),
                           ("max_run_usd", float("inf"))]:
            with self.subTest(field=field, bad=bad):
                config = copy.deepcopy(self.config)
                config["profiles"]["smoke"][field] = bad
                with self.assertRaises(ConfigurationError):
                    validate_configuration(config, self.suite)

    def test_json_nonfinite_constants_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text('{"value": NaN}')
            with self.assertRaises(ConfigurationError):
                load_json(path)

    def test_grading_and_infrastructure_can_push_matrix_over_budget(self):
        self.config["profiles"]["smoke"]["max_run_usd"] = 3.5
        plan = build_plan(self.config, self.suite, "smoke", ["model"], ["method"])
        self.assertEqual(plan["matrix_agent_and_method_ceiling_usd"], 3)
        self.assertEqual(plan["full_matrix_ceiling_usd"], 4.3)
        self.assertFalse(plan["full_matrix_fits_cost_ceiling"])

    def test_extra_selected_tasks_are_not_hidden_from_the_financial_ceiling(self):
        self.populate("smoke")
        extra = copy.deepcopy(self.suite["tasks"][0])
        extra.update(id="extra-task", upstream_id="extra-upstream")
        self.suite["tasks"].append(extra)
        plan = build_plan(self.config, self.suite, "smoke", ["model"], ["method"])
        self.assertFalse(plan["selection_complete"])
        self.assertEqual(plan["trial_count"], 8)
        self.assertEqual(plan["matrix_agent_and_method_ceiling_usd"], 4)
        self.assertEqual(plan["trials"], [])

    def test_sessions_with_unrelated_repositories_are_rejected(self):
        self.populate("iterate")
        ticket_id = self.suite["sessions"][0]["ticket_ids"][0]
        for task in self.suite["tasks"]:
            if task["id"] == ticket_id:
                task["repository"] = "different/repository"
        with self.assertRaises(ConfigurationError):
            validate_configuration(self.config, self.suite)

    def test_duplicate_models_or_reserved_baseline_label_are_rejected(self):
        for models, methods in [(["a", "a"], ["method"]), (["a"], ["baseline"]),
                                (["a"], ["method", "method"])]:
            with self.subTest(models=models, methods=methods):
                with self.assertRaises(ConfigurationError):
                    build_plan(self.config, self.suite, "smoke", models, methods)


if __name__ == "__main__":
    unittest.main()
