"""Validate reviewed manifests and account for a full comparison matrix."""

from collections import Counter
from decimal import Decimal
import json
import math
from pathlib import Path
import random
import re


SOURCES = ("swe-bench", "terminal-bench", "swe-atlas")
COUNT_FIELDS = (
    "repetitions", "target_tasks_per_source", "tickets_per_session",
    "max_task_seconds", "max_session_seconds", "max_run_seconds", "concurrency",
)
MONEY_FIELDS = (
    "max_usd_per_task_trial", "max_usd_per_session_trial", "max_run_usd",
    "max_usd_per_ticket_grading", "max_infrastructure_usd",
)


class ConfigurationError(ValueError):
    pass


def load_json(path):
    def invalid_constant(value):
        raise ConfigurationError("Non-finite JSON number: " + value)

    try:
        value = json.loads(Path(path).read_text(), parse_constant=invalid_constant)
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigurationError(str(exc)) from exc
    if not isinstance(value, dict):
        raise ConfigurationError(str(path) + " must contain an object")
    return value


def _require(condition, message):
    if not condition:
        raise ConfigurationError(message)


def _positive_int(value, label, allow_zero=False):
    minimum = 0 if allow_zero else 1
    _require(type(value) is int and value >= minimum,
             label + " must be an integer >= " + str(minimum))


def _positive_money(value, label):
    _require(type(value) in (int, float) and math.isfinite(value) and value > 0,
             label + " must be a finite positive number")


def _strings(values, label, allow_empty=False):
    _require(isinstance(values, list), label + " must be a list")
    _require(allow_empty or bool(values), label + " cannot be empty")
    _require(all(isinstance(v, str) and v.strip() for v in values),
             label + " must contain nonempty strings")
    _require(len(values) == len(set(values)), label + " contains duplicates")


def validate_configuration(config, suite, sources=SOURCES):
    for label, value in (("config", config), ("suite", suite)):
        _require(value.get("schema_version") == 1, label + " schema_version must be 1")
        _require(value.get("status") in ("draft", "frozen"),
                 label + " status must be draft or frozen")
    _require(isinstance(suite.get("name"), str) and bool(suite["name"].strip()),
             "suite name is required")
    profiles = config.get("profiles")
    _require(isinstance(profiles, dict) and bool(profiles), "profiles must be an object")
    required = set(COUNT_FIELDS + MONEY_FIELDS + ("target_sessions",))
    for name, profile in profiles.items():
        _require(isinstance(profile, dict), name + " must contain an object")
        _require(set(profile) == required, name + " has missing or unknown settings")
        for key in COUNT_FIELDS:
            _positive_int(profile[key], name + "." + key)
        _positive_int(profile["target_sessions"], name + ".target_sessions", True)
        for key in MONEY_FIELDS:
            _positive_money(profile[key], name + "." + key)
        _require(profile["tickets_per_session"] == 5,
                 name + ": initial sessions must contain five tickets")
    expected_sources = sources
    sources = suite.get("sources")
    _require(isinstance(sources, dict) and set(sources) == set(expected_sources),
             "suite must declare all of its sources: " + ", ".join(expected_sources))
    for name, source in sources.items():
        _require(isinstance(source, dict), name + " must contain an object")
        for key in ("url", "dataset"):
            _require(isinstance(source.get(key), str) and bool(source[key].strip()),
                     name + "." + key + " is required")
        revision = source.get("revision")
        _require(revision is None or (isinstance(revision, str) and
                 re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", revision) is not None),
                 name + ".revision must be an immutable commit/content hash or null")
        if suite["status"] == "frozen":
            _require(revision is not None, "frozen suites must pin " + name)
    tasks = suite.get("tasks")
    sessions = suite.get("sessions")
    _require(isinstance(tasks, list) and isinstance(sessions, list),
             "tasks and sessions must be lists")
    ids = set()
    upstream = set()
    for task in tasks:
        _require(isinstance(task, dict), "each task must be an object")
        task_id = task.get("id")
        _require(isinstance(task_id, str) and bool(task_id.strip()) and task_id not in ids,
                 "task IDs must be nonempty and unique")
        ids.add(task_id)
        _require(task.get("source") in expected_sources, task_id + ": unknown source")
        if task["source"] == "swe-atlas":
            _require(isinstance(task.get("repository"), str) and bool(task["repository"].strip()),
                     task_id + ": SWE-Atlas tasks must identify their repository")
        upstream_id = task.get("upstream_id")
        _require(isinstance(upstream_id, str) and bool(upstream_id.strip()),
                 task_id + ": upstream_id is required")
        upstream_key = (task["source"], upstream_id)
        _require(upstream_key not in upstream, "duplicate upstream task: " + upstream_id)
        upstream.add(upstream_key)
        _require(task.get("duration_band") in ("short", "medium", "long"),
                 task_id + ": duration_band must be short, medium, or long")
        _strings(task.get("tags"), task_id + ".tags")
        _strings(task.get("profiles"), task_id + ".profiles", True)
        _require(set(task["profiles"]).issubset(profiles), task_id + ": unknown profile")
        _require(isinstance(task.get("reason"), str) and bool(task["reason"].strip()),
                 task_id + ": selection reason is required")
    by_id = {task["id"]: task for task in tasks}
    for session in sessions:
        _require(isinstance(session, dict), "each session must be an object")
        session_id = session.get("id")
        _require(isinstance(session_id, str) and bool(session_id.strip()) and session_id not in ids,
                 "session IDs must be nonempty and unique across the suite")
        ids.add(session_id)
        _require(session.get("source") == "swe-atlas", session_id + ": initial sessions use SWE-Atlas")
        _require(isinstance(session.get("repository"), str) and bool(session["repository"].strip()),
                 session_id + ": repository is required")
        _strings(session.get("ticket_ids"), session_id + ".ticket_ids")
        _require(len(session["ticket_ids"]) == 5, session_id + ": expected five tickets")
        _require(set(session["ticket_ids"]).issubset(by_id), session_id + ": unknown ticket")
        _require(all(by_id[t]["source"] == "swe-atlas" for t in session["ticket_ids"]),
                 session_id + ": all tickets must come from SWE-Atlas")
        _require(all(by_id[t]["repository"] == session["repository"] for t in session["ticket_ids"]),
                 session_id + ": all tickets must come from the same repository")
        _strings(session.get("profiles"), session_id + ".profiles")
        _require(set(session["profiles"]).issubset(profiles), session_id + ": unknown profile")
    if suite["status"] == "frozen":
        _require(bool(tasks), "a frozen suite cannot have an empty task selection")


# The non-coding bench (docs/running.md): Harbor adapters of AA-LCR, DABstep and SpreadsheetBench
# Verified. Its pilot manifest lists every controlled candidate; the selection is the approved, frozen subset.
NONCODING_SOURCES = ("aa-lcr", "dabstep", "spreadsheetbench-verified")
NONCODING_SUITES = ("suites/pilot-noncoding.json", "suites/selection-noncoding.json")


def validate_noncoding_suite(config, suite):
    """The coding suite's rules for a non-coding manifest: its own three sources, isolated tasks only."""
    validate_configuration(config, suite, NONCODING_SOURCES)
    _require(suite["sessions"] == [], "the non-coding suites have no sessions")
    for name in NONCODING_SOURCES:
        _require(suite["sources"][name].get("revision") is not None, "non-coding suites pin " + name)
    harbor = suite.get("harbor_revision")
    _require(isinstance(harbor, str) and re.fullmatch(r"[0-9a-f]{40}", harbor) is not None,
             "non-coding suites pin the Harbor adapters' commit")


def build_plan(config, suite, profile_name, models, methods, seed=0):
    validate_configuration(config, suite)
    _strings(models, "models")
    _strings(methods, "methods", True)
    _require("baseline" not in methods, "baseline is reserved, not a candidate method")
    _require(type(seed) is int, "seed must be an integer")
    _require(profile_name in config["profiles"], "unknown profile: " + profile_name)
    profile = config["profiles"][profile_name]
    tasks = [t for t in suite["tasks"] if profile_name in t["profiles"]]
    sessions = [s for s in suite["sessions"] if profile_name in s["profiles"]]
    selected_counts = Counter(t["source"] for t in tasks)
    target = profile["target_tasks_per_source"]
    selection_complete = (
        all(selected_counts[source] == target for source in SOURCES)
        and len(sessions) == profile["target_sessions"]
    )
    # Unselected slots are counts only; never fabricate upstream task IDs.
    task_count = sum(max(selected_counts[source], target) for source in SOURCES)
    session_count = max(len(sessions), profile["target_sessions"])
    multiplier = profile["repetitions"] * len(models) * (1 + len(methods))
    money_per_arm = (
        task_count * Decimal(str(profile["max_usd_per_task_trial"]))
        + session_count * Decimal(str(profile["max_usd_per_session_trial"]))
    )
    agent_and_method_ceiling = money_per_arm * multiplier
    ticket_attempt_count = multiplier * (task_count + session_count * profile["tickets_per_session"])
    grading_ceiling = ticket_attempt_count * Decimal(str(profile["max_usd_per_ticket_grading"]))
    infrastructure_ceiling = Decimal(str(profile["max_infrastructure_usd"]))
    matrix_ceiling = agent_and_method_ceiling + grading_ceiling + infrastructure_ceiling
    run_ceiling = Decimal(str(profile["max_run_usd"]))
    serial_seconds = multiplier * (
        task_count * profile["max_task_seconds"]
        + session_count * profile["max_session_seconds"]
    )
    idealized_parallel_seconds = math.ceil(serial_seconds / profile["concurrency"])
    longest_trial = profile["max_session_seconds"] if session_count else profile["max_task_seconds"]
    idealized_parallel_seconds = max(idealized_parallel_seconds, longest_trial)
    fits_budget = matrix_ceiling <= run_ceiling
    warnings = []
    if not selection_complete:
        warnings.append("Task selection does not match the profile targets; counts are provisional.")
    if suite["status"] != "frozen":
        warnings.append("Suite is a draft; hand-pick, preflight, calibrate, and freeze before execution.")
    if not fits_budget:
        warnings.append("Full matrix exceeds the cost ceiling. Choose a smaller profile/model/method set.")
    if idealized_parallel_seconds > profile["max_run_seconds"]:
        warnings.append("The matrix exceeds the run deadline even under ideal scheduling at trial caps.")
    warnings.append("Financial figures are spending ceilings, not estimated prices or a live-run authorization.")
    warnings.append("Parallel time assumes perfect scheduling at trial caps; setup, grading, idle, and overhead are extra.")
    trials = []
    if selection_complete:
        units = [(t["id"], "task") for t in tasks] + [(s["id"], "session") for s in sessions]
        rng = random.Random(seed)
        for model in models:
            for repeat in range(1, profile["repetitions"] + 1):
                ordered_units = units[:]
                rng.shuffle(ordered_units)
                for unit_id, kind in ordered_units:
                    arms = ["baseline"] + methods
                    rng.shuffle(arms)
                    for arm in arms:
                        trials.append({"model": model, "repeat": repeat, "unit_id": unit_id,
                                       "kind": kind, "arm": arm})
    return {
        "profile": profile_name,
        "suite": suite.get("name"),
        "suite_status": suite["status"],
        "selection_complete": selection_complete,
        "planner_checks_pass": selection_complete and suite["status"] == "frozen" and fits_budget,
        "live_runner_available": True,
        "count_basis": "selected_manifest" if selection_complete else "profile_targets_plus_any_extra_selections",
        "models": models,
        "arms": ["baseline"] + methods,
        "seed": seed,
        "repetitions": profile["repetitions"],
        "selected_tasks_by_source": {s: selected_counts[s] for s in SOURCES},
        "selected_sessions": len(sessions),
        "tasks_per_arm_repeat": task_count,
        "sessions_per_arm_repeat": session_count,
        "trial_count": multiplier * (task_count + session_count),
        "ticket_attempt_count": ticket_attempt_count,
        "matrix_agent_and_method_ceiling_usd": float(agent_and_method_ceiling),
        "grading_ceiling_usd": float(grading_ceiling),
        "infrastructure_ceiling_usd": float(infrastructure_ceiling),
        "full_matrix_ceiling_usd": float(matrix_ceiling),
        "run_ceiling_usd": float(run_ceiling),
        "full_matrix_fits_cost_ceiling": fits_budget,
        "serial_agent_timeout_seconds": serial_seconds,
        "idealized_parallel_seconds_at_trial_caps": idealized_parallel_seconds,
        "run_deadline_seconds": profile["max_run_seconds"],
        "concurrency": profile["concurrency"],
        "trials": trials,
        "warnings": warnings,
    }
