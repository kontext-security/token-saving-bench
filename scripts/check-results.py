"""Check the published tables and work through the prompt caching example."""

from collections import Counter
import csv
from decimal import Decimal
from pathlib import Path


def load_table(name):
    with (Path(__file__).parents[1] / "results" / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def cache_costs(requests, removed=20_000, retained=40_000,
                write=Decimal("5"), read=Decimal("0.20"), tool_cost=Decimal("0")):
    """Compare two paths over a stable prefix. Rates are USD per million tokens."""
    if requests < 1:
        raise ValueError("Expected at least one request")
    leave = requests * (removed + retained) * read / 1_000_000
    trim = retained * (write + (requests - 1) * read) / 1_000_000 + tool_cost
    return leave, trim


def check_tables():
    tasks = load_table("tasks.csv")
    assert len(set(t["task_id"] for t in tasks)) == len(tasks) == 36
    assert Counter(t["suite"] for t in tasks) == {"coding": 22, "documents_and_data": 14}
    assert sorted(Counter(t["session"] for t in tasks if t["session"]).values()) == [5, 5]
    results = load_table("results.csv")
    assert Counter(r["group"] for r in results) == {
        "primary": 24, "secondary": 5, "documents_and_data": 10
    }
    assert len({(r["model"], r["mode"], r["tool"]) for r in results}) == len(results)
    for r in results:
        assert 0 <= int(r["solved"]) <= int(r["attempts"])
        if r["ci95_low_pct"]:
            assert float(r["ci95_low_pct"]) <= float(r["change_pct"]) <= float(r["ci95_high_pct"])
    comparisons = [r for r in results if r["group"] == "primary" and r["tool"] != "Stock agent"]
    increases = sum(float(r["ci95_low_pct"]) > 0 for r in comparisons)
    decreases = sum(float(r["ci95_high_pct"]) < 0 for r in comparisons)
    assert (len(comparisons), increases, decreases) == (20, 5, 0)
    print(f"Primary coding comparisons: {increases} clear cost increases, "
          f"{decreases} clear decreases, {len(comparisons)-increases-decreases} intervals including zero.")
    for r in results:
        if r["mode"] == "single_task" and r["agent"] == "Codex" and r["tool"] == "Headroom":
            print(f"Codex with Headroom, documents and data: {r['change_pct']}% vs. same-day baseline, "
                  f"{r['solved']}/{r['attempts']} solved.")


if __name__ == "__main__":
    check_tables()
    for n in (1, 47, 48, 49):
        keep, cut = cache_costs(n)
        print(f"{n:2} request(s)   keep ${keep:.3f}   trim ${cut:.3f}   difference ${cut-keep:+.3f}")
    assert cache_costs(1) == (Decimal("0.012"), Decimal("0.20"))
    assert cache_costs(48)[0] == cache_costs(48)[1]
    assert cache_costs(78, write=Decimal(8))[0] == cache_costs(78, write=Decimal(8))[1]
