"""Retained NIDAR BC routines. See SOURCE_PROVENANCE.json."""
from __future__ import annotations
from collections import defaultdict
from statistics import mean, stdev

def official_height_success(cube_z, table_z):
    return bool(cube_z > table_z + 0.04)


def trajectory_metrics(target_z, official, initial_z, source_horizon):
    if len(target_z) != len(official) or len(target_z) < 2:
        raise ValueError("expected initial state and matching post-action states")
    if official[0]:
        raise ValueError("initial state is already successful")
    first = next((i for i, value in enumerate(official) if value), None)
    stop = min(source_horizon, len(target_z) - 1)
    return {
        "success": any(official[1:]),
        "first_success_step": first,
        "official_success_within_source_horizon": any(official[1:stop + 1]),
        "legacy_height_any": any(z > initial_z + 0.04 for z in target_z[1:]),
        "legacy_height_at_stop": target_z[-1] > initial_z + 0.04,
        "final_target_z": target_z[-1],
        "max_target_z": max(target_z),
        "steps": len(target_z) - 1,
    }


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["method"], row["condition"])].append(row)
    output = {}
    for (method, condition), values in groups.items():
        per_seed = defaultdict(list)
        for value in values:
            per_seed[value["seed"]].append(int(value["success"]))
        rates = [mean(items) for items in per_seed.values()]
        output.setdefault(method, {})[condition] = {
            "successes": sum(int(v["success"]) for v in values),
            "episodes": len(values),
            "mean_seed_success_rate": mean(rates),
            "std_seed_success_rate": stdev(rates) if len(rates) > 1 else None,
            "n_seeds": len(rates),
            "n_initial_states": len({v["demo"] for v in values}),
            "within_source_horizon": sum(int(v["official_success_within_source_horizon"]) for v in values),
        }
    return output
