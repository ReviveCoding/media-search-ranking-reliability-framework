from __future__ import annotations

import math
from numbers import Real

# Thresholds present in every shipping configuration. Extra slice and backend
# checks are mandatory whenever requested by that configuration.
_CORE = {
    "ndcg_at_10_min": "ndcg_at_10",
    "recall_efficiency_at_10_min": "recall_efficiency_at_10",
    "mrr_at_10_min": "mrr_at_10",
    "ece_max": "ece",
    "p95_latency_ms_max": "p95_latency_ms",
}
_OPTIONAL = {
    "recall_at_10_min": "recall_at_10",
    "ranker_ndcg_lift_min": "ranker_ndcg_lift_vs_hybrid",
    "similar_to_self_return_max": "similar_to_self_return_at_10",
    **{
        f"{group}_{metric}_min": f"{group}_{metric}_at_10"
        for group in ("long_tail", "cold_start")
        for metric in ("recall", "recall_efficiency", "hit_rate")
    },
}
_BOUNDARIES = (
    "approved_public_or_synthetic_data_only",
    "no_private_user_data",
    "no_production_deployment_claim",
)


def _valid(key, value):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        return False
    if key == "p95_latency_ms_max":
        return value >= 0
    return (-1 if key == "ranker_ndcg_lift_min" else 0) <= value <= 1


def evaluate_launch_gate(metrics: dict, gates: dict) -> dict:
    checks = []
    metrics = metrics if isinstance(metrics, dict) else {}
    gates = gates if isinstance(gates, dict) else {}
    invalid = False
    blocked = False

    def add(name, passed, value, threshold):
        checks.append({"check": name, "passed": bool(passed), "value": value, "threshold": threshold})

    for key, metric in {**_CORE, **_OPTIONAL}.items():
        if key in _OPTIONAL and key not in gates:
            continue
        value, threshold = metrics.get(metric), gates.get(key)
        valid = _valid(key, value) and _valid(key, threshold)
        invalid |= not valid
        passed = valid and (value >= threshold if key.endswith("_min") else value <= threshold)
        add(key[:-4], passed, value if _valid(key, value) else None, threshold if _valid(key, threshold) else None)

    known = set(_CORE) | set(_OPTIONAL) | set(_BOUNDARIES) | {"public_dataset_only"}
    for backend in ("ranker_backend", "dense_backend", "vector_index_backend"):
        key = f"required_{backend}_prefix"
        known.add(key)
        if key in gates:
            prefix, actual = gates[key], metrics.get(backend)
            valid = all(isinstance(s, str) and s.strip() for s in (prefix, actual))
            invalid |= not valid
            add(f"{backend}_contract", valid and actual.startswith(prefix), actual, f"prefix:{prefix}")

    for key in _BOUNDARIES:
        flags = [gates[key]] if key in gates else []
        if key == _BOUNDARIES[0] and "public_dataset_only" in gates:
            flags.append(gates["public_dataset_only"])
        invalid |= not flags
        blocked |= any(flag is not True for flag in flags)
        add(key, bool(flags) and all(flag is True for flag in flags), flags[0] if flags else None, True)
    for key in gates.keys() - known:
        invalid = True
        add(f"unknown_gate.{key}", False, None, None)

    failures = sum(not check["passed"] for check in checks)
    if blocked:
        decision = "BLOCK"
    elif invalid:
        decision = "REVIEW"
    elif not failures:
        decision = "PASS"
    else:
        decision = "REVIEW" if failures <= 2 else "ITERATE"
    return {"decision": decision, "checks": checks}
