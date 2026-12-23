from copy import deepcopy

import pytest

from scripts.verify_monthly_preview import check_plan
from training.dual_model_config import POOLED_PROVINCE_IDS


def evidence():
    plan = [
        dict(province_id=pid, task_type=task, action="hold_previous")
        for pid in POOLED_PROVINCE_IDS
        for task in ("regression", "classification")
    ]
    hold = dict(passed=False, reason="hold_unverifiable_incumbent", by_horizon=[])
    comparisons = dict(regression={pid: hold.copy() for pid in POOLED_PROVINCE_IDS},
                       classification=hold.copy())
    common = dict(run_id="example", plan=plan, report_sha256="a" * 64, plan_sha256="b" * 64)
    summary = dict(**common, dry_run=True, promoted=False, activation_id=None, selected=0,
                   activation_status="HOLD", comparisons=comparisons)
    preview = dict(**deepcopy(common), release_mode="PREVIEW", production_mutated=False,
                   activate_candidates=0, classification_activation=0, hold_previous=40,
                   fallback=0, matched_evidence=deepcopy(comparisons))
    ready = dict(release_mode="PREVIEW", production_mutated=False, write_unlocked=False,
                 selected_candidates=0)
    return summary, preview, ready


def test_hold_never_means_promotion():
    s, p, r = evidence()
    assert check_plan(s, p, r) == dict(selected=0, classifier=0, held=40, fallback=0)
    r["write_unlocked"] = True
    with pytest.raises(ValueError, match="write controls"):
        check_plan(s, p, r)


@pytest.mark.parametrize("field", ["run_id", "plan_sha256", "report_sha256"])
def test_mixed_evidence_rejected(field):
    s, p, r = evidence()
    p[field] = "0" * 64
    with pytest.raises(ValueError):
        check_plan(s, p, r)


def test_duplicate_slot_and_incomplete_comparisons_rejected():
    s, p, r = evidence()
    for record in (s, p):
        record["plan"][0] = record["plan"][1]
    with pytest.raises(ValueError, match="duplicate"):
        check_plan(s, p, r)
    s, p, r = evidence()
    s["selected"] = p["activate_candidates"] = r["selected_candidates"] = 1
    s["activation_status"] = "PREVIEW_ONLY"
    p["hold_previous"] = 39
    for record in (s, p):
        record["plan"][0].update(action="activate_candidate", model_name="challenger")
    with pytest.raises(ValueError, match="winning comparison"):
        check_plan(s, p, r)
    for comparison in (s["comparisons"], p["matched_evidence"]):
        comparison["regression"]["TH-30"].update(
            passed=True, reason="improvement", origins=29,
            by_horizon=[{"horizon": h} for h in range(1, 8)]
        )
    with pytest.raises(ValueError, match="paired origins"):
        check_plan(s, p, r)
