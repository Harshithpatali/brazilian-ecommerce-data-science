from pathlib import Path

def test_audit_is_read_only_and_checks_cohort_target_integrity():
    path = Path(__file__).resolve().parents[1] / "scripts" / "audit_repeat_purchase_cohort.py"
    source = path.read_text(encoding="utf-8")
    assert "CREATE TABLE" not in source.upper()
    assert "DROP TABLE" not in source.upper()
    assert "first_order_selection_mismatches" in source
    assert "snapshots_after_prior_repeat_purchase" in source
    assert "target_mismatches" in source
    assert "incomplete_label_windows" in source
