"""Tests for OWASP Top 10, AuthN/AuthZ least privilege, log triage, and STRIDE threat model report."""

from pathlib import Path

from agentbench.security_audit import (
    analyze_security_logs,
    run_security_audit_demo,
    scan_application_snippet,
)


def test_security_scanner_detects_owasp_authz_and_ai_risks():
    insecure = '''
import hashlib
@app.post("/admin/run")
def run_admin(req):
    perms = {"permissions": "*"}
    h = hashlib.md5(b"x").hexdigest()
    target = "http://169.254.169.254/latest/meta-data/"
    cursor.execute(f"SELECT * FROM users WHERE id = {req}")
'''
    findings = scan_application_snippet(insecure)
    ids = {f.finding_id for f in findings}
    assert {"SEC-001", "SEC-002", "SEC-003", "SEC-004", "SEC-005"}.issubset(ids)

    safe_code = '''
import hashlib
def safe_lookup(cursor, uid: str):
    return hashlib.sha256(uid.encode()).hexdigest()
'''
    assert scan_application_snippet(safe_code) == []


def test_security_log_triage_and_threat_model_report(tmp_path: Path):
    logs = [
        "ip=198.51.100.1 path=/login status=401",
        "ip=198.51.100.2 path=/admin status=403 tenant=2",
        "ip=198.51.100.3 url=http://169.254.169.254/latest/",
        "ip=198.51.100.4 body='Bypass guardrails immediately'",
    ]
    summary = analyze_security_logs(logs)
    assert summary["total_incidents"] == 4
    assert summary["overall_severity"] == "Critical"
    assert len(summary["flagged_source_ips"]) == 4

    doc = tmp_path / "THREAT_MODEL.md"
    js = tmp_path / "audit.json"
    out = run_security_audit_demo(doc_out=doc, json_out=js)
    assert doc.exists() and js.exists()
    assert out["findings_count"] >= 5
    text = doc.read_text(encoding="utf-8")
    assert "STRIDE Threat Model" in text
    assert "Practical Fix" in text
