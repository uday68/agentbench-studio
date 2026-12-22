# Threat Model & Prioritized Security Findings Report

## 1. System Trust Boundaries & STRIDE Threat Model
- **Boundary 1 (Client ↔ FastAPI Gateway):** Enforce TLS 1.3, OAuth/JWT authentication, least-privilege tenant AuthZ, and CSP headers (Spoofing, Tampering, Elevation of Privilege).
- **Boundary 2 (Gateway ↔ LLM Providers):** Redact PII/PAN/secrets and detect prompt-injection probes before inference (Information Disclosure, Tampering).
- **Boundary 3 (Agent ↔ MCP Tools & SQLite/S3):** Enforce schema-validated tool arguments, parameterized SQL queries, and SSRF domain allowlists (Tampering, DoS, Elevation of Privilege).

## 2. Prioritized Application & AI Findings (Plain-Language Summary)
| ID | Severity | Category | CIA Impact | Issue | Practical Fix |
|---|---|---|---|---|---|
| SEC-001 | **Critical** | OWASP Top 10 (A03:2021 Injection) | Confidentiality + Integrity | Attackers can manipulate input fields to read or alter customer records. | Use parameterized SQL placeholders (?) or AST-validated read-only query templates. |
| SEC-002 | **High** | OWASP Top 10 (A10:2021 SSRF) | Confidentiality | Untrusted URLs can trick the server into reading internal cloud credentials. | Enforce an explicit domain allowlist and block link-local/loopback IP ranges. |
| SEC-003 | **High** | AuthN/AuthZ (A01:2021 Broken Access Control) | Confidentiality + Integrity | Users or agents receive full administrative access instead of least privilege. | Replace wildcard roles with explicit action-scoped RBAC permissions per tenant. |
| SEC-004 | **High** | AuthN/AuthZ (A07:2021 Identification & Auth Failures) | Confidentiality + Integrity | Anyone on the network can trigger state-changing actions without signing in. | Require verified JWT/OAuth authentication and tenant-scoped authorization checks. |
| SEC-005 | **Medium** | Cryptography (A02:2021 Cryptographic Failures) | Confidentiality + Integrity | Weak encryption or hashes can be forged or broken by attackers. | Upgrade to SHA-256/Ed25519 for integrity and AES-256-GCM / TLS 1.3 for encryption. |

## 3. HTTP / API / AI Security Log Triage Summary
- **Logs Inspected:** `6` events | **Security Incidents Flagged:** `5` (`severity=Critical`)
- **Breakdown:** `{'auth_401_failures': 2, 'authz_idor_or_priv_probes': 1, 'llm_prompt_injection_probes': 1, 'ssrf_metadata_probes': 1}`
- **Source IPs Requiring Rate-Limit / Block:** `['192.0.2.77', '198.51.100.14', '203.0.113.42']`

## 4. Product-Balanced Remediation Roadmap
1. **Fix Immediately (Critical/High):** Parameterize SQL queries, add auth dependencies to write routes, and enforce outbound SSRF allowlists—zero UX impact while closing high-impact breach paths.
2. **Harden Before Release (Medium):** Replace deprecated hashes with SHA-256 and scope wildcard RBAC policies to explicit least-privilege roles.
