"""AST & static code-validation gate for reviewing and testing AI-generated agent/tool patches."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass

_SECRET_RE = re.compile(r"(?:sk-[A-Za-z0-9]{16,}|AIza[0-9A-Za-z_-]{20,}|AKIA[0-9A-Z]{16})")
_UNSAFE_CALLS = {"eval", "exec", "__import__"}


@dataclass(frozen=True)
class CodeReviewFinding:
    severity: str  # "error" | "warning"
    rule: str
    line: int
    message: str


@dataclass(frozen=True)
class CodeReviewVerdict:
    passed: bool
    findings: list[CodeReviewFinding]
    function_count: int
    documented_functions: int


def validate_python_code(source: str) -> CodeReviewVerdict:
    """Inspects AI-generated Python source via AST for unsafe calls, secrets, SQL injection, and docstrings."""
    findings: list[CodeReviewFinding] = []
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        findings.append(CodeReviewFinding("error", "syntax_error", exc.lineno or 1, exc.msg))
        return CodeReviewVerdict(passed=False, findings=findings, function_count=0, documented_functions=0)

    for lineno, line in enumerate(source.splitlines(), start=1):
        if _SECRET_RE.search(line):
            findings.append(CodeReviewFinding("error", "hardcoded_secret", lineno, "Potential secret token literal detected."))

    func_count = 0
    doc_count = 0
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            func_count += 1
            if ast.get_docstring(node):
                doc_count += 1

        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _UNSAFE_CALLS:
                findings.append(
                    CodeReviewFinding(
                        "error",
                        "unsafe_dynamic_exec",
                        node.lineno,
                        f"Disallowed dynamic execution call: {node.func.id}()",
                    )
                )
            if isinstance(node.func, ast.Attribute) and node.func.attr == "execute":
                for arg in node.args:
                    if isinstance(arg, ast.JoinedStr):
                        findings.append(
                            CodeReviewFinding(
                                "error",
                                "sql_fstring_injection",
                                node.lineno,
                                "Use parameterized SQL queries instead of f-string interpolation.",
                            )
                        )
                for kw in node.keywords:
                    if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                        findings.append(
                            CodeReviewFinding(
                                "error",
                                "unsafe_shell_true",
                                node.lineno,
                                "Avoid shell=True in subprocess calls.",
                            )
                        )

    has_error = any(f.severity == "error" for f in findings)
    return CodeReviewVerdict(
        passed=not has_error,
        findings=findings,
        function_count=func_count,
        documented_functions=doc_count,
    )
