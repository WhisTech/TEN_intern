import ast
import sys
from pathlib import Path

BANNED_CALLS = {"eval", "exec", "compile", "__import__"}
BANNED_ATTRS = {("pickle", "loads"), ("pickle", "load"), ("yaml", "load"), ("os", "system")}


def scan_file(path: Path) -> list[str]:
    issues = []
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in BANNED_CALLS:
                issues.append(f"{path}:{node.lineno} disallowed builtin call '{node.func.id}'")
            elif isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                pair = (node.func.value.id, node.func.attr)
                if pair in BANNED_ATTRS:
                    issues.append(f"{path}:{node.lineno} disallowed call '{pair[0]}.{pair[1]}'")
    return issues


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    all_issues = []
    for py_file in (root / "src").rglob("*.py"):
        all_issues.extend(scan_file(py_file))
    if all_issues:
        for item in all_issues:
            print("SECURITY ERROR:", item)
        return 1
    print("Security AST check passed: 0 issues found across src/.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
