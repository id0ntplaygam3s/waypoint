#!/usr/bin/env python3
"""Report which config keys and HTTP routes the docs do not mention.

Report-only: never fails, never edits. Run it after changing config.py or
the route table; update docs/config-reference.md or docs/api.md to match.

Usage: python scripts/docs_coverage.py
"""
from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOC_FILES = sorted(ROOT.glob("docs/*.md")) + [ROOT / "README.md"]

DATAclass_NAMES = ("Settings", "Backend")  # parsed out of wp/config.py


def config_fields() -> dict[str, list[str]]:
    """Return {ClassName: [field names]} for the config dataclasses."""
    tree = ast.parse((ROOT / "wp" / "config.py").read_text())
    out: dict[str, list[str]] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef) or node.name not in DATAclass_NAMES:
            continue
        names = []
        for stmt in node.body:
            if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                names.append(stmt.target.id)
        out[node.name] = names
    return out


def routes() -> list[str]:
    """All Route(...) paths in wp/server.py (Starlette converters stripped)."""
    src = (ROOT / "wp" / "server.py").read_text()
    paths = re.findall(r'Route\(\s*"([^"]+)"', src)
    return sorted({re.sub(r":(path|int|float)", "", p) for p in paths})


def doc_text() -> str:
    return "\n".join(p.read_text() for p in DOC_FILES if p.exists())


def main() -> int:
    text = doc_text()
    missing_any = False

    for cls, names in config_fields().items():
        missing = [n for n in names if n not in text]
        status = "OK" if not missing else "MISSING"
        missing_any |= bool(missing)
        print(f"{cls}: {len(names)} fields, {len(names) - len(missing)} documented  [{status}]")
        for n in missing:
            print(f"  - {n}")

    missing_routes = [r for r in routes() if r not in text]
    status = "OK" if not missing_routes else "MISSING"
    missing_any |= bool(missing_routes)
    print(f"routes: {len(routes())} defined, {len(routes()) - len(missing_routes)} mentioned  [{status}]")
    for r in missing_routes:
        print(f"  - {r}")

    if not missing_any:
        print("\nAll config fields and routes are mentioned somewhere in the docs.")
    else:
        print("\nReport-only: update docs/config-reference.md / docs/api.md as needed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
