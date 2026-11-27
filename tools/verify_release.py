"""Validate published notebook identity and syntax without executing notebook code."""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

import nbformat
from IPython.core.inputtransformer2 import TransformerManager

ROOT = Path(__file__).resolve().parents[1]


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    manifest = json.loads((ROOT / "results/artifact-manifest.json").read_text(encoding="utf-8"))
    transformer = TransformerManager()
    for artifact in manifest["artifacts"]:
        path = ROOT / artifact["path"]
        raw = path.read_bytes()
        if sha256(raw) != artifact["published_sha256"]:
            raise ValueError(f"Notebook file hash changed: {artifact['path']}")
        notebook = nbformat.reads(raw.decode("utf-8"), as_version=4)
        nbformat.validate(notebook)
        cells = [c for c in notebook.cells if c.cell_type == "code"]
        hashes = [sha256(c.source.encode("utf-8")) for c in cells]
        if hashes != artifact["code_cell_sha256"]:
            raise ValueError(f"Notebook code changed: {artifact['path']}")
        if len(cells) != artifact["code_cell_count"]:
            raise ValueError("Code-cell count differs from manifest")
        for index, cell in enumerate(cells):
            if cell.outputs or cell.execution_count is not None:
                raise ValueError(f"Captured execution output in {artifact['path']}")
            code = transformer.transform_cell(cell.source)
            compile(code, f"{artifact['path']}:code-cell-{index}", "exec",
                    flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
        print(f"OK {artifact['path']}: {len(cells)} clean code cells; hashes, schema, and syntax valid")
    for path in (ROOT / "tools").glob("*.py"):
        compile(path.read_text(encoding="utf-8"), str(path), "exec")
    print("OK Python tooling syntax")


if __name__ == "__main__":
    main()
