#!/usr/bin/env python3
"""Turns a `# %%` script into a notebook beside it and runs it, in one command.

A harness tool, used by every stage that works in a notebook. One cell per `# %%` block;
`# %% [markdown]` starts a text cell, whose lines lose their leading `# `.

The sandbox's root folder is read-only, so Jupyter's own folders are put under /tmp. The
notebook runs with the script's folder as its working folder; outputs, plots and the error
(if any) are saved in the notebook, which is written even when a cell fails.

While it runs, whatever the cells print goes to stderr as it happens, so a long run shows
its progress. The notebook's path is passed to the kernel (HARNESS_NOTEBOOK), so the harness
can record which notebook started it. At the end it prints one JSON summary on stdout. Usage:
    python3 /workspace/tools/run_notebook.py /io/<run-id>/models.py
"""

import json
import os
import sys
from pathlib import Path

for var, sub in [("JUPYTER_RUNTIME_DIR", "runtime"), ("JUPYTER_DATA_DIR", "data"),
                 ("JUPYTER_CONFIG_DIR", "config"), ("IPYTHONDIR", "ipython"),
                 ("MPLCONFIGDIR", "mpl")]:
    os.environ.setdefault(var, f"/tmp/jupyter/{sub}")
    Path(os.environ[var]).mkdir(parents=True, exist_ok=True)

import nbformat  # noqa: E402
from nbclient import NotebookClient  # noqa: E402
from nbclient.exceptions import CellExecutionError  # noqa: E402


def cells(text):
    """The script's `# %%` blocks as notebook cells, empty blocks skipped."""
    blocks, kind, lines = [], "code", []
    for line in text.splitlines():
        if line.startswith("# %%"):
            if any(l.strip() for l in lines):
                blocks.append((kind, lines))
            kind = "markdown" if "[markdown]" in line else "code"
            lines = []
        else:
            lines.append(line)
    if any(l.strip() for l in lines):
        blocks.append((kind, lines))
    for kind, lines in blocks:
        if kind == "markdown":
            body = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in lines).strip()
            yield nbformat.v4.new_markdown_cell(body)
        else:
            yield nbformat.v4.new_code_cell("\n".join(lines).strip("\n"))


class Relay(NotebookClient):
    """Passes what the cells print on to stderr as it happens."""

    def output(self, outs, msg, display_id, cell_index):
        if msg["msg_type"] == "stream" and msg["content"].get("name") == "stdout":
            sys.stderr.write(msg["content"]["text"])
            sys.stderr.flush()
        return super().output(outs, msg, display_id, cell_index)


def main():
    if len(sys.argv) != 2 or not sys.argv[1].endswith(".py"):
        print(__doc__)
        return 2
    source = Path(sys.argv[1]).resolve()
    target = source.with_suffix(".ipynb")
    os.environ["HARNESS_NOTEBOOK"] = str(source)  # the kernel inherits it; the harness logs it
    nb = nbformat.v4.new_notebook()
    nb.cells = list(cells(source.read_text(encoding="utf-8")))
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    client = Relay(nb, timeout=None, kernel_name="python3",
                            resources={"metadata": {"path": str(source.parent)}})
    error = None
    try:
        client.execute()
    except CellExecutionError as exc:
        error = str(exc).strip().splitlines()[-12:]
    finally:
        nbformat.write(nb, target)
    print(json.dumps({"ok": error is None, "notebook": str(target), "cells": len(nb.cells),
                      "error": error}, indent=2))
    return 0 if error is None else 1


if __name__ == "__main__":
    sys.exit(main())
