"""Compare SWEEP-Bench evaluation results between Base LiteVA and Improved Prefix-MoT LiteVA."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _load_cells(eval_dir: Path) -> dict[tuple[str, str], float]:
    cells: dict[tuple[str, str], float] = {}
    if not eval_dir.is_dir():
        raise FileNotFoundError(f"Evaluation directory not found: {eval_dir}")
    for path in sorted(eval_dir.glob("*__*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if "success_rate" not in payload:
            continue
        stem = path.stem
        family, label = stem.split("__", 1)
        cells[(family, label)] = float(payload["success_rate"])
    return cells


def compare_eval_dirs(base_dir: Path, improved_dir: Path) -> str:
    base_cells = _load_cells(base_dir)
    imp_cells = _load_cells(improved_dir)
    keys = sorted(set(base_cells) | set(imp_cells))
    if not keys:
        raise ValueError(f"No '*__*.json' cell files found in {base_dir} or {improved_dir}")

    lines = [
        "| Task | Speed | Base LiteVA | Improved Prefix-MoT | Delta |",
        "|---|---:|---:|---:|---:|",
    ]
    base_vals: list[float] = []
    imp_vals: list[float] = []
    for family, label in keys:
        b = base_cells.get((family, label))
        i = imp_cells.get((family, label))
        b_str = f"{b * 100:.1f}%" if b is not None else "—"
        i_str = f"{i * 100:.1f}%" if i is not None else "—"
        if b is not None and i is not None:
            delta = (i - b) * 100.0
            d_str = f"{delta:+.1f} pp"
            base_vals.append(b)
            imp_vals.append(i)
        else:
            d_str = "—"
        lines.append(f"| {family} | {label} | {b_str} | {i_str} | {d_str} |")

    if base_vals and imp_vals:
        b_mean = sum(base_vals) / len(base_vals) * 100.0
        i_mean = sum(imp_vals) / len(imp_vals) * 100.0
        lines.append(
            f"| **Mean ({len(base_vals)} paired cells)** | — | **{b_mean:.1f}%** | **{i_mean:.1f}%** | "
            f"**{i_mean - b_mean:+.1f} pp** |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Base vs Improved LiteVA SWEEP-Bench sweep outputs.")
    parser.add_argument("--base-dir", type=Path, required=True)
    parser.add_argument("--improved-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None, help="Optional Markdown file path to save the table.")
    args = parser.parse_args()

    table = compare_eval_dirs(args.base_dir, args.improved_dir)
    print(table)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(table + "\n", encoding="utf-8")
        print(f"\nSaved comparison table to {args.out}")


if __name__ == "__main__":
    main()
