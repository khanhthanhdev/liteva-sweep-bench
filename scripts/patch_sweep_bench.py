"""Idempotently register the `liteva` policy adapter inside a SWEEP-Bench checkout."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

PATCH_POLICY_SRC = (
    Path(__file__).resolve().parent.parent
    / "src"
    / "liteva_sweep"
    / "sweep_bench_patch"
    / "liteva_policy.py"
)


def _insert_after(text: str, anchor: str, insertion: str, *, guard: str, label: str) -> str:
    if guard in text:
        return text
    if anchor not in text:
        raise RuntimeError(f"Could not find anchor in {label}:\n{anchor}")
    return text.replace(anchor, anchor + insertion, 1)


def patch_sweep_bench(sweep_bench_dir: Path) -> None:
    root = sweep_bench_dir.resolve()
    policies_dir = root / "sweep_bench" / "policies"
    eval_mod = root / "sweep_bench" / "evaluation.py"
    eval_cli = root / "scripts" / "eval.py"

    for required in (policies_dir, eval_mod, eval_cli):
        if not required.exists():
            raise FileNotFoundError(f"Expected SWEEP-Bench path not found: {required}")

    # 1. Copy client adapter
    dest_policy = policies_dir / "liteva.py"
    shutil.copy2(PATCH_POLICY_SRC, dest_policy)
    print(f"[patch] Installed {dest_policy}")

    # 2. Patch sweep_bench/evaluation.py
    eval_text = eval_mod.read_text(encoding="utf-8")
    eval_text = _insert_after(
        eval_text,
        '    "cosmospolicy",\n',
        '    "liteva",\n',
        guard='"liteva",',
        label=str(eval_mod),
    )
    eval_text = _insert_after(
        eval_text,
        '    if name == "cosmospolicy":\n'
        '        from sweep_bench.policies.cosmospolicy import CosmosPolicyDroidPolicy\n'
        '\n'
        '        return CosmosPolicyDroidPolicy(host=host, port=port, prompt=prompt)\n',
        '    if name == "liteva":\n'
        '        from sweep_bench.policies.liteva import LiteVAPolicy\n'
        '\n'
        '        return LiteVAPolicy(host=host, port=port, prompt=prompt)\n',
        guard='if name == "liteva":',
        label=str(eval_mod),
    )
    eval_mod.write_text(eval_text, encoding="utf-8")
    print(f"[patch] Registered 'liteva' in {eval_mod}")

    # 3. Patch scripts/eval.py
    cli_text = eval_cli.read_text(encoding="utf-8")
    cli_text = _insert_after(
        cli_text,
        '    "cosmospolicy",\n',
        '    "liteva",\n',
        guard='"liteva",',
        label=str(eval_cli),
    )
    cli_text = _insert_after(
        cli_text,
        '_SPEED_TOKEN_POLICIES = ("openpi", "dynamicvla", "fastwam", "vlajepa")',
        "",
        guard="_SPEED_TOKEN_POLICIES",
        label=str(eval_cli),
    )
    if '"liteva"' not in cli_text.split("_SPEED_TOKEN_POLICIES", 1)[1].splitlines()[0]:
        cli_text = cli_text.replace(
            '_SPEED_TOKEN_POLICIES = ("openpi", "dynamicvla", "fastwam", "vlajepa")',
            '_SPEED_TOKEN_POLICIES = ("openpi", "dynamicvla", "fastwam", "vlajepa", "liteva")',
            1,
        )
    eval_cli.write_text(cli_text, encoding="utf-8")
    print(f"[patch] Registered 'liteva' in {eval_cli}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Register the LiteVA policy client inside SWEEP-Bench.")
    parser.add_argument("--sweep-bench-dir", type=Path, required=True, help="Path to cloned SWEEP-Bench repo.")
    args = parser.parse_args()
    patch_sweep_bench(args.sweep_bench_dir)


if __name__ == "__main__":
    main()
