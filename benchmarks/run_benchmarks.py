"""
run_benchmarks.py — Auto-discovering runner for the ABRA GW simulation benchmark suite.

Usage
-----
    # Run all benchmarks
    python benchmarks/run_benchmarks.py

    # Run specific benchmarks by name
    python benchmarks/run_benchmarks.py B1 B3 B8

    # List available benchmarks without running
    python benchmarks/run_benchmarks.py --list

    # Specify a custom output directory
    python benchmarks/run_benchmarks.py --outdir /tmp/figs

Architecture
------------
Each benchmark lives in  benchmarks/bN_<slug>.py  as a single subclass of
BenchmarkBase.  This runner:

  1. Imports every  b*.py  module in the benchmarks/ directory.
  2. Finds all BenchmarkBase subclasses (one per file).
  3. Sorts them by their .name attribute (B1 ... B8).
  4. Resolves inter-benchmark dependencies via a shared context dict:
     a benchmark's  requires  list names keys that must already exist in ctx,
     produced by a prior benchmark's  provides  list.
  5. Runs each benchmark in dependency order, passing ctx through.
  6. Saves figures to  benchmarks/figures/  (or --outdir).
  7. Prints a final pass/fail summary table.

Adding a new benchmark
----------------------
Just create  benchmarks/bN_my_feature.py  with exactly one BenchmarkBase
subclass.  No registration or import changes needed.

References
----------
Pappas Kaliroe PhD Thesis (2024).
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import sys
import time
import traceback
from pathlib import Path

# ── path setup ────────────────────────────────────────────────────────────
ROOT      = Path(__file__).parent.parent
BENCH_DIR = Path(__file__).parent
FIG_DIR   = BENCH_DIR / "figures"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(BENCH_DIR.parent))

from benchmarks.base import BenchmarkBase


# ── discovery ─────────────────────────────────────────────────────────────

def _discover_benchmarks() -> list[type[BenchmarkBase]]:
    """
    Import all  b*.py  modules in BENCH_DIR and return BenchmarkBase subclasses,
    sorted by  .name  attribute (B1, B2, ... B8, ...).
    """
    classes: list[type[BenchmarkBase]] = []

    for path in sorted(BENCH_DIR.glob("b*.py")):
        module_name = f"benchmarks.{path.stem}"
        try:
            mod = importlib.import_module(module_name)
        except Exception as exc:
            print(f"  [WARN] Could not import {path.name}: {exc}")
            continue

        for _name, obj in inspect.getmembers(mod, inspect.isclass):
            if (issubclass(obj, BenchmarkBase)
                    and obj is not BenchmarkBase
                    and obj.__module__ == module_name):
                classes.append(obj)

    # Sort by numeric part of name (B1 < B2 < ... B10)
    def sort_key(cls: type[BenchmarkBase]) -> int:
        try:
            return int("".join(filter(str.isdigit, cls.name)))
        except ValueError:
            return 999

    classes.sort(key=sort_key)
    return classes


def _topological_sort(
    classes: list[type[BenchmarkBase]],
) -> list[type[BenchmarkBase]]:
    """
    Return the classes in an execution order that respects requires/provides.
    Raises RuntimeError if a dependency cycle or missing provider is detected.
    """
    providers: dict[str, type[BenchmarkBase]] = {}
    for cls in classes:
        for key in cls.provides:
            providers[key] = cls

    ordered: list[type[BenchmarkBase]] = []
    visited: set[str] = set()

    def _add(cls: type[BenchmarkBase], stack: set[str]) -> None:
        if cls.name in visited:
            return
        if cls.name in stack:
            raise RuntimeError(f"Dependency cycle detected at {cls.name}")
        stack.add(cls.name)
        for key in cls.requires:
            if key not in providers:
                raise RuntimeError(
                    f"{cls.name} requires ctx['{key}'] but no benchmark provides it."
                )
            _add(providers[key], stack)
        ordered.append(cls)
        visited.add(cls.name)

    for cls in classes:
        _add(cls, set())

    return ordered


# ── runner ────────────────────────────────────────────────────────────────

def _run_selected(
    classes: list[type[BenchmarkBase]],
    fig_dir: Path,
) -> dict[str, bool]:
    """
    Execute benchmarks in dependency order.
    Returns  { benchmark_name: passed }  dict.
    """
    ordered  = _topological_sort(classes)
    ctx: dict = {}
    results: dict[str, bool] = {}

    for cls in ordered:
        bench = cls()
        label = f"{bench.name}: {bench.description[:55]}"
        print(f"\n{'─'*62}")
        print(f"  Running {label}")
        print(f"{'─'*62}")
        t0 = time.time()
        try:
            new_ctx = bench.run(ctx, fig_dir)
            ctx.update(new_ctx)
            elapsed = time.time() - t0
            all_ok  = bench._all_passed(bench.checks)
            results[bench.name] = all_ok
            status  = "PASS" if all_ok else "FAIL (checks)"
            print(f"  {'checkmark' if all_ok else 'x'} {status}  ({elapsed:.1f} s)")
            for c in bench.checks:
                icon = "  ok" if c.passed else "  FAIL"
                ref  = f"  [{c.thesis_ref}]" if c.thesis_ref else ""
                print(f"    {icon}  {c.label}: expected {c.expected}, "
                      f"got {c.actual}{ref}")
        except Exception as exc:
            elapsed = time.time() - t0
            results[bench.name] = False
            print(f"  ERROR ({elapsed:.1f} s): {exc}")
            traceback.print_exc()

    return results


# ── summary ───────────────────────────────────────────────────────────────

def _print_summary(
    results: dict[str, bool],
    all_classes: list[type[BenchmarkBase]],
    fig_dir: Path,
) -> None:
    n_pass  = sum(results.values())
    n_fail  = len(results) - n_pass
    skipped = [cls.name for cls in all_classes if cls.name not in results]

    print("\n" + "=" * 62)
    print("  BENCHMARK SUITE SUMMARY")
    print("=" * 62)
    for name, passed in results.items():
        icon = "PASS" if passed else "FAIL"
        print(f"    {icon}  {name}")
    for name in skipped:
        print(f"    skip  {name}  (skipped / dependency not met)")
    print("-" * 62)
    print(f"  {n_pass} passed, {n_fail} failed"
          + (f", {len(skipped)} skipped" if skipped else ""))
    print(f"  Figures: {fig_dir}")
    print("=" * 62)


# ── CLI ───────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="ABRA GW simulation benchmark suite",
    )
    parser.add_argument(
        "benchmarks", nargs="*", metavar="BN",
        help="Run only these benchmarks (e.g. B1 B3).  Default: all.",
    )
    parser.add_argument(
        "--list", action="store_true",
        help="List available benchmarks and exit.",
    )
    parser.add_argument(
        "--outdir", default=str(FIG_DIR), metavar="DIR",
        help=f"Output directory for figures (default: {FIG_DIR})",
    )
    args = parser.parse_args(argv)

    all_classes = _discover_benchmarks()

    if not all_classes:
        print("No benchmarks found.  Ensure b*.py files exist in benchmarks/.")
        return 1

    if args.list:
        print("\nAvailable benchmarks:")
        for cls in all_classes:
            deps = ""
            if cls.requires:
                deps = f"  [requires: {', '.join(cls.requires)}]"
            if cls.provides:
                deps += f"  [provides: {', '.join(cls.provides)}]"
            print(f"  {cls.name:4s}  {cls.description[:60]}{deps}")
        return 0

    # Filter by user selection
    if args.benchmarks:
        requested = set(args.benchmarks)
        selected  = [cls for cls in all_classes if cls.name in requested]
        missing   = requested - {cls.name for cls in selected}
        if missing:
            print(f"Unknown benchmarks: {', '.join(sorted(missing))}")
            return 1
        # Include dependency providers even if not explicitly requested
        providers: dict[str, type[BenchmarkBase]] = {}
        for cls in all_classes:
            for key in cls.provides:
                providers[key] = cls
        extra: set[str] = set()
        for cls in selected:
            for key in cls.requires:
                if key in providers and providers[key].name not in requested:
                    extra.add(providers[key].name)
        if extra:
            print(f"  Auto-including dependencies: {', '.join(sorted(extra))}")
            selected = [cls for cls in all_classes
                        if cls.name in requested | extra]
    else:
        selected = all_classes

    fig_dir = Path(args.outdir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 62)
    print("  ABRA GW Simulation Library -- Benchmark Suite")
    print("  Pappas Kaliroe PhD Thesis (2024)")
    print("=" * 62)
    print(f"  Output:  {fig_dir}")
    print(f"  Running: {', '.join(cls.name for cls in selected)}")

    results = _run_selected(selected, fig_dir)
    _print_summary(results, all_classes, fig_dir)

    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
