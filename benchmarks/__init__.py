"""
benchmarks/ — Modular benchmark suite for the ABRA GW simulation library.

Each benchmark lives in its own module (b1_gw_strain.py … b8_frequency_scaling.py)
and subclasses BenchmarkBase from base.py.  The runner (run_benchmarks.py) auto-
discovers every BenchmarkBase subclass, resolves inter-benchmark dependencies via a
shared context dict, and saves annotated PNG figures to benchmarks/figures/.

Adding a new benchmark
----------------------
1. Create  benchmarks/bN_my_feature.py
2. Subclass BenchmarkBase, set class attrs (name, title, description,
   requires, provides) and implement run_benchmark(ctx) → dict.
3. The runner picks it up automatically – no registration needed.

References
----------
Pappas Kaliroe PhD Thesis (2024).
"""
from .base import BenchmarkBase, CheckResult

__all__ = ["BenchmarkBase", "CheckResult"]
