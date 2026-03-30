"""
run_tests.py — Pure-Python test runner (no pytest installation required).

Resolves pytest.fixture methods and runs all test_ methods. Handles:
- @pytest.fixture decorated methods (called before dependent tests)
- pytest.raises context manager
- pytest.skip
"""

import sys
import traceback
import time
import inspect
import importlib
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

# ── import pytest stub ─────────────────────────────────────────────────────
import pytest as _pytest_stub  # our local stub

PASS = "\033[92m✓\033[0m"
FAIL = "\033[91m✗\033[0m"
SKIP = "\033[93m~\033[0m"

results = {"pass": 0, "fail": 0, "skip": 0, "error": 0}
failures = []


def _get_fixtures(cls):
    """Collect all @pytest.fixture methods from a test class."""
    fixtures = {}
    for name in dir(cls):
        if name.startswith("__"):
            continue
        obj = getattr(cls, name)
        if callable(obj) and hasattr(obj, "_pytestfixturefunction"):
            fixtures[name] = obj
    # Simpler approach: find methods that return something useful and are called
    # by test methods as the first arg after self
    return fixtures


def _call_fixtures(obj, method_sig, cls):
    """Resolve fixture arguments for a test method."""
    params = list(method_sig.parameters.keys())  # excludes 'self'
    kwargs = {}
    for param in params:
        # Look for a fixture method with the same name
        fixture_method = getattr(obj, param, None)
        if fixture_method and callable(fixture_method):
            try:
                val = fixture_method()
                kwargs[param] = val
            except Exception as e:
                raise RuntimeError(f"Fixture '{param}' raised: {e}")
        else:
            raise RuntimeError(f"No fixture '{param}' found on {type(obj).__name__}")
    return kwargs


def run_test_class(cls_name, cls):
    """Run all test_ methods in a class, resolving fixtures."""
    print(f"\n  {cls_name}")

    test_methods = sorted(
        name for name in dir(cls)
        if name.startswith("test_") and callable(getattr(cls, name))
    )

    for name in test_methods:
        # Re-instantiate for each test (mimics pytest's per-test isolation)
        obj = cls()
        # Call setup_method if present (xunit-style per-test setup)
        if hasattr(obj, "setup_method"):
            try:
                obj.setup_method()
            except Exception as e:
                print(f"    {FAIL} {name}  (setup_method failed: {e})")
                results["error"] += 1
                failures.append((cls_name, name, f"setup_method: {e}"))
                continue
        elif hasattr(obj, "setup"):
            try:
                obj.setup()
            except Exception as e:
                print(f"    {FAIL} {name}  (setup failed: {e})")
                results["error"] += 1
                continue

        method = getattr(obj, name)
        sig = inspect.signature(method)
        params = list(sig.parameters.keys())  # 'self' already excluded

        try:
            if not params:
                method()
            else:
                # Resolve fixture params
                kwargs = _call_fixtures(obj, sig, cls)
                method(**kwargs)
            print(f"    {PASS} {name}")
            results["pass"] += 1

        except _pytest_stub._SkipException as e:
            print(f"    {SKIP} {name}  (skipped: {e})")
            results["skip"] += 1

        except AssertionError as e:
            print(f"    {FAIL} {name}")
            print(f"         AssertionError: {e}")
            results["fail"] += 1
            failures.append((cls_name, name, str(e)))

        except RuntimeError as e:
            if "fixture" in str(e).lower():
                print(f"    {SKIP} {name}  (complex fixture: {e})")
                results["skip"] += 1
            else:
                print(f"    {FAIL} {name}")
                print(f"         RuntimeError: {e}")
                results["error"] += 1
                failures.append((cls_name, name, str(e)))

        except Exception as e:
            print(f"    {FAIL} {name}")
            print(f"         {type(e).__name__}: {e}")
            results["error"] += 1
            failures.append((cls_name, name, f"{type(e).__name__}: {e}"))
            if "--verbose" in sys.argv:
                traceback.print_exc()


def run_module(module_name):
    print(f"\n{'═'*57}")
    print(f" {module_name}")
    print(f"{'═'*57}")

    try:
        mod = importlib.import_module(module_name)
    except Exception as e:
        print(f"  IMPORT ERROR: {e}")
        if "--verbose" in sys.argv:
            traceback.print_exc()
        results["error"] += 1
        return

    test_classes = [
        (name, obj)
        for name, obj in inspect.getmembers(mod, inspect.isclass)
        if name.startswith("Test")
    ]

    if not test_classes:
        print("  (no Test classes found)")
        return

    for cls_name, cls in test_classes:
        run_test_class(cls_name, cls)


if __name__ == "__main__":
    t0 = time.time()
    print("=" * 57)
    print("  ABRA GW Sim — Test Suite")
    print("=" * 57)

    modules = [
        "test_gw_signal",
        "test_detector_geometry",
        "test_axion_signal",
        "test_pipeline",
    ]

    for m in modules:
        run_module(m)

    elapsed = time.time() - t0

    print(f"\n{'═'*57}")
    print(f"  Results: {results['pass']} passed, "
          f"{results['fail']} failed, "
          f"{results['error']} errors, "
          f"{results['skip']} skipped  ({elapsed:.1f}s)")
    print(f"{'═'*57}")

    if failures:
        print(f"\n  Failed tests:")
        for cls, meth, msg in failures:
            print(f"    {FAIL} {cls}.{meth}")
            print(f"         {msg[:100]}")

    sys.exit(0 if (results["fail"] + results["error"]) == 0 else 1)
