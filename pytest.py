"""
pytest.py — Minimal pytest stub (no installation required).

Provides just enough of the pytest API for our test files to run
under the plain-Python runner (run_tests.py).
"""

import contextlib
import math


class _Approx:
    """Simple approximate equality (like pytest.approx)."""
    def __init__(self, expected, rel=None, abs=None):
        self.expected = expected
        self.rel_tol  = rel  if rel  is not None else 1e-6
        self.abs_tol  = abs  if abs  is not None else 1e-12

    def __eq__(self, other):
        if math.isfinite(self.expected):
            return (abs(other - self.expected)
                    <= max(self.abs_tol, self.rel_tol * abs(self.expected)))
        return other == self.expected

    def __repr__(self):
        return f"approx({self.expected!r})"


def approx(expected, rel=None, abs=None, nan_ok=False):
    return _Approx(expected, rel=rel, abs=abs)


@contextlib.contextmanager
def raises(exc_types, match=None):
    if not isinstance(exc_types, tuple):
        exc_types = (exc_types,)
    try:
        yield
    except exc_types:
        return
    except Exception as e:
        raise AssertionError(
            f"Expected one of {exc_types} but got {type(e).__name__}: {e}"
        )
    raise AssertionError(f"Expected one of {exc_types} but no exception was raised")


def skip(reason=""):
    raise _SkipException(reason)


class _SkipException(Exception):
    """Used to signal a test should be skipped."""
    pass


class fixture:
    """No-op fixture decorator — ignored by our runner."""
    def __init__(self, func=None, **kwargs):
        self.func = func

    def __call__(self, *args, **kwargs):
        if self.func is not None:
            return self.func(*args, **kwargs)

    def __get__(self, obj, objtype=None):
        if obj is None:
            return self
        return self.func.__get__(obj, objtype)


def mark():
    pass


mark.parametrize = lambda *a, **kw: (lambda f: f)
mark.skip = lambda *a, **kw: (lambda f: f)
mark.xfail = lambda *a, **kw: (lambda f: f)
