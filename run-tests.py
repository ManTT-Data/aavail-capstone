#!/usr/bin/env python
"""
Unified unit-test runner executing all API, Model, and Logging test suites
with a single command (`python run-tests.py`).
"""

import os
import sys
import unittest

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)


def main() -> int:
    loader = unittest.TestLoader()
    suite = loader.discover(
        start_dir=os.path.join(BASE_DIR, "unittests"),
        pattern="test_*.py",
        top_level_dir=BASE_DIR,
    )
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
