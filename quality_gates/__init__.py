"""Vishvkrit task quality gate checker.

Substantive gate logic for task validation and trace checking.
The package can be run with `python -m quality_gates`.
"""

from .runner import run_check

__all__ = ["run_check"]
