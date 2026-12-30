"""Refusals and exit statuses of every command.

A refusal says why and, when the library knows it, the one change that unblocks it. Commands print it as two lines
instead of a traceback and exit with its status, so a script can tell bad input from a machine limit.
"""

from __future__ import annotations

import sys
from typing import Callable

#: The command did what it was asked.
OK = 0
#: An unexpected error (a bug), the status an uncaught Python exception leaves.
ERROR = 1
#: The input was refused: a method, setting or flag. The same command fails until the input changes.
USAGE = 2
#: The machine was refused: a GPU, its memory, a package. The same command works once the machine changes.
ENVIRONMENT = 3

ERROR_LINE = "error: "
FIX_LINE = "fix:   "


class Refused(ValueError):
    """A method, setting or target combination that will not run. ``fix``: the change that unblocks it."""

    def __init__(self, why: str, fix: str = "", *, code: int = USAGE) -> None:
        super().__init__(why)
        self.fix, self.code = fix, code


def refusal(exc: Refused) -> str:
    return ERROR_LINE + str(exc) + (f"\n{FIX_LINE}{exc.fix}" if exc.fix else "")


def run(main: Callable[[], object]) -> None:
    """Run a command's ``main``; a refusal prints its two lines and exits with its status."""
    try:
        main()
    except Refused as exc:
        print(refusal(exc), file=sys.stderr)
        sys.exit(exc.code)


__all__ = ["ENVIRONMENT", "ERROR", "OK", "USAGE", "Refused", "refusal", "run"]
