"""Shared helpers for `StepUnknown` and `StepOther`.

Both steps recode categorical values to a caller-chosen sentinel level and
warn if that sentinel already exists among a column's real values, since
recoding would otherwise merge genuine samples into the sentinel bucket. The
warning differs only in the noun describing what gets merged in (recoded
nulls vs. pooled levels); this module holds the shared message.

Both steps also return an ``Enum`` column whose categories include the
sentinel, so the encoders downstream see the level whether or not any training
row carries it; this module holds the shared category list.

Not part of the public API: only `mlfeatures.step_unknown` and `mlfeatures.step_other`
import from here.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable


def warn_level_collision(level: str, collisions: list[str], *, merges: str) -> None:
    """Warn that ``level`` already exists as a value in ``collisions``' columns.

    A no-op when ``collisions`` is empty. ``merges`` names what will be
    merged into the existing level (e.g. ``"recoded nulls"``,
    ``"pooled levels"``).
    """
    if not collisions:
        return
    warnings.warn(
        f"the level {level!r} already exists in {len(collisions)} column(s); "
        f"{merges} will be merged with it: {collisions!r}",
        stacklevel=3,
    )


def sentinel_categories(levels: Iterable[str], sentinel: str) -> list[str]:
    """The ``Enum`` categories for a recoded column: ``levels`` then ``sentinel``.

    The sentinel always goes last, so it reads as an appendix to the real levels
    and an encoder that drops the first level keeps it. If ``sentinel`` is
    already one of ``levels`` (a collision, which the steps warn about) it moves
    to the end rather than appearing twice, since an ``Enum`` cannot repeat a
    category.
    """
    categories = [level for level in levels if level != sentinel]
    categories.append(sentinel)
    return categories
