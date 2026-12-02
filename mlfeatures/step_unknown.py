"""Replace missing categorical levels with an explicit ``"unknown"`` level.

The *fit* half lives in `fit_unknown()` and the *apply* half in
`apply_unknown()`, both plain functions so the data-ops core can be
exercised on its own. `StepUnknown` wraps them in the
`Step` lifecycle so a `Recipe` can fit
and apply it.

Each selected categorical column has its null values recoded to a single
explicit level so that "missing" becomes a value a model can learn from rather
than a gap. Ports R ``recipes``' ``step_unknown``.

Recoded columns are returned as an ``Enum`` whose categories are the known
levels plus the ``unknown`` level, as R ``recipes`` returns a factor with an
added level. The declared ``unknown`` level is what lets a dummy or one-hot
step downstream create its indicator even when the training data had no nulls.

Deviation from R: a level never seen at fit time is recoded to ``unknown`` too,
not only a null. R's factor keeps an unseen level as it is, but an ``Enum``
cannot hold a value outside its categories, and an unseen level would otherwise
be the one row an encoder cannot place.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import narwhals.stable.v2 as nw

from mlfeatures import _frame
from mlfeatures._level_recode import sentinel_categories, warn_level_collision
from mlfeatures.step import Step
from mlfeatures.types import (
    _CATEGORICAL_DTYPES,  # pyright: ignore[reportPrivateUsage]
    AcceptedDtypes,
    ColSchema,
    Frame,
    Mode,
    SchemaInfo,
    Selector,
)

if TYPE_CHECKING:
    from typing_extensions import Self

__all__ = ["fit_unknown", "apply_unknown", "StepUnknown"]

#: Default level used to replace missing categorical values.
DEFAULT_UNKNOWN_LEVEL = "unknown"


def fit_unknown(
    selected: Frame,
    new_level: str = DEFAULT_UNKNOWN_LEVEL,
) -> dict[str, list[str]]:
    """Record, per column, the levels that count as known, and check for collisions.

    Parameters
    ----------
    selected:
        A narwhals DataFrame whose columns are all categorical-like. Passed in
        by the step's ``fit()`` method after selector resolution.
    new_level:
        The level that null and unseen values will be recoded to. Default
        ``"unknown"``.

    Returns
    -------
    dict[str, list[str]]: a mapping from every column of ``selected`` to its
    known levels: the categories an ``Enum`` column declares, or otherwise the
    sorted distinct non-null values. Every column is present (not only those
    with nulls in the training data), because the known set also decides the
    fate of levels *unseen* at fit time: `apply_unknown()` recodes those to
    ``new_level`` too, guaranteeing train/serve parity.

    A `UserWarning` is emitted if ``new_level`` already appears as a value
    in any column, since recoding would then merge genuine samples into the
    "unknown" bucket.
    """
    collisions = [
        col
        for col in selected.columns
        if bool((selected[col].cast(nw.String) == new_level).any())
    ]
    warn_level_collision(new_level, collisions, merges="recoded nulls")
    return {col: _frame.column_levels(selected, col) for col in selected.columns}


def apply_unknown(
    selected: Frame,
    levels: dict[str, list[str]],
    new_level: str = DEFAULT_UNKNOWN_LEVEL,
) -> Frame:
    """Recode null and unseen values in ``levels``' columns to ``new_level``.

    Parameters
    ----------
    selected:
        A narwhals DataFrame to recode.
    levels:
        The ``{column: known levels}`` mapping returned by `fit_unknown()`. Any
        column of ``selected`` not present as a key is passed through untouched.
    new_level:
        The level that nulls and unseen levels are recoded to. Default
        ``"unknown"``.

    Returns
    -------
    narwhals.DataFrame: the input data frame with each mapped column cast to an
    ``Enum`` of its known levels plus ``new_level`` (last), every null and every
    level outside the known set replaced by ``new_level``. Column names, order,
    and structure are unchanged.
    """
    # Recode with an explicit ``is_null`` mask rather than casting first and
    # relying on ``fill_null``: older polars (resolved on Python 3.10) casts
    # null to the literal string ``"None"`` instead of preserving it as null,
    # which would leave nothing for ``fill_null`` to replace. Every value that
    # reaches the ``Enum`` cast is a known level or ``new_level``, so the cast
    # cannot fail (polars raises, pandas would silently null, on a stray value).
    exprs = [
        nw.when(~nw.col(col).is_null() & nw.col(col).cast(nw.String).is_in(known))
        .then(nw.col(col).cast(nw.String))
        .otherwise(nw.lit(new_level))
        .cast(nw.Enum(sentinel_categories(known, new_level)))
        .alias(col)
        for col, known in levels.items()
    ]
    return selected.with_columns(*exprs)


class StepUnknown(Step):
    """Recode missing categorical levels to an explicit ``"unknown"`` level.

    Each selected categorical column has its nulls replaced in place by
    ``new_level``. Levels that never appeared during fitting are recoded to
    ``new_level`` as well, so new data can never introduce a level the rest of
    the recipe has not seen. The ``new_level`` level is declared on the result
    even when the training data had no nulls, so a dummy step after it always
    has an indicator for it. To also pool infrequent levels, see `StepOther`.

    See [Simple Imputation](https://feaz-book.com/missing-simple) in *Feature
    Engineering A to Z* for background on this technique.

    See [Arguments shared across steps](../user-guide/common-step-arguments.qmd)
    for the arguments this step shares with the others.

    Parameters
    ----------
    columns
        Columns to recode. Accepts a single column name, a list of names, a
        mlfeatures selector such as ``Selectors.nominal_features()`` (see
        `Selectors` for the full set), or a narwhals or polars selector
        (``narwhals.selectors.string()``, ``polars.selectors.string()``).
        Selectors are resolved against the data frame's schema when the recipe is
        fitted, so the same selector works on any backend. Only categorical
        columns (string, categorical, and enum) are meaningful here.
    new_level
        The level that replaces nulls and unseen levels. Default ``"unknown"``.
        A `UserWarning` is emitted if a selected column already contains this
        level, since the recoded rows then become indistinguishable from real
        ones.
    id
        Stable step identifier. Defaults to ``"unknown"``; a second step of
        this type in the same recipe becomes ``"unknown_2"``, and passing an
        ``id`` already used in the recipe is an error.

    Examples
    --------
    Nulls in the selected column are recoded in place to an explicit
    ``"unknown"`` level:

    ```{python}
    #| echo: false
    #| output: false
    import pandas as pd
    from mlfeatures import Recipe, StepDummy, StepUnknown
    from mlfeatures import Selectors as s
    ```

    ```{python}
    df = pd.DataFrame(
        {"city": pd.Series(["NYC", "LA", "NYC", None], dtype="category")}
    )
    df
    ```

    Specifying the step touches no data:

    ```{python}
    recipe = Recipe().add(StepUnknown(s.nominal_features()))
    recipe
    ```

    `fit()` records the levels each column is known to have:

    ```{python}
    fitted = recipe.fit(df)
    fitted
    ```

    `transform()` recodes the nulls in place:

    ```{python}
    fitted.transform(df)
    ```

    A level the step never saw is recoded too, and ``"unknown"`` exists even
    though the training data had no nulls, so a dummy step after it always has
    an ``unknown`` indicator:

    ```{python}
    df_complete = pd.DataFrame({"city": ["NYC", "LA", "NYC", "LA"]})
    recipe = (
        Recipe()
        .add(StepUnknown(s.nominal_features()))
        .add(StepDummy(s.nominal_features()))
    )
    fitted = recipe.fit(df_complete)
    fitted.transform(pd.DataFrame({"city": ["NYC", None, "Reno"]}))
    ```

    ``new_level`` names the added level:

    ```{python}
    recipe = Recipe().add(StepUnknown(s.nominal_features(), new_level="missing"))
    fitted = recipe.fit(df)
    fitted.transform(df)
    ```
    """

    mode = Mode.ONE_TO_ONE

    #: Populated by ``fit()``: {column: known levels} over the selection.
    _estimates: dict[str, list[str]] | None

    def __init__(
        self,
        columns: Selector,
        *,
        new_level: str = DEFAULT_UNKNOWN_LEVEL,
        id: str | None = None,
    ):
        self.columns = columns
        self.new_level = new_level
        super().__init__(id, "unknown")

    def fit(self, training_data: Frame, info: SchemaInfo) -> "Self":
        """Resolve the columns to recode and check for level collisions."""
        selected = _frame.select(
            training_data, self.columns, info.roles, info.lineage, info.producing_steps
        )
        self._estimates = fit_unknown(selected, self.new_level)
        dtypes = {name: str(dt) for name, dt in _frame.dtypes(selected).items()}
        self._schema_in = ColSchema(columns=selected.columns, dtypes=dtypes)
        return self

    def transform(self, new_data: Frame) -> Frame:
        """Recode nulls and unseen levels to ``new_level``. Never re-estimates."""
        if self._estimates is None:
            raise RuntimeError("StepUnknown.transform() called before fit()")
        return apply_unknown(new_data, self._estimates, self.new_level)

    def schema_in(self) -> ColSchema:
        """Schema of the columns this step consumed. Known after ``fit()``."""
        if self._schema_in is None:
            raise RuntimeError("StepUnknown.schema_in() called before fit()")
        return self._schema_in

    def schema_out(self) -> ColSchema:
        """Schema of the produced columns: same names, each recoded to an ``Enum``."""
        if self._schema_in is None or self._estimates is None:
            raise RuntimeError("StepUnknown.schema_out() called before fit()")
        dtypes = {
            col: str(nw.Enum(sentinel_categories(self._estimates[col], self.new_level)))
            for col in self._schema_in.columns
        }
        return ColSchema(columns=self._schema_in.columns, dtypes=dtypes)

    def accepts_dtypes(self) -> AcceptedDtypes:
        """Recoding missing levels is only meaningful on categorical columns."""
        return set(_CATEGORICAL_DTYPES)

    @property
    def produces_sparse(self) -> bool:
        """``step_unknown`` never produces sparse output."""
        return False
