"""End-to-end lifecycle tests for StepUnknown: Recipe -> fit -> transform.

Exercises the full vertical slice (Recipe driver + StepUnknown + narwhals frame
boundary) on both pandas and polars to confirm the pipeline is backend-agnostic.
"""

from __future__ import annotations

import warnings

import narwhals.stable.v2 as nw
import pandas as pd
import polars as pl
import pytest
from syrupy.assertion import SnapshotAssertion

from mlfeatures import (
    Mode,
    Recipe,
    SchemaInfo,
    StepDummy,
    StepOneHot,
    StepOther,
    StepUnknown,
)


def _data() -> dict[str, list[str | None]]:
    return {
        "color": ["red", "blue", None, "red"],
        "size": ["s", None, "m", "l"],
    }


class TestEndToEnd:
    def test_pandas_recodes_nulls(self) -> None:
        df = pd.DataFrame(_data())
        out = Recipe(steps=[StepUnknown(["color", "size"])]).fit(df).transform(df)
        assert isinstance(out, pd.DataFrame)
        assert out["color"].tolist() == ["red", "blue", "unknown", "red"]
        assert out["size"].tolist() == ["s", "unknown", "m", "l"]

    def test_polars_recodes_nulls(self) -> None:
        df = pl.DataFrame(_data())
        out = Recipe().add(StepUnknown(["color", "size"])).fit(df).transform(df)
        assert isinstance(out, pl.DataFrame)
        assert out["color"].to_list() == ["red", "blue", "unknown", "red"]

    def test_unselected_columns_pass_through(self) -> None:
        df = pd.DataFrame(_data())
        out = Recipe(steps=[StepUnknown(["color"])]).fit(df).transform(df)
        # "size" not selected -> its null is left as a null (NaN/None).
        assert out["color"].tolist() == ["red", "blue", "unknown", "red"]
        assert out["size"].isna().tolist() == [False, True, False, False]

    def test_custom_level_through_recipe(self) -> None:
        df = pd.DataFrame(_data())
        recipe = Recipe(steps=[StepUnknown(["color"], new_level="MISSING")])
        out = recipe.fit(df).transform(df)
        assert out["color"].tolist() == ["red", "blue", "MISSING", "red"]

    def test_transform_uses_fit_columns_on_new_data(self) -> None:
        train = pd.DataFrame({"color": ["red", "blue"]})  # no nulls at fit
        fitted = Recipe(steps=[StepUnknown(["color"])]).fit(train)
        new = pd.DataFrame({"color": ["red", None]})  # null appears at transform
        out = fitted.transform(new)
        assert out["color"].tolist() == ["red", "unknown"]

    def test_categorical_input_recoded(self) -> None:
        df = pd.DataFrame({"c": pd.Categorical(["x", None, "x"])})
        out = Recipe(steps=[StepUnknown(["c"])]).fit(df).transform(df)
        assert out["c"].tolist() == ["x", "unknown", "x"]

    def test_collision_warns_through_recipe(self, snapshot: SnapshotAssertion) -> None:
        df = pd.DataFrame({"c": ["a", "unknown", None]})
        with pytest.warns(UserWarning) as record:
            Recipe(steps=[StepUnknown(["c"])]).fit(df)
        assert str(record[0].message) == snapshot

    def test_trained_flag_set_by_recipe(self) -> None:
        fitted = Recipe(steps=[StepUnknown(["color"])]).fit(pd.DataFrame(_data()))
        assert all(step.trained for step in fitted.steps)


class TestIndicatorsDownstream:
    """``unknown`` is declared, so encoders always make its indicator."""

    @pytest.mark.parametrize("encoder", [StepDummy, StepOneHot])
    @pytest.mark.parametrize("make", [pd.DataFrame, pl.DataFrame])
    def test_unknown_indicator_exists_when_training_has_no_nulls(
        self, encoder: type[StepDummy] | type[StepOneHot], make: type
    ) -> None:
        # The cross-validation shape: the one null lives only in held-out data.
        train = make({"c": ["x", "y", "x", "y"]})
        held_out = make({"c": ["x", None]})
        recipe = Recipe().add(StepUnknown(["c"])).add(encoder(["c"]))
        fitted = recipe.fit(train)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = fitted.transform(held_out)
        assert "c_unknown" in list(out.columns)
        assert list(out["c_unknown"]) == [0, 1]

    @pytest.mark.parametrize("encoder", [StepDummy, StepOneHot])
    def test_unseen_non_null_level_gets_unknown_indicator(
        self, encoder: type[StepDummy] | type[StepOneHot]
    ) -> None:
        train = pd.DataFrame({"c": ["x", "y", "x", "y"]})
        new = pd.DataFrame({"c": ["x", "Divorced"]})
        fitted = Recipe().add(StepUnknown(["c"])).add(encoder(["c"])).fit(train)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = fitted.transform(new)
        assert list(out["c_unknown"]) == [0, 1]
        assert not out.isna().to_numpy().any()

    def test_indicator_columns_identical_with_and_without_training_nulls(
        self,
    ) -> None:
        with_nulls = pd.DataFrame({"c": ["x", "y", None, "y"]})
        without = pd.DataFrame({"c": ["x", "y", "x", "y"]})
        recipe = Recipe().add(StepUnknown(["c"])).add(StepDummy(["c"]))
        cols_a = list(recipe.fit(with_nulls).transform(with_nulls).columns)
        cols_b = list(recipe.fit(without).transform(without).columns)
        assert cols_a == cols_b

    def test_chained_into_step_other(self) -> None:
        df = pl.DataFrame({"c": ["x", "x", "x", "y", None]})
        recipe = (
            Recipe()
            .add(StepUnknown(["c"]))
            .add(StepOther(["c"], threshold=0.3))
            .add(StepDummy(["c"]))
        )
        out = recipe.fit(df).transform(df)
        assert out.shape[0] == 5
        assert "c_other" in out.columns

    def test_output_is_enum_for_chaining(self) -> None:
        df = pl.DataFrame({"c": ["x", "y", None]})
        out = Recipe().add(StepUnknown(["c"])).fit(df).transform(df)
        assert out.schema["c"] == pl.Enum(["x", "y", "unknown"])


class TestStepUnknownUnit:
    def test_mode_is_one_to_one(self) -> None:
        assert StepUnknown(["c"]).mode is Mode.ONE_TO_ONE

    def test_default_id(self) -> None:
        assert StepUnknown(["c"]).id == "unknown"

    def test_explicit_id(self) -> None:
        assert StepUnknown(["c"], id="fill_na").id == "fill_na"

    def test_fit_returns_self(self) -> None:
        step = StepUnknown(["color"])
        fitted = step.fit(nw.from_native(pd.DataFrame(_data())), SchemaInfo())
        assert fitted is step

    def test_transform_before_fit_raises(self) -> None:
        with pytest.raises(RuntimeError):
            StepUnknown(["color"]).transform(nw.from_native(pd.DataFrame(_data())))

    def test_schema_in_before_fit_raises(self) -> None:
        with pytest.raises(RuntimeError):
            StepUnknown(["color"]).schema_in()

    def test_accepts_categorical_dtypes(self) -> None:
        accepted = StepUnknown(["c"]).accepts_dtypes()
        assert nw.String in accepted
        assert nw.Categorical in accepted
        assert nw.Enum in accepted
        assert nw.Float64 not in accepted

    def test_schema_out_marks_recoded_columns_enum(self) -> None:
        step = StepUnknown(["color", "size"])
        step.fit(nw.from_native(pd.DataFrame(_data())), SchemaInfo())
        assert step.schema_out().dtypes["color"] == str(
            nw.Enum(["blue", "red", "unknown"])
        )

    def test_schema_out_preserves_multi_column_order(self) -> None:
        step = StepUnknown(["color", "size"])
        step.fit(nw.from_native(pd.DataFrame(_data())), SchemaInfo())
        so = step.schema_out()
        assert so.columns == ["color", "size"]
        assert so.dtypes == {
            "color": str(nw.Enum(["blue", "red", "unknown"])),
            "size": str(nw.Enum(["l", "m", "s", "unknown"])),
        }

    def test_schema_out_before_fit_raises(self) -> None:
        with pytest.raises(RuntimeError):
            StepUnknown(["color"]).schema_out()

    def test_not_sparse(self) -> None:
        assert StepUnknown(["c"]).produces_sparse is False
