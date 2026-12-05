import pytest

from heart.data import FEATURES, load_data, validate


def test_schema_and_target():
    df = load_data()
    assert list(df.columns) == [*FEATURES, "target"]
    assert set(df["target"]) == {0, 1}
    assert len(df) >= 300


def test_missing_values_are_limited():
    assert load_data()[FEATURES].isna().mean().max() < 0.05


def test_out_of_range_is_rejected():
    df = load_data()
    df.loc[0, "age"] = 500
    with pytest.raises(ValueError):
        validate(df)


def test_split_is_reproducible(splits):
    from heart.data import split

    assert splits[0].index.equals(split(load_data())[0].index)
