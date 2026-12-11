import pandas as pd
import pytest

from src.feature_engineer import FeatureEngineer


# A "fixture" is a way to provide consistent, repeatable baseline
# data for your tests. Instead of creating this DataFrame in every single test,
# we create it once here.
@pytest.fixture
def raw_data():
    """Provides a raw DataFrame for testing feature engineering."""
    return pd.DataFrame(
        {
            "user_id": ["user_1", "user_2"],
            "date": ["2024-03-01", "2024-03-02"],  # Friday and Saturday
            "sleep_hours": [7.5, 8.0],
            "steps": [5000, 10000],
        }
    )


# Notice how 'raw_data' is passed as an argument to the test?
# Pytest sees this, looks for a fixture named 'raw_data', and injects the data!
def test_feature_engineer_weekend_logic(raw_data):
    """Verify that 'is_weekend' is correctly calculated and 'date' is dropped."""
    # 1. ARRANGE: Set up the object we want to test.
    engineer = FeatureEngineer()

    # 2. ACT: Actually run the code we are trying to test.
    engineered_df = engineer.fit_transform(raw_data)

    # 3. ASSERT: Check if the reality matches our expectations.
    # 2024-03-01 is Friday (0), 2024-03-02 is Saturday (1)
    assert engineered_df.loc[0, "is_weekend"] == 0
    assert engineered_df.loc[1, "is_weekend"] == 1
    assert "date" not in engineered_df.columns


def test_feature_engineer_column_dropping(raw_data):
    """Ensure user_id and sleep_hours are dropped when specified."""
    # We are testing the __init__ configuration here!
    engineer = FeatureEngineer(drop_user_id=True, drop_sleep_hours=True)
    engineered_df = engineer.fit_transform(raw_data)

    assert "user_id" not in engineered_df.columns
    assert "sleep_hours" not in engineered_df.columns
    assert "steps" in engineered_df.columns


def test_feature_engineer_retains_columns(raw_data):
    """Ensure columns are kept if drop flags are False."""
    engineer = FeatureEngineer(drop_user_id=False, drop_sleep_hours=False)
    engineered_df = engineer.fit_transform(raw_data)

    assert "user_id" in engineered_df.columns
    assert "sleep_hours" in engineered_df.columns


def test_feature_engineer_get_feature_names_out(raw_data):
    """Verify that get_feature_names_out matches the actual transformed columns."""
    engineer = FeatureEngineer(drop_user_id=True, drop_sleep_hours=True)
    engineer.fit(raw_data)

    expected_features = ["steps", "is_weekend"]
    actual_features = list(engineer.get_feature_names_out())

    # We use sorted() because sometimes sets/lists return items in different orders,
    # and we only care that the *contents* match, not the sequence.
    assert sorted(actual_features) == sorted(expected_features)
