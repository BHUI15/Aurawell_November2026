import numpy as np
import pandas as pd
import pytest

from src.data_cleaner import TelemetryCleaner


@pytest.fixture
def sample_data() -> pd.DataFrame:
    """Provides sample DataFrame for testing."""
    return pd.DataFrame(
        {
            "steps": [10000, -5000],
            "sleep_hours": [8, 25],
            "sleep_score": [80, 105],
            "heart_rate_avg": [70, 250],
            "activity_level": [" active ", "MODERATE"],
        }
    )


def test_telemetry_cleaner_preserves_columns(sample_data: pd.DataFrame):
    """Test that the transformer keeps the correct columns."""
    cleaner = TelemetryCleaner()
    cleaner.fit(sample_data)
    transformed_df = cleaner.transform(sample_data)

    expected_columns = [
        "steps",
        "sleep_hours",
        "sleep_score",
        "heart_rate_avg",
        "activity_level",
    ]
    assert list(transformed_df.columns) == expected_columns


# @pytest.mark.parametrize is like a 'for' loop for your tests.
# Instead of writing 6 separate test functions for these edge cases, we define
# the inputs and expected outputs in a list, and Pytest runs the test 6 times!
@pytest.mark.parametrize(
    "column, index, expected_value",
    [
        ("steps", 1, 5000),  # Test absolute value logic
        ("sleep_hours", 1, np.nan),  # Test max boundary logic (25 > 24)
        ("sleep_score", 1, np.nan),  # Test max boundary logic (105 > 100)
        ("heart_rate_avg", 1, np.nan),  # Test max boundary logic (250 > 200)
        ("activity_level", 0, "Active"),  # Test string stripping and title casing
        ("activity_level", 1, "Moderate"),  # Test title casing
    ],
)
def test_telemetry_cleaner_logic(sample_data, column, index, expected_value):
    """Test cleaning logic for specific columns and edge cases."""
    cleaner = TelemetryCleaner()
    cleaner.fit(sample_data)
    transformed_df = cleaner.transform(sample_data)

    actual_value = transformed_df.loc[index, column]

    # NaNs (Not a Number) are tricky. In Python, np.nan == np.nan actually
    # evaluates to False! So we must use pd.isna() to check for missing values.
    if pd.isna(expected_value):
        assert pd.isna(actual_value)
    else:
        assert actual_value == expected_value


def test_telemetry_cleaner_handles_nans_in_activity():
    """Verify that activity_level handles input NaNs correctly."""
    df = pd.DataFrame({"activity_level": ["active", np.nan]})
    cleaner = TelemetryCleaner()
    cleaner.fit(df)
    transformed_df = cleaner.transform(df)

    assert transformed_df.loc[0, "activity_level"] == "Active"
    assert pd.isna(transformed_df.loc[1, "activity_level"])


def test_telemetry_cleaner_validation():
    """Ensure cleaner raises TypeError on non-DataFrame input."""
    cleaner = TelemetryCleaner()

    # We use pytest.raises to assert that bad code behaves badly in the *right way*.
    # Here, we expect our defensive programming (from the class) to raise a TypeError.
    with pytest.raises(TypeError):
        cleaner.fit([1, 2, 3])

    with pytest.raises(TypeError):
        cleaner.transform("not a dataframe")
