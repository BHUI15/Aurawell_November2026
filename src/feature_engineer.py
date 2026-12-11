import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# feature added 2026 Dec 12

# By putting (BaseEstimator, TransformerMixin) in the parentheses, our class
# "inherits" behaviors from Scikit-Learn. This means Scikit-Learn will recognize
# our custom class as a valid piece of a machine learning pipeline. 

class FeatureEngineer(BaseEstimator, TransformerMixin):
    # __init__ is the "constructor". It runs exactly once when we create a new
    # instance of this class. It's where we set up the initial configuration.
    def __init__(self, drop_user_id=True, drop_sleep_hours=True):
        # We attach these settings to 'self' so the object "remembers" them
        # later when it's time to run the transform() method.
        self.drop_user_id = drop_user_id
        self.drop_sleep_hours = drop_sleep_hours

    # The 'fit' method is where the model "learns" from the data.
    # For a simple feature engineer, we don't need to learn anything complex,
    # but we must include 'self' as the first parameter in all class methods!
    def fit(self, X, y=None):
        # We save the incoming column names to 'self' so we can reference them later.
        self.feature_names_in_ = X.columns.to_numpy()
        # Scikit-Learn requires fit() to return the object itself (self).
        return self

    # The 'transform' method is where the actual data manipulation happens.
    def transform(self, X):
        X_engineered = X.copy()

        if "date" in X_engineered.columns:
            date_series = pd.to_datetime(X_engineered["date"], errors="coerce")
            # TODO:
            X_engineered["is_weekend"] = (
                (date_series.dt.dayofweek >= 5).fillna(False).astype(int)
            )
            X_engineered = X_engineered.drop(columns=["date"])

        # Notice how we use 'self.drop_user_id'? We are accessing the
        # configuration we saved back when __init__ ran!
        if self.drop_user_id and "user_id" in X_engineered.columns:
            X_engineered = X_engineered.drop(columns=["user_id"])

        if self.drop_sleep_hours and "sleep_hours" in X_engineered.columns:
            X_engineered = X_engineered.drop(columns=["sleep_hours"])

        return X_engineered

    def get_feature_names_out(self, input_features=None):
        # We must explicitly tell Scikit-Learn which columns we dropped and added.
        # This helps the pipeline keep track of data as it changes shape.
        features = (
            list(input_features)
            if input_features is not None
            else list(self.feature_names_in_)
        )

        if "date" in features:
            features.remove("date")
            features.append("is_weekend")

        if self.drop_user_id and "user_id" in features:
            features.remove("user_id")

        if self.drop_sleep_hours and "sleep_hours" in features:
            features.remove("sleep_hours")

        return np.array(features, dtype=object)
