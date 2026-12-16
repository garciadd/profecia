"""CPU RandomForestRegressor factory; predictor vector to scalar target.
CV and final-training orchestration live in training/workflow.py. See docs/training.md."""
from sklearn.ensemble import RandomForestRegressor


def build_rf(random_state=42, **kwargs):
    defaults = dict(n_estimators=200, max_depth=None, min_samples_split=2,
                    min_samples_leaf=1, max_features='sqrt', n_jobs=-1,
                    random_state=random_state)
    defaults.update(kwargs)
    return RandomForestRegressor(**defaults)
