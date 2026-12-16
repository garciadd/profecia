"""CPU HistGradientBoostingRegressor factory with explicit external validation.
Boosting rounds are not neural epochs. See docs/training.md."""
from sklearn.ensemble import HistGradientBoostingRegressor


def build_hgb(random_state=42, **kwargs):
    defaults = dict(loss='squared_error', learning_rate=0.1, max_iter=200,
                    max_depth=None, min_samples_leaf=20, random_state=random_state)
    defaults.update(kwargs)
    return HistGradientBoostingRegressor(**defaults)
