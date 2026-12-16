"""One-result report defaults shared by the three visualization notebooks.

This helper selects saved predictions only. It never fits or loads a model.
Advanced analysis options remain available as explicit dictionary overrides.
"""
from .saved import SavedEvaluationSession, load_analysis_config

REPORT_DEFAULTS = {"max_years": 5, "year_selection": "best_worst", "show_baselines": True}


def individual_report(prediction_dir, *, save_figures=False, analysis=None,
                      storage=None, report=None):
    """Prepare one saved-prediction session with the notebooks' existing defaults.

    Parameters
    ----------
    prediction_dir : str or pathlib.Path
        Directory containing prediction.json and predictions.parquet.
    save_figures : bool
        Save displayed figures next to their owning results.
    analysis : dict, optional
        Overrides of load_analysis_config's analysis keys. Bootstrap is disabled
        by default for quick inspection; all other scientific defaults are kept.
    storage : dict, optional
        Overrides of use_tmp_storage and tmp_storage. Default: independent local
        workspace /srv/tmp_analysis, with the existing storage fallback behavior.
    report : dict, optional
        max_years (positive integer), year_selection (best_worst/even), and
        show_baselines (bool). These affect presentation, not fitted models.
    """
    if not isinstance(save_figures, bool):
        raise TypeError("save_figures must be a boolean")
    options = dict(bootstrap_repeats=0)
    valid = load_analysis_config({})["analysis"]
    for field, values, allowed in [
        ("analysis", analysis, valid),
        ("storage", storage, {"use_tmp_storage", "tmp_storage"}),
        ("report", report, REPORT_DEFAULTS),
    ]:
        if values is not None:
            if not isinstance(values, dict):
                raise TypeError(f"{field} must be a dictionary")
            unknown = set(values) - set(allowed)
            if unknown:
                raise ValueError(f"Unknown {field} options: {sorted(unknown)}")
    options.update(analysis or {})
    presentation = {**REPORT_DEFAULTS, **(report or {})}
    if isinstance(presentation["max_years"], bool) or not isinstance(presentation["max_years"], int) or presentation["max_years"] < 1:
        raise ValueError("report.max_years must be a positive integer")
    if presentation["year_selection"] not in ("best_worst", "even"):
        raise ValueError("report.year_selection must be best_worst or even")
    if not isinstance(presentation["show_baselines"], bool):
        raise TypeError("report.show_baselines must be a boolean")
    settings = {
        "analysis": options,
        "display": {"save_figures": save_figures},
        "storage": {"use_tmp_storage": True, "tmp_storage": "/srv/tmp_analysis", **(storage or {})},
    }
    session = SavedEvaluationSession([prediction_dir], settings, name="individual")
    session.config["report"] = presentation
    return session
