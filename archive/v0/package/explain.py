"""What does the judge look at? SHAP attributions and partial dependence for LightGBM judges."""
import numpy as np
import pandas as pd
from sklearn.inspection import partial_dependence

from .features import feature_groups


def shap_values(model, X: pd.DataFrame) -> pd.DataFrame:
    """Exact TreeSHAP contributions (log-odds for classifiers), one column per feature."""
    contrib = model.booster_.predict(X, pred_contrib=True)
    return pd.DataFrame(contrib[:, :-1], index=X.index, columns=X.columns)


def importance_table(shap: pd.DataFrame, cfg=None) -> pd.DataFrame:
    """Mean |SHAP| per feature with its group, sorted."""
    groups = feature_groups() if cfg is None else feature_groups(cfg)
    owner = {f: g for g, fs in groups.items() for f in fs}
    imp = shap.abs().mean().rename("mean_abs_shap").to_frame()
    imp["group"] = [owner.get(f, "?") for f in imp.index]
    return imp.sort_values("mean_abs_shap", ascending=False)


def group_importance(shap: pd.DataFrame, cfg=None) -> pd.Series:
    """Mean |sum of SHAP within a group|: the group's joint contribution per row."""
    groups = feature_groups() if cfg is None else feature_groups(cfg)
    out = {g: shap[[f for f in fs if f in shap]].sum(1).abs().mean()
           for g, fs in groups.items() if any(f in shap for f in fs)}
    return pd.Series(out).sort_values(ascending=False)


def pdp(model, X: pd.DataFrame, feature: str, grid: int = 30, q=(0.02, 0.98)) -> pd.DataFrame:
    """Partial dependence on the central quantile range of the feature."""
    X = X.astype("float64")
    lo, hi = X[feature].quantile(list(q))
    values = np.linspace(lo, hi, grid)
    res = partial_dependence(model, X, [feature], grid_resolution=grid,
                             custom_values={feature: values}, kind="average")
    return pd.DataFrame({feature: res["grid_values"][0], "pd": res["average"][0]})
