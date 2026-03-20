from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path
from typing import Any, Optional, Literal
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import Normalize
from matplotlib.patches import Patch

import pymc as pm
import arviz as az
from arviz import InferenceData

from scipy.cluster.hierarchy import linkage, dendrogram, leaves_list, fcluster, set_link_color_palette
from scipy.spatial.distance import squareform

@dataclass
class BayesStatsConfig:
    # --- long df columns ---
    edp_col: str = "edp"            # assumes already log(EDP)
    tier_col: str = "Tier"
    case_col: str = "Case"
    station_col: str = "sta"
    runkey_col: str = "runkey"  
    rupture_col: str | None = None
    tiercase_col: str = "TierCase"

    # --- reference ---
    ref_tiercase: str = "4D"

    # --- default TierCase subset for plots/tables (optional) ---
    plot_tiercases: list[str] | None = None
    require_ref_in_subset: bool = False

    # --- priors ---
    prior_sigma_intercept: float = 10.0
    prior_sigma_fe: float = 5.0
    prior_sigma_run: float = 5.0
    prior_sigma_eps: float = 5.0
    prior_sigma_station: float = 3.0
    prior_sigma_rup: float = 5.0

    # StudentT
    use_student_t: bool = True
    nu_prior_scale: float = 10.0

    # sampling
    draws: int = 1000
    tune: int = 1000
    chains: int = 4
    target_accept: float = 0.92
    seed: int = 123
    max_treedepth: int = 12

    # intervals
    ci_lo: float = 0.05
    ci_hi: float = 0.95

    # Plot style
    fontsize: float = 7.50
    show: bool = True
    save_dpi: int = 300
    plot_name_prefix: str = ""
    save_plots: bool = True
    
def _apply_plot_style(fontsize: float) -> None:
    plt.rcParams.update({
        "font.family": "Arial",
        "font.size": fontsize,
        "axes.titleweight": "bold",
        "axes.titlesize": fontsize + 1,
        "axes.labelsize": fontsize,
        "figure.titleweight": "bold",
        "xtick.labelsize": max(fontsize - 0.5, 1),
        "ytick.labelsize": max(fontsize - 0.5, 1),
        "legend.fontsize": max(fontsize - 0.5, 1),
        "figure.titlesize": fontsize + 1,
    })

def _flatten(x: Any) -> np.ndarray:
    """xarray (chain, draw, ...) -> (samples, ...)"""
    arr = x.values if hasattr(x, "values") else np.asarray(x)
    if arr.ndim == 0:
        return arr.reshape(1)
    if arr.ndim == 1:
        return arr
    return arr.reshape(-1, *arr.shape[2:])

def _q(a: np.ndarray, q: float, axis: int = 0) -> np.ndarray:
    return np.quantile(a, q, axis=axis)

def _default_order(df: pd.DataFrame, tier_col: str, case_col: str) -> list[str]:
    """Robust TierCase order: Tier-major, Case-minor."""
    tiers = pd.Series(df[tier_col].astype("Int64")).dropna().astype(int).unique()
    tiers = sorted(tiers.tolist())

    cases = pd.Series(df[case_col].astype(str)).dropna().unique()
    cases = sorted(cases.tolist())
    pref = [c for c in ["A", "B", "C", "D"] if c in cases]
    if len(pref) == len(cases):
        cases = pref

    return [f"{t}{c}" for t in tiers for c in cases]

def _tiercase_case_major_order(levels: list[str]) -> list[str]:
    """Sort labels like 1A,2A,3A,...,1B,2B,... (case-major, then tier)."""
    def _key(tc: str) -> tuple[int, str, int, str]:
        s = str(tc)
        m = re.match(r"^(\d+)([A-Za-z].*)$", s)
        if m is None:
            return (1, "~", int(1e9), s)
        tier = int(m.group(1))
        case = m.group(2).upper()
        return (0, case, tier, s)

    return sorted([str(x) for x in levels], key=_key)

def _tiercase_tier_major_order(levels: list[str]) -> list[str]:
    """Sort labels like 1A,1B,1C,...,2A,2B,... (tier-major, then case)."""
    def _key(tc: str) -> tuple[int, int, str, str]:
        s = str(tc)
        m = re.match(r"^(\d+)([A-Za-z].*)$", s)
        if m is None:
            return (1, int(1e9), "~", s)
        tier = int(m.group(1))
        case = m.group(2).upper()
        return (0, tier, case, s)

    return sorted([str(x) for x in levels], key=_key)

def _order_tiercases(levels: list[str], order_by: Literal["tier", "case", "input"] = "tier") -> list[str]:
    if order_by == "case":
        return _tiercase_case_major_order(levels)
    if order_by == "tier":
        return _tiercase_tier_major_order(levels)
    return [str(x) for x in levels]

def _ensure_dir(p: str | Path | None) -> Optional[Path]:
    if p is None:
        return None
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p

def _savefig(
    fig: plt.Figure,
    out_dir: Optional[Path],
    filename: str,
    *,
    prefix: str | None = None,
    dpi: int = 300,
) -> None:
    if out_dir is None:
        return
    prefix_s = (prefix or "")
    fig.savefig(out_dir / f"{prefix_s}{filename}", dpi=dpi, bbox_inches="tight")

def _normalize_tiercases(x: Any | None) -> list[str] | None:
    if x is None:
        return None
    if isinstance(x, (str, bytes)):
        return [str(x)]
    return [str(t) for t in list(x)]

def _subset_order(
    *,
    all_levels: list[str],
    preferred_order: list[str] | None,
    tiercases: list[str] | None,
) -> tuple[list[str], np.ndarray]:
    if tiercases is None:
        order = preferred_order or all_levels
        idx = np.array([all_levels.index(t) for t in order if t in all_levels], dtype=int)
        order = [all_levels[i] for i in idx]
        return order, idx

    tiercases = [t for t in tiercases if t in all_levels]
    if preferred_order is None:
        order = tiercases
    else:
        s = set(tiercases)
        order = [t for t in preferred_order if t in s]
        tail = [t for t in tiercases if t not in set(order)]
        order = order + tail

    idx = np.array([all_levels.index(t) for t in order], dtype=int)
    return order, idx

def _safe_log_pos(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """
    Safe log for quantities that should be strictly positive (ratios, scales).
    - Clips nonpositive/NaN/inf to eps.
    - Works on scalars/arrays.
    """
    x = np.asarray(x, dtype=float)
    x = np.where(np.isfinite(x) & (x > 0.0), x, eps)
    return np.log(x)

def _to_plot_edp_scale(x: Any, original_edp_scale: bool) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    return np.exp(arr) if original_edp_scale else arr

def _edp_scale_label(original_edp_scale: bool) -> str:
    return "EDP" if original_edp_scale else "log EDP"