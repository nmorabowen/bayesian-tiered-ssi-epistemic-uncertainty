from __future__ import annotations

from typing import TYPE_CHECKING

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
from scipy.cluster.hierarchy import linkage, dendrogram, leaves_list, set_link_color_palette
from scipy.spatial.distance import squareform

from statsModel_helper import (
    _edp_scale_label,
    _ensure_dir,
    _order_tiercases,
    _tiercase_case_major_order,
    _to_plot_edp_scale,
)

if TYPE_CHECKING:
    from .statsModel import BayesStatsModel
    
class BayesStatsModelPlotter:
    def __init__(self, model: BayesStatsModel):
        self.model = model

    def __getattr__(self, name: str) -> Any:
        return getattr(self.model, name)
        
    def plot_mu_triptych(
        self,
        *,
        ref: str | None = None,
        out_dir: str | Path | None = None,
        original_edp_scale: bool = False,
        figsize: tuple[float, float] = (10, 4),
        annot: bool = True,
        fmt_mu: str = ".2f",
        fmt_dmu: str = ".2f",
        fmt_ratio: str = ".2f",
        cmap: str = 'RdBu_r',
    ) -> tuple[plt.Figure, Any]:
        """
        3-panel heatmap:
        (1) mu_med (or exp(mu_med) if original_edp_scale=True)
        (2) dmu_med = mu - mu_ref (or EDP-EDP_ref if original_edp_scale=True)
        (3) exp(dmu_med) (median ratio)

        Panel (2) is symmetric around 0.
        Panel (3) is colored by log-ratio but annotated with ratio.
        """

        out_dir = out_dir = _ensure_dir(out_dir)
        c = self.model.cfg
        ref = ref or c.ref_tiercase

        # --------------------------------
        # Helper to extract Tier and Case
        # --------------------------------
        def _add_tier_case(df: pd.DataFrame) -> pd.DataFrame:
            tc = df["TierCase"].astype(str)
            tier = tc.str.extract(r"^(\d+)")[0].astype(int)
            case = tc.str.extract(r"^\d+([A-Za-z]+)")[0].astype(str)
            out = df.copy()
            out["Tier"] = tier
            out["Case"] = case
            return out

        # --------------------------------
        # (1) Absolute mean μ
        # --------------------------------
        tab_mu = self.mu_hat_table()
        df_mu = _add_tier_case(tab_mu)
        pivot_mu = df_mu.pivot(index="Tier", columns="Case", values="mu_med").sort_index()

        # --------------------------------
        # (2) Δμ and (3) exp(Δμ)
        # --------------------------------
        tab_bias = self.standardized_bias_table(ref=ref)
        df_bias = _add_tier_case(tab_bias)

        pivot_dmu = df_bias.pivot(index="Tier", columns="Case", values="dmu_med").sort_index()
        pivot_ratio = df_bias.pivot(index="Tier", columns="Case", values="mult_med").sort_index()

        # Align columns
        cols = sorted(set(pivot_mu.columns) | set(pivot_dmu.columns) | set(pivot_ratio.columns))
        pivot_mu = pivot_mu.reindex(columns=cols)
        pivot_dmu = pivot_dmu.reindex(columns=cols)
        pivot_ratio = pivot_ratio.reindex(columns=cols)

        if original_edp_scale:
            mu_ref = float(tab_mu.loc[tab_mu["TierCase"].astype(str) == str(ref), "mu_med"].iloc[0])
            pivot_mu = np.exp(pivot_mu)
            pivot_dmu = pivot_mu - np.exp(mu_ref)

        # --------------------------------
        # Symmetric scale for center panel
        # --------------------------------
        max_abs = np.nanmax(np.abs(pivot_dmu.to_numpy()))
        if not np.isfinite(max_abs) or max_abs == 0:
            max_abs = 1e-6
        vmin_dmu, vmax_dmu = -max_abs, max_abs

        # Color panel 3 using log(ratio) = Δμ
        color_ratio = np.log(np.maximum(pivot_ratio.to_numpy(dtype=float), 1e-300))
        pivot_ratio_color = pd.DataFrame(
            color_ratio,
            index=pivot_ratio.index,
            columns=pivot_ratio.columns
        )

        max_abs_ratio = np.nanmax(np.abs(pivot_ratio_color.to_numpy(dtype=float)))
        if not np.isfinite(max_abs_ratio) or max_abs_ratio == 0:
            max_abs_ratio = 1e-6
        vmin_ratio, vmax_ratio = -max_abs_ratio, max_abs_ratio

        # --------------------------------
        # Plot
        # --------------------------------
        fig, axes = plt.subplots(
            1, 3,
            figsize=figsize,
            sharey=True,
            constrained_layout=True
        )

        # (1) μ / EDP
        sns.heatmap(
            pivot_mu,
            annot=annot,
            fmt=fmt_mu,
            ax=axes[0],
            cbar_kws={
                "label": ("posterior median of EDP" if original_edp_scale else r"posterior median of $\mu$ (log scale)")
            },
            cmap=cmap
        )
        axes[0].set_title(self._plot_title("Mean EDP" if original_edp_scale else r"Mean $\mu_{ij}$"))
        axes[0].set_xlabel("Case")
        axes[0].set_ylabel("Tier")

        # (2) centered panel
        sns.heatmap(
            pivot_dmu,
            annot=annot,
            fmt=fmt_dmu,
            vmin=vmin_dmu,
            vmax=vmax_dmu,
            center=0.0,
            ax=axes[1],
            cbar_kws={
                "label": (
                    f"posterior median of EDP difference vs {ref}"
                    if original_edp_scale
                    else rf"posterior median of $\Delta\mu$ vs {ref}"
                )
            },
            cmap=cmap
        )
        axes[1].set_title(self._plot_title((rf"$\Delta$EDP vs {ref}") if original_edp_scale else (rf"$\Delta\mu_{{ij}}$ vs {ref}")))
        axes[1].set_xlabel("Case")
        axes[1].set_ylabel("")

        # (3) exp(Δμ)
        sns.heatmap(
            pivot_ratio_color,
            annot=(pivot_ratio.round(2) if annot else False),
            fmt=fmt_ratio,
            vmin=vmin_ratio,
            vmax=vmax_ratio,
            center=0.0,
            ax=axes[2],
            cbar_kws={"label": r"color: $\log$ ratio (= $\Delta\mu$)"},
            cmap=cmap
        )
        axes[2].set_title(self._plot_title(rf"Median ratio $\exp(\Delta\mu_{{ij}})$ vs {ref}"))
        axes[2].set_xlabel("Case")
        axes[2].set_ylabel("")

        self.save_plot(fig, out_dir, f"mu_triptych_ref_{ref}.pdf", prefix=self.model.cfg.plot_name_prefix, dpi=c.save_dpi)
        plt.show()
        return fig, axes

    def plot_mu_posterior_density(
        self,
        *,
        tiercases: list[str] | Literal["all"] | None = None,
        order_by: Literal["tier", "case", "input"] = "tier",
        stations: list[str] | Literal["all"] | None = None,
        station_subplots: bool = False,
        include_run: bool = False,
        runkey: str | None = None,
        original_edp_scale: bool = False,
        plot_kind: Literal["density", "cdf"] = "density",
        normalize_density: bool = False,
        out_dir: str | Path | None = None,
        figsize: tuple[float, float] = (12, 3.6),
        n_rows_models: int = 4,
        filename: str = "mu_posterior_density.pdf",
    ) -> tuple[plt.Figure, plt.Axes | np.ndarray, pd.DataFrame]:
        """
        Plot posterior density of the modeled mean ``mu`` and explicitly show
        which components are included in the calculation.

        Base definition:
            mu = mu0 + mu_tc[tiercases[0]]
        Optional additions:
            + delta_st[stations[0]]
            + b_run[runkey]

        Multi-model mode:
            Provide ``tiercases`` as a list or ``"all"`` to plot one panel per
            TierCase. Panels are arranged in a grid with ``n_rows_models`` rows.

        Ordering:
            ``order_by="tier"`` -> 1A,1B,1C,...
            ``order_by="case"`` -> 1A,2A,3A,...
            ``order_by="input"`` -> preserves the provided list order.

        Station selection:
            Use ``stations`` as a list (e.g., ``["sta_5"]``) or ``"all"``.

        Density normalization:
            If ``normalize_density=True``, each KDE is rescaled to unit peak.
            This applies only when ``plot_kind='density'``.

        Plot type:
            ``plot_kind='density'`` for KDE (default), ``plot_kind='cdf'`` for
            posterior empirical CDF.
        """
        out_dir = out_dir = _ensure_dir(out_dir)
        self._require_fit()
        c = self.model.cfg

        tc_levels = [str(x) for x in self.coords["TierCase"]]
        st_levels = [str(x) for x in self.coords["Station"]]
        rk_levels = [str(x) for x in self.coords["RunKey"]]

        if tiercases is None:
            tc_plot_levels = [str(c.ref_tiercase)]
        elif tiercases == "all":
            tc_plot_levels = tc_levels
        else:
            req_tcs = [str(t) for t in tiercases]
            tc_plot_levels = [t for t in req_tcs if t in tc_levels]

        if len(tc_plot_levels) == 0:
            raise ValueError("No valid TierCases provided in tiercases.")

        if order_by not in {"tier", "case", "input"}:
            raise ValueError("order_by must be one of: 'tier', 'case', 'input'.")

        if plot_kind not in {"density", "cdf"}:
            raise ValueError("plot_kind must be one of: 'density', 'cdf'.")

        tc_plot_levels = _order_tiercases(tc_plot_levels, order_by=order_by)

        if include_run and (runkey is None):
            raise ValueError("When include_run=True, provide runkey.")

        if include_run:
            runkey = str(runkey)
            if runkey not in rk_levels:
                raise KeyError(f"runkey={runkey!r} not found. Available: {rk_levels}")

        mu0 = self._post("mu0").ravel()
        mu_tc = self._post("mu_tc")
        delta = self._post("delta_st")
        b_run = self._post("b_run")

        def _summ(draws: np.ndarray, tc_label: str, station_label: str | None) -> dict[str, Any]:
            return {
            "tiercase": tc_label,
                "station": station_label,
                "runkey": runkey if include_run else None,
                "scale": "EDP" if original_edp_scale else "log_EDP",
                "mu_med": float(np.median(draws)),
                "mu_lo": float(np.quantile(draws, c.ci_lo)),
                "mu_hi": float(np.quantile(draws, c.ci_hi)),
            }

        summary_rows: list[dict[str, Any]] = []

        ylabel = (
            "Posterior CDF"
            if plot_kind == "cdf"
            else ("Normalized posterior density" if normalize_density else "Posterior density")
        )

        def _plot_distribution(ax: plt.Axes, draws_plot: np.ndarray) -> None:
            if plot_kind == "cdf":
                sns.ecdfplot(draws_plot, ax=ax, linewidth=1.6)
                return

            if not normalize_density:
                sns.kdeplot(draws_plot, fill=True, alpha=0.25, linewidth=1.6, ax=ax)
                return

            sns.kdeplot(draws_plot, fill=False, linewidth=1.6, ax=ax)
            if len(ax.lines) == 0:
                return

            line = ax.lines[-1]
            xdata = np.asarray(line.get_xdata(), dtype=float)
            ydata = np.asarray(line.get_ydata(), dtype=float)
            ymax = float(np.max(ydata)) if ydata.size else 0.0
            if np.isfinite(ymax) and ymax > 0.0:
                y_norm = ydata / ymax
                line.set_ydata(y_norm)
                ax.fill_between(xdata, 0.0, y_norm, alpha=0.25, color=line.get_color())

        # ------------------------------------------------------------
        # Multi-model mode: one density panel per TierCase
        # ------------------------------------------------------------
        if len(tc_plot_levels) > 1:

            if n_rows_models <= 0:
                raise ValueError("n_rows_models must be >= 1")

            if include_run and (runkey is None):
                raise ValueError("When include_run=True, provide runkey.")

            if stations is None:
                station_group_levels: list[str | None] = [None]
            elif stations == "all":
                station_group_levels = [str(s) for s in st_levels]
            else:
                req_st = [str(s) for s in stations]
                station_group_levels = [s for s in req_st if s in st_levels]
                if len(station_group_levels) == 0:
                    raise ValueError("No valid stations provided in stations.")

            n_groups = len(station_group_levels)
            n_rows_per_group = int(n_rows_models)
            n_rows = n_rows_per_group * n_groups
            n_cols = int(np.ceil(len(tc_plot_levels) / n_rows_per_group))
            if n_cols < 1:
                n_cols = 1

            fig, axes = plt.subplots(
                n_rows,
                n_cols,
                figsize=figsize,
                sharex=True,
                sharey=True,
                constrained_layout=True,
                squeeze=False,
            )
            axes_flat = axes.ravel()

            for g_idx, station_k in enumerate(station_group_levels):
                panel_base = g_idx * n_rows_per_group * n_cols
                for local_idx, tc_name in enumerate(tc_plot_levels):
                    panel_idx = panel_base + local_idx
                    ax = axes_flat[panel_idx]
                    i_tc_k = tc_levels.index(tc_name)
                    draws = mu0 + mu_tc[:, i_tc_k]
                    expr = rf"$\mu = \mu_0 + \mu_{{tc}}[{tc_name}]$"

                    if station_k is not None:
                        i_st = st_levels.index(station_k)
                        draws = draws + delta[:, i_st]
                        expr = expr + rf" $+\ \delta_s[{station_k}]$"

                    if include_run and (runkey is not None):
                        i_rk = rk_levels.index(runkey)
                        draws = draws + b_run[:, i_rk]
                        expr = expr + rf" $+\ b_{{run}}[{runkey}]$"

                    draws_plot = _to_plot_edp_scale(draws, original_edp_scale)

                    _plot_distribution(ax, draws_plot)
                    med = float(np.median(draws_plot))
                    lo = float(np.quantile(draws_plot, c.ci_lo))
                    hi = float(np.quantile(draws_plot, c.ci_hi))

                    ax.axvline(med, linewidth=1.3)
                    ax.axvline(lo, linestyle="--", linewidth=1.0)
                    ax.axvline(hi, linestyle="--", linewidth=1.0)

                    title_station = "All stations" if station_k is None else f"Station {station_k}"
                    ax.set_title(self._plot_title(f"TierCase {tc_name} | {title_station}"))
                    ax.text(0.02, 0.98, expr, transform=ax.transAxes, va="top", ha="left", fontsize=max(c.fontsize - 1, 6.0))

                    summary_rows.append({
                        "tiercase": tc_name,
                        "station": station_k,
                        "runkey": runkey if include_run else None,
                        "scale": "EDP" if original_edp_scale else "log_EDP",
                        "mu_med": med,
                        "mu_lo": lo,
                        "mu_hi": hi,
                    })

            # Hide any unused panels
            used_panels = len(tc_plot_levels) * n_groups
            for j in range(used_panels, len(axes_flat)):
                axes_flat[j].set_visible(False)

            for idx, ax in enumerate(axes_flat[:used_panels]):
                if idx // n_cols == n_rows - 1:
                    ax.set_xlabel(rf"$\mu$ ({_edp_scale_label(original_edp_scale)})")
                if idx % n_cols == 0:
                    ax.set_ylabel(ylabel)

            fig.suptitle(self._plot_title(f"Posterior {plot_kind.upper()} of mu by TierCase"))
            self.save_plot(fig, out_dir, filename, prefix=self.model.cfg.plot_name_prefix, dpi=c.save_dpi)
            plt.show()
            return fig, axes, pd.DataFrame(summary_rows)

        tiercase_single = tc_plot_levels[0]
        i_tc = tc_levels.index(tiercase_single)
        base_mu = mu0 + mu_tc[:, i_tc]

        if station_subplots:
            if (stations is None) or (stations == "all"):
                station_levels = st_levels
            else:
                req = [str(s) for s in stations]
                station_levels = [s for s in req if s in st_levels]

            if len(station_levels) == 0:
                raise ValueError("No valid stations for station_subplots=True.")

            fig, axes = plt.subplots(
                1,
                len(station_levels),
                figsize=figsize,
                sharex=True,
                sharey=True,
                constrained_layout=True,
            )
            if len(station_levels) == 1:
                axes = np.array([axes])

            for k, (ax, st) in enumerate(zip(axes, station_levels)):
                i_st = st_levels.index(st)
                draws = base_mu + delta[:, i_st]
                expr = rf"$\mu = \mu_0 + \mu_{{tc}}[{tiercase_single}] + \delta_s[{st}]$"

                if include_run and (runkey is not None):
                    i_rk = rk_levels.index(runkey)
                    draws = draws + b_run[:, i_rk]
                    expr = expr + rf" $+\ b_{{run}}[{runkey}]$"

                draws_plot = _to_plot_edp_scale(draws, original_edp_scale)

                _plot_distribution(ax, draws_plot)
                med = float(np.median(draws_plot))
                lo = float(np.quantile(draws_plot, c.ci_lo))
                hi = float(np.quantile(draws_plot, c.ci_hi))

                ax.axvline(med, linewidth=1.3)
                ax.axvline(lo, linestyle="--", linewidth=1.0)
                ax.axvline(hi, linestyle="--", linewidth=1.0)
                ax.set_xlabel(rf"$\mu$ ({self._edp_scale_label(original_edp_scale)})")
                if k == 0:
                    ax.set_ylabel(ylabel)
                ax.set_title(self._plot_title(f"Station {st}"))
                ax.text(0.02, 0.98, expr, transform=ax.transAxes, va="top", ha="left", fontsize=max(c.fontsize - 1, 6.0))

                summary_rows.append(self._summ(draws_plot, tiercase_single, st))

            # enforce compatible x-scale across all grouped panels
            xmins = [ax.get_xlim()[0] for ax in axes]
            xmaxs = [ax.get_xlim()[1] for ax in axes]
            xlim_shared = (float(np.min(xmins)), float(np.max(xmaxs)))
            for ax in axes:
                ax.set_xlim(*xlim_shared)

            fig.suptitle(self._plot_title(f"Posterior {plot_kind.upper()} of mu for TierCase {tiercase_single}"))
            self.save_plot(fig, out_dir, filename, prefix=self.model.cfg.plot_name_prefix, dpi=c.save_dpi)
            plt.show()
            return fig, axes, pd.DataFrame(summary_rows)

        draws = base_mu.copy()
        expr = rf"$\mu = \mu_0 + \mu_{{tc}}[{tiercase_single}]$"

        station_single: str | None = None
        if stations is not None:
            if stations == "all":
                raise ValueError("stations='all' requires station_subplots=True.")
            req = [str(s) for s in stations]
            station_levels = [s for s in req if s in st_levels]
            if len(station_levels) == 0:
                raise ValueError("No valid stations provided in stations.")
            if len(station_levels) > 1:
                raise ValueError("For non-subplot mode pass one station in stations, or use station_subplots=True.")
            station_single = station_levels[0]

        if station_single is not None:
            i_st = st_levels.index(station_single)
            draws = draws + delta[:, i_st]
            expr = expr + rf" $+\ \delta_s[{station_single}]$"

        if include_run and (runkey is not None):
            i_rk = rk_levels.index(runkey)
            draws = draws + b_run[:, i_rk]
            expr = expr + rf" $+\ b_{{run}}[{runkey}]$"

        draws_plot = _to_plot_edp_scale(draws, original_edp_scale)

        fig, ax = plt.subplots(figsize=figsize)
        _plot_distribution(ax, draws_plot)

        med = float(np.median(draws_plot))
        lo = float(np.quantile(draws_plot, c.ci_lo))
        hi = float(np.quantile(draws_plot, c.ci_hi))
        ax.axvline(med, linewidth=1.3)
        ax.axvline(lo, linestyle="--", linewidth=1.0)
        ax.axvline(hi, linestyle="--", linewidth=1.0)
        ax.set_xlabel(rf"$\mu$ ({self._edp_scale_label(original_edp_scale)})")
        ax.set_ylabel(ylabel)
        ax.set_title(self._plot_title(f"Posterior {plot_kind.upper()} of mu (TierCase {tiercase_single})"))
        ax.text(0.02, 0.98, expr, transform=ax.transAxes, va="top", ha="left", fontsize=max(c.fontsize - 0.5, 6.5))

        summary_rows.append(self._summ(draws_plot, tiercase_single, station_single))

        self.save_plot(fig, out_dir, filename, prefix=self.model.cfg.plot_name_prefix, dpi=c.save_dpi)
        plt.show()
        return fig, ax, pd.DataFrame(summary_rows)

    def plot_standardized_bias(
        self,
        out_dir: str | Path | None = None,
        ref: str | None = None,
        figsize: tuple[float, float] = (5, 5),
        stations: list[str] | None = None,
        station_subplots: bool = False,
        show_violin: bool = True,
        show_raw: bool = True,
        violin_alpha: float = 0.25,
        raw_dot_alpha: float = 0.28,
    ) -> tuple[plt.Figure, plt.Axes | np.ndarray]:
        """
        Standardized bias vs ref:
        beta_ij = (mu_tc[i] - mu_tc[ref]) / sigma_run

        Adds "raw" overlays that are *Bayesian-consistent*:
        - runkey dots: median_s ( (ybar_ijr - ybar_refr) / sigma_run[s] )
        - TierCase mean X: median_s ( (mean_r ybar_ijr - mean_r ybar_refr) / sigma_run[s] )
        """
        out_dir = _ensure_dir(out_dir)
        self._require_fit()
        c = self.cfg
        ref = ref or c.ref_tiercase

        tab = self.standardized_bias_table(ref=ref)
        tc_levels = tab["TierCase"].astype(str).tolist()

        # ---- posterior draws of beta (model-based) ----
        mu = self._post("mu_tc")                 # (S, n_tc)
        sigma_run = self._post("sigma_run").ravel()  # (S,)
        tc_all = list(self.coords["TierCase"])

        if ref not in tc_all:
            raise KeyError(f"{ref} not found in TierCase levels")

        iref = tc_all.index(ref)
        beta_draws = []
        for tc in tc_levels:
            i = tc_all.index(tc)
            dmu = mu[:, i] - mu[:, iref]
            beta = dmu / sigma_run
            beta_draws.append(beta)

        y = np.arange(len(tc_levels))

        def _draw_panel(
            ax: plt.Axes,
            df_panel: pd.DataFrame,
            title: str,
            show_ylabels: bool = True,
            show_xlabel: bool = True,
        ) -> None:
            if show_violin:
                parts = ax.violinplot(
                    beta_draws,
                    positions=y,
                    vert=False,
                    widths=0.8,
                    showmeans=False,
                    showextrema=False,
                )
                for pc in parts["bodies"]:
                    pc.set_alpha(violin_alpha)

            ax.hlines(y, tab["std_bias_lo"], tab["std_bias_hi"], linewidth=2, zorder=3)
            ax.plot(tab["std_bias_med"], y, "o", markersize=4.5, zorder=4)

            if show_raw:
                df_local = df_panel.copy()
                df_local["_tc"] = df_local[c.tiercase_col].astype(str)
                df_local["_rk"] = df_local[c.runkey_col].astype(str)

                g = (
                    df_local.groupby(["_tc", "_rk"], as_index=False)[c.edp_col]
                    .mean()
                    .rename(columns={c.edp_col: "_ybar"})
                )

                wide = g.pivot(index="_rk", columns="_tc", values="_ybar")

                if ref in wide.columns:
                    tc_levels_raw = [tc for tc in tc_levels if tc in wide.columns]
                    dmu_run = wide[tc_levels_raw].subtract(wide[ref], axis=0)

                    inv_sig = 1.0 / np.maximum(sigma_run, 1e-12)
                    rng = np.random.default_rng(c.seed)
                    S = inv_sig.shape[0]
                    K = min(S, 1200)
                    sel = rng.integers(0, S, size=K)
                    inv_sig_sel = inv_sig[sel]

                    dot_x = []
                    dot_y = []
                    for j_tc, tc in enumerate(tc_levels_raw):
                        v = dmu_run[tc].dropna()
                        if v.empty:
                            continue
                        dmu_vals = v.to_numpy(dtype=float)
                        beta_vals = np.median(inv_sig_sel[:, None] * dmu_vals[None, :], axis=0)
                        dot_x.append(beta_vals)
                        dot_y.append(np.full_like(beta_vals, fill_value=y[j_tc], dtype=float))

                    if dot_x:
                        dot_x = np.concatenate(dot_x)
                        dot_y = np.concatenate(dot_y)
                        ax.scatter(
                            dot_x,
                            dot_y,
                            s=22,
                            alpha=raw_dot_alpha,
                            zorder=2,
                            label="raw per-runkey dots (median_s[Δμ_run / σ_run^(s)])",
                        )

                    dmu_tc_raw = dmu_run.mean(axis=0, skipna=True)
                    beta_tc_x = []
                    beta_tc_y = []
                    for j_tc, tc in enumerate(tc_levels_raw):
                        dmu_val = float(dmu_tc_raw.loc[tc])
                        beta_val = float(np.median(inv_sig_sel * dmu_val))
                        beta_tc_x.append(beta_val)
                        beta_tc_y.append(y[j_tc])

                    ax.scatter(
                        beta_tc_x,
                        beta_tc_y,
                        marker="x",
                        s=55,
                        linewidths=2.0,
                        zorder=5,
                        label="raw TierCase mean (median_s[Δμ / σ_run^(s)])",
                    )

            ax.axvline(0.0, linewidth=1.2, color="black", alpha=0.6)
            ax.axvspan(
                -1.0, 1.0,
                color="grey",
                alpha=0.12,
                zorder=0,
                label="|β_ij| < 1 (within aleatory variability)",
            )
            ax.set_yticks(y)
            if show_ylabels:
                ax.set_yticklabels(tc_levels)
            else:
                ax.set_yticklabels([])
            ax.invert_yaxis()
            if show_xlabel:
                ax.set_xlabel("β_ij = Δμ_ij / σ_run")
            ax.set_title(self._plot_title(title))
            ax.grid(True, axis="x", alpha=0.35)

        df_all = self.df.copy()

        if station_subplots:
            st_series = df_all[c.station_col].astype(str)
            if stations is None:
                station_levels = sorted(st_series.unique().tolist())
            else:
                req = [str(s) for s in stations]
                station_levels = [s for s in req if s in set(st_series.unique())]

            if len(station_levels) == 0:
                raise ValueError("No matching stations found for station_subplots=True.")

            fig, axes = plt.subplots(
                1,
                len(station_levels),
                figsize=figsize,
                sharex=True,
                sharey=True,
                constrained_layout=True,
            )
            if len(station_levels) == 1:
                axes = np.array([axes])

            for idx_ax, (ax, st) in enumerate(zip(axes, station_levels)):
                sub = df_all[df_all[c.station_col].astype(str) == st].copy()
                _draw_panel(
                    ax,
                    sub,
                    title=f"Standardized bias vs {ref} | Station {st}",
                    show_ylabels=True,
                    show_xlabel=False,
                )

            # enforce compatible x-scale across all grouped panels
            xmins = [ax.get_xlim()[0] for ax in axes]
            xmaxs = [ax.get_xlim()[1] for ax in axes]
            xlim_shared = (float(np.min(xmins)), float(np.max(xmaxs)))
            for ax in axes:
                ax.set_xlim(*xlim_shared)

            fig.supxlabel("β_ij = Δμ_ij / σ_run")

            if show_raw:
                handles, labels = axes[0].get_legend_handles_labels()
                fig.legend(
                    handles,
                    labels,
                    loc="upper center",
                    bbox_to_anchor=(0.5, -0.02),
                    ncol=2,
                    frameon=True,
                )

            filename = "standardized_bias_station_panels.pdf"
            self.save_plot(fig, out_dir, filename, prefix=self.cfg.plot_name_prefix, dpi=c.save_dpi)
            plt.show()
            return fig, axes

        fig, ax = plt.subplots(figsize=figsize)
        _draw_panel(ax, df_all, title=f"Standardized bias vs reference {ref}", show_ylabels=True)

        if show_raw:
            ax.legend(
                loc="upper center",
                bbox_to_anchor=(0.5, -0.15),
                ncol=2,
                frameon=True,
            )

        plt.tight_layout()
        self.save_plot(fig, out_dir, "standardized_bias.pdf", prefix=self.cfg.plot_name_prefix, dpi=c.save_dpi)
        plt.show()
        return fig, ax

    def plot_standardized_bias_bars(
        self,
        *,
        out_dir: str | Path | None = None,
        ref: str | None = None,
        tiercases: list[str] | None = None,
        figsize: tuple[float, float] = (10, 4),
        band: float = 1.0,
        show_violin: bool = True,
        show_raw: bool = True,
        violin_alpha: float = 0.25,
        jitter: float = 0.06,
        rotate_xticks: int = 45,
        filename: str = "std_bias_bars.pdf",
        include_ref: bool = True,   # NEW: if False, ref is removed from the plotted order
    ) -> tuple[plt.Figure, Any]:

        out_dir = _ensure_dir(out_dir)
        self._require_fit()
        c = self.cfg
        ref = ref or c.ref_tiercase

        # ------------------------------------------
        # Subset TierCases (and optionally drop ref)
        # ------------------------------------------
        order, idx = self._tc_subset(tiercases)
        tc_all = list(self.coords["TierCase"])

        if ref not in tc_all:
            raise KeyError(f"ref={ref!r} not found in TierCase levels.")

        if (not include_ref) and (ref in order):
            # drop ref from both order and idx
            keep = [k for k in order if k != ref]
            keep_idx = [tc_all.index(k) for k in keep]
            order = keep
            idx = np.asarray(keep_idx, dtype=int)

        # ------------------------------------------
        # Posterior draws of beta for each TierCase
        # beta_draws: (S, K)
        # ------------------------------------------
        mu = self._post("mu_tc")                 # (S, n_tc)
        sigma_run = self._post("sigma_run").ravel()  # (S,)
        iref = tc_all.index(ref)

        beta_draws = (mu[:, idx] - mu[:, [iref]]) / sigma_run[:, None]  # (S, K)

        beta_med = np.median(beta_draws, axis=0)
        beta_lo  = np.quantile(beta_draws, c.ci_lo, axis=0)
        beta_hi  = np.quantile(beta_draws, c.ci_hi, axis=0)

        x = np.arange(len(order))
        fig, ax = plt.subplots(figsize=figsize)

        # --------------------------------------------------
        # Posterior violins (ROBUST: list of 1D datasets)
        # --------------------------------------------------
        if show_violin:
            datasets = [beta_draws[:, k].ravel() for k in range(beta_draws.shape[1])]  # length K
            parts = ax.violinplot(
                datasets,
                positions=x,
                widths=0.8,
                showmeans=False,
                showextrema=False,
            )
            for pc in parts["bodies"]:
                pc.set_alpha(violin_alpha)

        # --------------------------------------------------
        # Median + CrI
        # --------------------------------------------------
        ax.errorbar(
            x,
            beta_med,
            yerr=[beta_med - beta_lo, beta_hi - beta_med],
            fmt="o",
            capsize=4,
            linewidth=1.5,
            color="k",
            zorder=3,
            label="Posterior median + CrI",
        )

        # --------------------------------------------------
        # Raw empirical per-run β dots + raw TierCase mean β
        # --------------------------------------------------
        if show_raw:
            df = self.df.copy()

            # mean per (TierCase, runkey)
            g = (
                df.groupby([c.tiercase_col, c.runkey_col])[c.edp_col]
                .mean()
                .reset_index()
            )

            # restrict to order ∪ {ref} so merge always works
            keep_tcs = set(order) | {ref}
            g = g[g[c.tiercase_col].astype(str).isin(keep_tcs)].copy()
            g[c.tiercase_col] = g[c.tiercase_col].astype(str)

            sigma_run_med = float(np.median(sigma_run))
            rng = np.random.default_rng(c.seed)

            # pre-slice the ref table once (faster + safer)
            g_ref = g[g[c.tiercase_col] == ref][[c.runkey_col, c.edp_col]].rename(
                columns={c.edp_col: f"{c.edp_col}_ref"}
            )

            for i, tc in enumerate(order):
                g_tc = g[g[c.tiercase_col] == tc][[c.runkey_col, c.edp_col]]
                merged = g_tc.merge(g_ref, on=c.runkey_col, how="inner")
                if merged.empty:
                    continue

                dmu = merged[c.edp_col] - merged[f"{c.edp_col}_ref"]
                vals = (dmu / sigma_run_med).to_numpy()

                x_jitter = i + (rng.random(len(vals)) - 0.5) * jitter
                ax.scatter(
                    x_jitter,
                    vals,
                    s=25,
                    alpha=0.35,
                    zorder=2,
                    label="Raw per-run β" if i == 0 else None,
                )

            # Raw TierCase mean β (big X), computed consistently on the same df
            raw_means = (
                df.assign(**{c.tiercase_col: df[c.tiercase_col].astype(str)})
                .groupby(c.tiercase_col)[c.edp_col]
                .mean()
            )

            if ref in raw_means.index:
                ref_mean = raw_means.loc[ref]
                raw_beta = np.array([ (raw_means.loc[tc] - ref_mean) / sigma_run_med for tc in order ], dtype=float)

                ax.scatter(
                    x,
                    raw_beta,
                    marker="x",
                    s=80,
                    linewidth=2,
                    zorder=4,
                    label="Raw TierCase mean β",
                )

        # --------------------------------------------------
        # Reference lines
        # --------------------------------------------------
        ax.axhline(0.0, linewidth=1.5)
        if band is not None:
            ax.axhline(+band, linestyle="--", linewidth=1.5)
            ax.axhline(-band, linestyle="--", linewidth=1.5)

        # --------------------------------------------------
        # Formatting
        # --------------------------------------------------
        ax.set_xticks(x)
        ax.set_xticklabels(order, rotation=rotate_xticks, ha="right")
        ax.set_ylabel(r"$\beta_{ij} = (\mu_{ij}-\mu_{\mathrm{ref}})/\sigma_{\mathrm{run}}$")
        ax.set_title(self._plot_title(f"Standardized epistemic bias vs {ref}"))
        ax.grid(True, axis="y", alpha=0.35)

        # legend below plot
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=True)

        plt.tight_layout()
        self.save_plot(fig, out_dir, filename, prefix=self.cfg.plot_name_prefix, dpi=c.save_dpi)
        plt.show()
        return fig, ax

    def plot_standardized_bias_total_bars(
        self,
        *,
        out_dir: str | Path | None = None,
        ref: str | None = None,
        tiercases: list[str] | None = None,
        figsize: tuple[float, float] = (10, 4),
        band: float | None = 1.0,
        show_violin: bool = True,
        show_raw: bool = True,
        violin_alpha: float = 0.25,
        jitter: float = 0.06,
        rotate_xticks: int = 45,
        filename: str = "std_bias_total_bars.pdf",
        legend_ncol: int = 3,
    ) -> tuple[plt.Figure, Any]:
        """
        Standardized epistemic bias using total predictive variability:

            beta_tot = (mu_tc - mu_ref) / sqrt(sigma_run^2 + sigma_eps_eff_tc^2)

        with Student-t variance adjustment:
            sigma_eps_eff_tc = sigma_eps_tc * sqrt(nu/(nu-2)).

        - Uses sigma_eps_tc if hetero, else sigma_eps (homo).
        - Optional raw per-run dots use per-run mean differences, scaled by median sigma_tot(tc).
        (This is an approximation; raw dots are still noisy due to epsilon.)
        """

        out_dir = _ensure_dir(out_dir)
        self._require_fit()
        c = self.cfg
        ref = ref or c.ref_tiercase

        # ---- subset/order ----
        order, idx = self._tc_subset(tiercases)
        tc_all = list(self.coords["TierCase"])
        if ref not in tc_all:
            raise KeyError(f"ref={ref!r} not found in TierCase levels.")
        iref = tc_all.index(ref)

        # ---- posterior draws ----
        mu = self._post("mu_tc")                  # (S, n_tc)
        sig_run = self._post("sigma_run").ravel() # (S,)

        dmu = mu[:, idx] - mu[:, [iref]]          # (S, n_sub)

        # residual SD per TierCase
        have_hetero = ("sigma_eps_tc" in self.idata.posterior)
        have_homo = ("sigma_eps" in self.idata.posterior)

        if have_hetero:
            sig_eps_tc = self._post("sigma_eps_tc")   # (S, n_tc)
            sig_eps_sub = sig_eps_tc[:, idx]          # (S, n_sub)
        elif have_homo:
            sig_eps = self._post("sigma_eps").ravel() # (S,)
            sig_eps_sub = sig_eps[:, None] * np.ones_like(dmu)
        else:
            sig_eps_sub = np.ones_like(dmu)

        if "nu_minus2" in self.idata.posterior:
            nu = self._post("nu_minus2").ravel() + 2.0
            t_sd_factor = np.sqrt(nu / np.maximum(nu - 2.0, 1e-12))
            sig_eps_sub = sig_eps_sub * t_sd_factor[:, None]

        sigma_tot = np.sqrt(sig_run[:, None] ** 2 + sig_eps_sub ** 2)  # (S, n_sub)
        beta_tot = dmu / sigma_tot                                     # (S, n_sub)

        beta_med = np.median(beta_tot, axis=0)
        beta_lo = np.quantile(beta_tot, c.ci_lo, axis=0)
        beta_hi = np.quantile(beta_tot, c.ci_hi, axis=0)

        # ---- plot ----
        x = np.arange(len(order))
        fig, ax = plt.subplots(figsize=figsize)

        # Posterior violins (need dataset shaped (n_violins, n_samples))
        if show_violin:
            datasets = [beta_tot[:, k].ravel() for k in range(beta_tot.shape[1])]  # length K
            parts = ax.violinplot(
                datasets,
                positions=x,
                widths=0.82,
                showmeans=False,
                showextrema=False,
            )
            for pc in parts["bodies"]:
                pc.set_alpha(violin_alpha)

        # Posterior median + CrI
        ax.errorbar(
            x,
            beta_med,
            yerr=[beta_med - beta_lo, beta_hi - beta_med],
            fmt="o",
            capsize=4,
            linewidth=1.5,
            color="k",
            zorder=4,
            label="Posterior median + CrI",
        )

        # Raw dots (optional): per-run Δ mean / median sigma_tot(tc)
        # Note: run effect cancels in Δ, residuals do not -> this is noisy by design.
        if show_raw:
            df = self.df.copy()

            # mean per (TierCase, runkey)
            g = (
                df.groupby([c.tiercase_col, c.runkey_col])[c.edp_col]
                .mean()
                .reset_index()
            )

            g_ref = g[g[c.tiercase_col].astype(str) == ref][[c.runkey_col, c.edp_col]].rename(
                columns={c.edp_col: f"{c.edp_col}_ref"}
            )

            # median sigma_tot per TierCase (from posterior)
            sig_tot_med = np.median(sigma_tot, axis=0)  # (n_sub,)
            sig_tot_med_map = {tc: sig_tot_med[k] for k, tc in enumerate(order)}

            rng = np.random.default_rng(c.seed)

            # per-run dots
            for i, tc in enumerate(order):
                sub = g[g[c.tiercase_col].astype(str) == tc][[c.runkey_col, c.edp_col]].copy()
                if sub.empty:
                    continue

                merged = sub.merge(g_ref, on=c.runkey_col, how="inner")
                if merged.empty:
                    continue

                dmu_run = merged[c.edp_col] - merged[f"{c.edp_col}_ref"]
                denom = float(sig_tot_med_map.get(tc, np.nan))
                if not np.isfinite(denom) or denom <= 0:
                    continue

                raw_beta = (dmu_run / denom).to_numpy(dtype=float)

                xj = i + (rng.random(len(raw_beta)) - 0.5) * jitter
                ax.scatter(
                    xj,
                    raw_beta,
                    s=25,
                    alpha=0.35,
                    zorder=2,
                    label="Raw per-run dots" if i == 0 else None,
                )

            # Raw TierCase mean dot (big X)
            raw_tc_mean = df.groupby(c.tiercase_col)[c.edp_col].mean().reindex(order)
            raw_ref_mean = float(df[df[c.tiercase_col].astype(str) == ref][c.edp_col].mean())
            raw_dmu_tc = raw_tc_mean - raw_ref_mean
            raw_beta_tc = raw_dmu_tc.to_numpy(dtype=float) / sig_tot_med

            ax.scatter(
                x,
                raw_beta_tc,
                marker="x",
                s=90,
                linewidth=2,
                zorder=5,
                label="Raw TierCase mean",
            )

        # reference lines
        ax.axhline(0.0, linewidth=1.5)
        if band is not None:
            ax.axhline(+band, linestyle="--", linewidth=1.5)
            ax.axhline(-band, linestyle="--", linewidth=1.5)

        # formatting
        ax.set_xticks(x)
        ax.set_xticklabels(order, rotation=rotate_xticks, ha="right")
        ax.set_ylabel(
            r"$\beta^{\mathrm{tot}}_{ij} = (\mu_{ij}-\mu_{\mathrm{ref}})/\sqrt{\sigma_{\mathrm{run}}^2+\sigma_{\epsilon,ij}^2}$"
        )
        ax.set_title(self._plot_title(f"Total-standardized epistemic bias vs {ref}"))
        ax.grid(True, axis="y", alpha=0.35)

        # legend below plot
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.22),
            ncol=legend_ncol,
            frameon=True,
        )

        plt.tight_layout()
        self.save_plot(fig, out_dir, filename, prefix=self.cfg.plot_name_prefix, dpi=c.save_dpi)
        plt.show()
        return fig, ax

    def plot_radar_standardized_bias_probability(
        self,
        *,
        out_dir: str | Path | None = None,
        ref: str | None = None,
        metric: Literal["p_gt1", "p_alpha", "median_abs", "mean_abs"] = "p_alpha",
        alpha: float = 1.0,
        prob_mode: Literal["exceed", "not_exceed"] = "exceed",
        tiercases: list[str] | None = None,
        figsize: tuple[float, float] = (6.0, 6.0),
        fill_alpha: float = 0.15,
        line_width: float = 2.0,
        marker_size: float = 4.5,
        title: str | None = None,
        rmax: float | None = None,
        show_points: bool = True,
        rotate_labels: bool = True,
        label_pad: float = 10.0,
        legend_loc: str = "lower right",
        legend_bbox_to_anchor: tuple[float, float] = (0.5, -0.10),
        legend_ncol: int = 1,
        show_point_labels: bool = True,
        label_min_value: float = 0.06,
    ) -> tuple[plt.Figure, Any]:
        """
        Radar plot of standardized bias vs a reference TierCase.

        metric:
                    - "p_alpha" or "p_gt1": probability against threshold ``alpha``
                                - ``prob_mode='exceed'``     -> P(|beta| > alpha)
                                - ``prob_mode='not_exceed'`` -> P(|beta| <= alpha)
          - "median_abs": median(|beta|)
          - "mean_abs":   mean(|beta|)
        """
        out_dir = _ensure_dir(out_dir)
        self._require_fit()
        c = self.cfg
        ref = ref or c.ref_tiercase

        # --- TierCase subset/order consistent with your tables ---
        order, idx = self._tc_subset(tiercases)
        order = _tiercase_case_major_order(order)
        tc_all = list(self.coords["TierCase"])
        if ref not in tc_all:
            raise KeyError(f"ref={ref!r} not found in TierCase levels: {tc_all}")
        iref = tc_all.index(ref)

        # map from order subset to indices in tc_all
        idx_all = np.array([tc_all.index(tc_) for tc_ in order], dtype=int)

        # --- posterior draws of beta (S x n_tc_subset) ---
        mu = self._post("mu_tc")                      # (S, n_tc)
        sigma_run = self._post("sigma_run").ravel()   # (S,)

        dmu = mu[:, idx_all] - mu[:, [iref]]          # (S, n_sub)
        beta = dmu / sigma_run[:, None]               # (S, n_sub)

        # --- reduce beta draws to a scalar per TierCase ---
        if metric in {"p_gt1", "p_alpha"}:
            if alpha <= 0:
                raise ValueError("alpha must be > 0 for probability metrics.")
            if prob_mode not in {"exceed", "not_exceed"}:
                raise ValueError("prob_mode must be one of: 'exceed', 'not_exceed'.")

            p_exceed = np.mean(np.abs(beta) > float(alpha), axis=0)
            if prob_mode == "not_exceed":
                vals = 1.0 - p_exceed
                r_label = rf"$P(|\beta_{{ij}}|\leq {alpha:g})$"
            else:
                vals = p_exceed
                r_label = rf"$P(|\beta_{{ij}}|>{alpha:g})$"
            default_rmax = 1.0
        elif metric == "median_abs":
            vals = np.median(np.abs(beta), axis=0)
            r_label = r"$\mathrm{median}(|\beta_{ij}|)$"
            default_rmax = float(np.nanmax(vals)) if np.isfinite(np.nanmax(vals)) else 1.0
        elif metric == "mean_abs":
            vals = np.mean(np.abs(beta), axis=0)
            r_label = r"$E(|\beta_{ij}|)$"
            default_rmax = float(np.nanmax(vals)) if np.isfinite(np.nanmax(vals)) else 1.0
        else:
            raise ValueError(f"Unknown metric={metric!r}")

        vals = np.asarray(vals, dtype=float)

        # --- build polar coordinates (closed polygon) ---
        labels = order
        n = len(labels)
        if n == 0:
            raise ValueError("No TierCases to plot (empty subset).")

        angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
        angles_closed = np.r_[angles, angles[0]]
        vals_closed = np.r_[vals, vals[0]]

        # --- plot ---
        fig, ax = plt.subplots(figsize=figsize, subplot_kw={"projection": "polar"})
        ax.plot(angles_closed, vals_closed, linewidth=line_width, label=f"{metric} vs {ref}")
        ax.fill(angles_closed, vals_closed, alpha=fill_alpha)

        if show_points:
            ax.plot(angles, vals, "o", markersize=marker_size)

        if show_point_labels:
            for ang, val in zip(angles, vals):
                if (not np.isfinite(val)) or (val < float(label_min_value)):
                    continue
                ax.text(ang, min(float(val) + 0.04, 1.05), f"{val:.2f}", ha="center", va="center")

        # put first axis at top, go clockwise
        ax.set_theta_offset(np.pi / 2.0)
        ax.set_theta_direction(-1)

        ax.set_xticks(angles)
        ax.set_xticklabels(labels)

        if rotate_labels:
            # nicer label orientation
            for lab, ang in zip(ax.get_xticklabels(), angles):
                ang_deg = np.degrees(ang)
                # after theta_offset and direction, approximate readable rotation
                rot = 90 - ang_deg
                if rot < -90:
                    rot += 180
                if rot > 90:
                    rot -= 180
                lab.set_rotation(rot)
                lab.set_verticalalignment("center")
                lab.set_horizontalalignment("center")
            ax.tick_params(axis="x", pad=label_pad)

        # radial limits / grid label
        ax.set_rlabel_position(90)
        ax.set_ylabel(r_label)

        if rmax is None:
            rmax = default_rmax
        rmax = float(rmax)
        if rmax <= 0:
            rmax = 1.0
        ax.set_ylim(0.0, rmax)

        if title is None:
            if metric in {"p_gt1", "p_alpha"}:
                title = rf"Standardized bias radar vs {ref}  ({r_label})"
            else:
                title = rf"Standardized bias radar vs {ref}"
        ax.set_title(self._plot_title(title), pad=18)

        # legend below plot
        ax.legend(
            loc=legend_loc,
            bbox_to_anchor=legend_bbox_to_anchor,
            ncol=legend_ncol,
            frameon=True,
        )

        self.save_plot(fig, out_dir, f"radar_std_bias_{metric}_ref_{ref}.pdf", prefix=self.cfg.plot_name_prefix, dpi=c.save_dpi)
        plt.show()
        return fig, ax

    def plot_radar_bij_metric(
        self,
        *,
        out_dir: str | Path | None = None,
        ref: str | None = None,
        metric: Literal["median", "mean", "median_abs", "mean_abs"] = "median_abs",
        tiercases: list[str] | None = None,
        figsize: tuple[float, float] = (6.0, 6.0),
        fill_alpha: float = 0.15,
        line_width: float = 2.0,
        marker_size: float = 4.5,
        title: str | None = None,
        rmax: float | None = None,
        show_points: bool = True,
        rotate_labels: bool = True,
        label_pad: float = 10.0,
        legend_loc: str = "lower right",
        legend_bbox_to_anchor: tuple[float, float] = (0.5, -0.10),
        legend_ncol: int = 1,
        show_point_labels: bool = True,
        label_min_value: float = 0.06,
    ) -> tuple[plt.Figure, Any]:
        """
        Radar plot of standardized-bias metric derived from posterior draws of
        b_ij = (mu_ij - mu_ref) / sigma_run.

        metric:
          - "median":     median(b_ij)
          - "mean":       E(b_ij)
          - "median_abs": median(|b_ij|)
          - "mean_abs":   E(|b_ij|)

        Notes
        -----
        Radar radius must be non-negative. For signed metrics ("median", "mean"),
        the plot uses |value| as radius while preserving signed values in labels.
        """
        out_dir = _ensure_dir(out_dir)
        self._require_fit()
        c = self.cfg
        ref = ref or c.ref_tiercase

        order, _ = self._tc_subset(tiercases)
        order = _tiercase_case_major_order(order)
        tc_all = list(self.coords["TierCase"])
        if ref not in tc_all:
            raise KeyError(f"ref={ref!r} not found in TierCase levels: {tc_all}")
        iref = tc_all.index(ref)

        idx_all = np.array([tc_all.index(tc_) for tc_ in order], dtype=int)

        mu = self._post("mu_tc")                       # (S, n_tc)
        sigma_run = self._post("sigma_run").ravel()    # (S,)

        dmu = mu[:, idx_all] - mu[:, [iref]]           # (S, n_sub)
        bij = dmu / sigma_run[:, None]                 # (S, n_sub)

        if metric == "median":
            vals_signed = np.median(bij, axis=0)
            vals = np.abs(vals_signed)
            r_label = r"$|\mathrm{median}(b_{ij})|$"
        elif metric == "mean":
            vals_signed = np.mean(bij, axis=0)
            vals = np.abs(vals_signed)
            r_label = r"$|E(b_{ij})|$"
        elif metric == "median_abs":
            vals_signed = np.median(np.abs(bij), axis=0)
            vals = vals_signed.copy()
            r_label = r"$\mathrm{median}(|b_{ij}|)$"
        elif metric == "mean_abs":
            vals_signed = np.mean(np.abs(bij), axis=0)
            vals = vals_signed.copy()
            r_label = r"$E(|b_{ij}|)$"
        else:
            raise ValueError(f"Unknown metric={metric!r}")

        vals = np.asarray(vals, dtype=float)
        vals_signed = np.asarray(vals_signed, dtype=float)

        labels = order
        n = len(labels)
        if n == 0:
            raise ValueError("No TierCases to plot (empty subset).")

        angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
        angles_closed = np.r_[angles, angles[0]]
        vals_closed = np.r_[vals, vals[0]]

        fig, ax = plt.subplots(figsize=figsize, subplot_kw={"projection": "polar"})
        ax.plot(angles_closed, vals_closed, linewidth=line_width, label=f"{metric} vs {ref}")
        ax.fill(angles_closed, vals_closed, alpha=fill_alpha)

        if show_points:
            ax.plot(angles, vals, "o", markersize=marker_size)

        if show_point_labels:
            for ang, val_plot, val_raw in zip(angles, vals, vals_signed):
                if (not np.isfinite(val_plot)) or (val_plot < float(label_min_value)):
                    continue
                ax.text(ang, float(val_plot) + 0.04, f"{val_raw:.2f}", ha="center", va="center")

        ax.set_theta_offset(np.pi / 2.0)
        ax.set_theta_direction(-1)

        ax.set_xticks(angles)
        ax.set_xticklabels(labels)

        if rotate_labels:
            for lab, ang in zip(ax.get_xticklabels(), angles):
                ang_deg = np.degrees(ang)
                rot = 90 - ang_deg
                if rot < -90:
                    rot += 180
                if rot > 90:
                    rot -= 180
                lab.set_rotation(rot)
                lab.set_verticalalignment("center")
                lab.set_horizontalalignment("center")
            ax.tick_params(axis="x", pad=label_pad)

        ax.set_rlabel_position(90)
        ax.set_ylabel(r_label)

        if rmax is None:
            vmax = np.nanmax(vals)
            rmax = float(vmax) if np.isfinite(vmax) and vmax > 0 else 1.0
        rmax = float(rmax)
        if rmax <= 0:
            rmax = 1.0
        ax.set_ylim(0.0, rmax)

        if title is None:
            title = rf"b_{{ij}} radar vs {ref}  ({r_label})"
        ax.set_title(self._plot_title(title), pad=18)

        ax.legend(
            loc=legend_loc,
            bbox_to_anchor=legend_bbox_to_anchor,
            ncol=legend_ncol,
            frameon=True,
        )

        self.save_plot(
            fig,
            out_dir,
            f"radar_bij_{metric}_ref_{ref}.pdf",
            prefix=self.cfg.plot_name_prefix,
            dpi=c.save_dpi,
        )
        plt.show()
        return fig, ax

    def plot_variance_ratio(
        self,
        out_dir: str | Path | None = None,
        tiercases: list[str] | None = None,
        figsize: tuple[float, float] = (9, 3.2),
    ) -> tuple[plt.Figure, Any]:

        out_dir = _ensure_dir(out_dir)
        self._require_fit()
        c = self.cfg

        if "sigma_eps_tc" not in self.idata.posterior:
            raise RuntimeError("Need hetero=True to compute σ_eps_tc / σ_run.")

        sig_run = self._post("sigma_run").ravel()            # (S,)
        sig_eps_tc = self._post("sigma_eps_tc")              # (S, n_tc)

        t_sd_factor = 1.0
        if "nu_minus2" in self.idata.posterior:
            nu = self._post("nu_minus2").ravel() + 2.0
            t_sd_factor = np.sqrt(nu / np.maximum(nu - 2.0, 1e-12))

        tc_levels = list(self.coords["TierCase"])
        order, idx = self._tc_subset(tiercases)

        # ratio draws
        ratio = (sig_eps_tc[:, idx] * t_sd_factor[:, None]) / sig_run[:, None]

        med = np.median(ratio, axis=0)
        lo = np.quantile(ratio, c.ci_lo, axis=0)
        hi = np.quantile(ratio, c.ci_hi, axis=0)

        x = np.arange(len(order))

        fig, ax = plt.subplots(figsize=figsize)

        ax.errorbar(
            x,
            med,
            yerr=[med - lo, hi - med],
            fmt="o",
            capsize=4,
        )

        ax.axhline(1.0, linewidth=1.5)  # equal contribution line

        ax.set_xticks(x)
        ax.set_xticklabels(order)
        ax.set_ylabel(r"$\sigma_{\epsilon,ij}^{\mathrm{eff}} / \sigma_{\mathrm{run}}$")
        ax.set_title(self._plot_title("Residual vs run variability ratio (posterior 5–95% + median)"))
        ax.grid(True, axis="y", alpha=0.35)

        plt.tight_layout()
        self.save_plot(fig, out_dir, "variance_ratio_eps_over_run.pdf", prefix=self.cfg.plot_name_prefix, dpi=c.save_dpi)
        plt.show()
        return fig, ax

    def plot_prob_residual_gt_run(
        self,
        out_dir: str | Path | None = None,
        tiercases: list[str] | None = None,
        figsize: tuple[float, float] = (9.0, 3.2),
    ) -> tuple[plt.Figure, Any]:

        out_dir = _ensure_dir(out_dir)
        self._require_fit()
        c = self.cfg

        if "sigma_eps_tc" not in self.idata.posterior:
            raise RuntimeError("Need hetero=True (sigma_eps_tc in posterior).")

        # posterior draws
        sig_eps_tc = self._post("sigma_eps_tc")   # (S, n_tc)
        sig_run = self._post("sigma_run").ravel() # (S,)

        t_sd_factor = 1.0
        if "nu_minus2" in self.idata.posterior:
            nu = self._post("nu_minus2").ravel() + 2.0
            t_sd_factor = np.sqrt(nu / np.maximum(nu - 2.0, 1e-12))

        order, idx = self._tc_subset(tiercases)

        probs = []
        for i in idx:
            ratio = (sig_eps_tc[:, i] * t_sd_factor) / sig_run
            p = np.mean(ratio > 1.0)
            probs.append(p)

        probs = np.array(probs)

        # ---- plot ----
        x = np.arange(len(order))
        fig, ax = plt.subplots(figsize=figsize)

        ax.scatter(x, probs, s=45)
        ax.set_xticks(x)
        ax.set_xticklabels(order)
        ax.set_ylim(0.0, 1.0)

        ax.axhline(0.5, linestyle="--", linewidth=1)
        ax.set_ylabel(r"$P(\sigma_{\epsilon,ij}^{\mathrm{eff}}/\sigma_{\mathrm{run}} > 1)$")
        ax.set_title(self._plot_title("Probability residual variability exceeds aleatory variability"))
        ax.grid(True, axis="y", alpha=0.35)

        plt.tight_layout()
        self.save_plot(fig, out_dir, "prob_residual_gt_run.pdf", prefix=self.cfg.plot_name_prefix, dpi=c.save_dpi)
        plt.show()
        return fig, ax

    def plot_variance_budget(
        self,
        out_dir: str | Path | None = None,
        *,
        figsize: tuple[float, float] = (11.0, 4.6),
        show_values: bool = True,
        ratio_refline: float = 1.0,
    ) -> tuple[plt.Figure, Any]:
        """
        Produces a 2-row figure:
          Row 1 (3 panels): run vs residual {variance, std dev, multiplicative scatter exp(sigma)}
          Row 2 (2 panels): variance budget {absolute, relative}
        """
        out_dir = _ensure_dir(out_dir)
        self._require_fit()
        c = self.cfg
        enc = self._enc
        assert enc is not None

        # --- get posterior draws for run + residual variance ---
        sig_run = self._post("sigma_run").ravel()  # (S,)
        var_run = sig_run**2

        t_var_factor = 1.0
        if "nu_minus2" in self.idata.posterior:
            nu = self._post("nu_minus2").ravel() + 2.0
            t_var_factor = nu / np.maximum(nu - 2.0, 1e-12)

        if "sigma_eps_tc" in self.idata.posterior:
            sig_eps_tc = self._post("sigma_eps_tc")      # (S, n_tc)
            sig_obs = sig_eps_tc[:, enc["tc_idx"]]       # (S, n_obs)
            var_eps = np.mean((sig_obs**2) * t_var_factor[:, None], axis=1)  # (S,)
            # an "effective" residual sigma for the global run-vs-residual comparison:
            sig_eps_eff = np.sqrt(var_eps)
        elif "sigma_eps" in self.idata.posterior:
            sig_eps = self._post("sigma_eps").ravel()
            var_eps = (sig_eps**2) * t_var_factor
            sig_eps_eff = np.sqrt(var_eps)
        else:
            var_eps = np.full_like(var_run, np.nan)
            sig_eps_eff = np.full_like(sig_run, np.nan)

        # posterior summaries (med, lo, hi)
        def _summ(v: np.ndarray) -> tuple[float, float, float]:
            return (
                float(np.nanmedian(v)),
                float(np.nanquantile(v, c.ci_lo)),
                float(np.nanquantile(v, c.ci_hi)),
            )

        run_var_med, run_var_lo, run_var_hi = _summ(var_run)
        eps_var_med, eps_var_lo, eps_var_hi = _summ(var_eps)

        run_sd_med, run_sd_lo, run_sd_hi = _summ(sig_run)
        eps_sd_med, eps_sd_lo, eps_sd_hi = _summ(sig_eps_eff)

        run_mult_med, run_mult_lo, run_mult_hi = _summ(np.exp(sig_run))
        eps_mult_med, eps_mult_lo, eps_mult_hi = _summ(np.exp(sig_eps_eff))

        # --- variance budget table (4 components) ---
        tab = self.variance_budget_table()

        # ============================
        # Plot
        # ============================
        fig = plt.figure(figsize=figsize, constrained_layout=True)
        gs = fig.add_gridspec(2, 6)

        ax_var = fig.add_subplot(gs[0, 0:2])
        ax_sd  = fig.add_subplot(gs[0, 2:4])
        ax_mul = fig.add_subplot(gs[0, 4:6])

        ax_abs = fig.add_subplot(gs[1, 0:4])
        ax_rel = fig.add_subplot(gs[1, 4:6])

        # ---------- Row 1: run vs residual ----------
        labels = ["run (aleatory)", "residual"]
        x = np.arange(2)

        # variance
        ax_var.bar(x, [run_var_med, eps_var_med])
        ax_var.set_title(self._plot_title("Variance"))
        ax_var.set_ylabel(r"$\sigma^2$ (edp-scale)")
        ax_var.set_xticks(x)
        ax_var.set_xticklabels(labels)
        ax_var.grid(True, axis="y", alpha=0.3)
        if show_values:
            ax_var.text(x[0], run_var_med, f"{run_var_med:.4f}", ha="center", va="bottom")
            ax_var.text(x[1], eps_var_med, f"{eps_var_med:.4f}", ha="center", va="bottom")

        # std dev
        ax_sd.bar(x, [run_sd_med, eps_sd_med])
        ax_sd.set_title(self._plot_title("Std. deviation"))
        ax_sd.set_ylabel(r"$\sigma$ (edp-scale)")
        ax_sd.set_xticks(x)
        ax_sd.set_xticklabels(labels)
        ax_sd.grid(True, axis="y", alpha=0.3)
        if show_values:
            ax_sd.text(x[0], run_sd_med, f"{run_sd_med:.3f}", ha="center", va="bottom")
            ax_sd.text(x[1], eps_sd_med, f"{eps_sd_med:.3f}", ha="center", va="bottom")

        # multiplicative scatter
        ax_mul.bar(x, [run_mult_med, eps_mult_med])
        ax_mul.set_title(self._plot_title("Multiplicative scatter (1σ)"))
        ax_mul.set_ylabel(r"$\exp(\sigma)$ factor")
        ax_mul.set_xticks(x)
        ax_mul.set_xticklabels(labels)
        ax_mul.grid(True, axis="y", alpha=0.3)
        if show_values:
            ax_mul.text(x[0], run_mult_med, f"×{run_mult_med:.2f}", ha="center", va="bottom")
            ax_mul.text(x[1], eps_mult_med, f"×{eps_mult_med:.2f}", ha="center", va="bottom")

        # ---------- Row 2: budget absolute ----------
        comp = tab["component"].tolist()
        vmed = tab["var_med"].to_numpy(dtype=float)

        y = np.arange(len(comp))
        ax_abs.barh(y, vmed)
        ax_abs.set_yticks(y)
        ax_abs.set_yticklabels(comp)
        ax_abs.invert_yaxis()
        ax_abs.set_xlabel("Variance (edp-scale)")
        ax_abs.set_title(self._plot_title("Variance budget (absolute)"))
        ax_abs.grid(True, axis="x", alpha=0.3)

        if show_values:
            xmax = float(np.nanmax(vmed)) if np.isfinite(np.nanmax(vmed)) else 1.0
            pad = 0.015 * xmax
            for yi, vv in zip(y, vmed):
                ax_abs.text(vv + pad, yi, f"{vv:.4f}", va="center")

        # ---------- Row 2: budget relative ----------
        total = float(np.nansum(vmed))
        if total > 0:
            pct = 100.0 * vmed / total
        else:
            pct = np.full_like(vmed, np.nan)

        left = 0.0
        for p, name in zip(pct, comp):
            ax_rel.barh([0], [p], left=[left])
            if np.isfinite(p) and p >= 6:
                ax_rel.text(left + p / 2, 0, f"{p:.1f}%", ha="center", va="center")
            left += float(p) if np.isfinite(p) else 0.0

        ax_rel.set_xlim(0, 100)
        ax_rel.set_yticks([])
        ax_rel.set_xlabel("Percent of total (%)")
        ax_rel.set_title(self._plot_title("Variance budget (relative)"))
        ax_rel.grid(True, axis="x", alpha=0.3)

        self.save_plot(fig, out_dir, "variance_budget.pdf", prefix=self.cfg.plot_name_prefix, dpi=c.save_dpi)
        plt.show()
        return fig, (ax_var, ax_sd, ax_mul, ax_abs, ax_rel)

    def plot_posterior_r2(self, out_dir=None) -> tuple[plt.Figure, Any]:
        out_dir = _ensure_dir(out_dir)
        self._require_fit()

        df = self.posterior_predictive_r2()

        # recompute full distributions
        enc = self._enc
        y = enc["y"]
        tc_idx = enc["tc_idx"]
        st_idx = enc["st_idx"]
        rk_idx = enc["rk_idx"]

        mu0 = self._post("mu0").ravel()
        mu_tc = self._post("mu_tc")
        delta = self._post("delta_st")
        b_run = self._post("b_run")

        S = mu_tc.shape[0]
        var_y = np.var(y, ddof=1)

        r2_marg = []
        r2_cond = []

        for s in range(S):
            mu_no_run = mu0[s] + mu_tc[s, tc_idx] + delta[s, st_idx]
            mu_with_run = mu_no_run + b_run[s, rk_idx]

            r2_marg.append(1 - np.var(y - mu_no_run, ddof=1) / var_y)
            r2_cond.append(1 - np.var(y - mu_with_run, ddof=1) / var_y)

        fig, ax = plt.subplots(figsize=(5, 3))
        ax.hist(r2_marg, bins=30, alpha=0.5, label="Marginal (no run)")
        ax.hist(r2_cond, bins=30, alpha=0.5, label="Conditional (with run)")
        ax.set_xlabel("Posterior predictive $R^2$")
        ax.set_ylabel("Frequency")
        ax.legend()
        ax.set_title(self._plot_title("Posterior predictive $R^2$ distribution"))

        self.save_plot(fig, out_dir, "posterior_r2.pdf", prefix=self.cfg.plot_name_prefix, dpi=self.cfg.save_dpi)
        plt.show()
        return fig, ax

    def plot_axiswise_modeling_decomposition(
        self,
        *,
        out_dir: str | Path | None = None,
        tiercases: list[str] | None = None,
        ratio_mode: Literal["var_over_sigma", "var_over_sigma2"] = "var_over_sigma",
        figsize: tuple[float, float] = (11.0, 4.5),
        filename: str = "axiswise_modeling_decomposition.pdf",
        show_pct_labels: bool = True,
        show_box_whiskers: bool = True,
        box_width: float = 0.28,
    ) -> tuple[plt.Figure, np.ndarray, pd.DataFrame]:
        """
        Visual summary of axis-wise decomposition:
          Panel 1: posterior median + CrI of Var(tau), Var(kappa), Var(gamma)
          Panel 2: posterior median + CrI of normalized ratios vs sigma_run
          Panel 3: posterior median + CrI of percent contribution to total modeling variance
        """
        out_dir = _ensure_dir(out_dir)
        c = self.cfg

        tab, draws_tab = self.axiswise_modeling_decomposition_table(
            tiercases=tiercases,
            ratio_mode=ratio_mode,
            return_draws=True,
        )

        fig, axes = plt.subplots(1, 3, figsize=figsize, constrained_layout=True)
        ax0, ax1, ax2 = axes

        comp = tab["component"].tolist()
        y = np.arange(len(comp))

        vmed = tab["var_med"].to_numpy(dtype=float)
        vlo = tab["var_lo"].to_numpy(dtype=float)
        vhi = tab["var_hi"].to_numpy(dtype=float)

        rmed = tab["ratio_med"].to_numpy(dtype=float)
        rlo = tab["ratio_lo"].to_numpy(dtype=float)
        rhi = tab["ratio_hi"].to_numpy(dtype=float)

        pmed = tab["pct_med"].to_numpy(dtype=float)
        plo = tab["pct_lo"].to_numpy(dtype=float)
        phi = tab["pct_hi"].to_numpy(dtype=float)

        if show_box_whiskers:
            v_data = [
                draws_tab["var_tau"].to_numpy(dtype=float),
                draws_tab["var_kappa"].to_numpy(dtype=float),
                draws_tab["var_gamma"].to_numpy(dtype=float),
            ]
            bp0 = ax0.boxplot(
                v_data,
                positions=y,
                vert=False,
                widths=box_width,
                whis=(100.0 * c.ci_lo, 100.0 * c.ci_hi),
                showfliers=False,
                patch_artist=True,
                manage_ticks=False,
            )
            for b in bp0["boxes"]:
                b.set_facecolor((1.0, 1.0, 1.0, 0.0))
                b.set_edgecolor("black")
                b.set_linewidth(1.0)
            for w in bp0["whiskers"]:
                w.set_color("black")
                w.set_linewidth(1.0)
            for cp in bp0["caps"]:
                cp.set_color("black")
                cp.set_linewidth(1.0)
            for mline in bp0["medians"]:
                mline.set_color("black")
                mline.set_linewidth(1.2)
            ax0.plot(vmed, y, "o", markersize=4.5, zorder=4)
        else:
            ax0.errorbar(vmed, y, xerr=[vmed - vlo, vhi - vmed], fmt="o", capsize=4)
        ax0.set_yticks(y)
        ax0.set_yticklabels(comp)
        ax0.invert_yaxis()
        ax0.set_xlabel("Variance")
        ax0.set_title(self._plot_title("Axis variance components"))
        ax0.grid(True, axis="x", alpha=0.30)

        ratio_label = str(tab["ratio_label"].iloc[0]) if len(tab) > 0 else "Ratio"
        if show_box_whiskers:
            r_data = [
                draws_tab["ratio_tau"].to_numpy(dtype=float),
                draws_tab["ratio_kappa"].to_numpy(dtype=float),
                draws_tab["ratio_gamma"].to_numpy(dtype=float),
            ]
            bp1 = ax1.boxplot(
                r_data,
                positions=y,
                vert=False,
                widths=box_width,
                whis=(100.0 * c.ci_lo, 100.0 * c.ci_hi),
                showfliers=False,
                patch_artist=True,
                manage_ticks=False,
            )
            for b in bp1["boxes"]:
                b.set_facecolor((1.0, 1.0, 1.0, 0.0))
                b.set_edgecolor("black")
                b.set_linewidth(1.0)
            for w in bp1["whiskers"]:
                w.set_color("black")
                w.set_linewidth(1.0)
            for cp in bp1["caps"]:
                cp.set_color("black")
                cp.set_linewidth(1.0)
            for mline in bp1["medians"]:
                mline.set_color("black")
                mline.set_linewidth(1.2)
            ax1.plot(rmed, y, "o", markersize=4.5, zorder=4)
        else:
            ax1.errorbar(rmed, y, xerr=[rmed - rlo, rhi - rmed], fmt="o", capsize=4)
        ax1.set_yticks(y)
        ax1.set_yticklabels([])
        ax1.invert_yaxis()
        ax1.set_xlabel(ratio_label)
        ax1.set_title(self._plot_title("Normalized by aleatory"))
        ax1.grid(True, axis="x", alpha=0.30)

        ax2.barh(y, pmed, alpha=0.75)
        ax2.errorbar(
            pmed,
            y,
            xerr=[pmed - plo, phi - pmed],
            fmt="none",
            capsize=4,
            linewidth=1.2,
            color="black",
        )
        ax2.set_yticks(y)
        ax2.set_yticklabels([])
        ax2.invert_yaxis()
        ax2.set_xlim(0.0, 100.0)
        ax2.set_xlabel("Percent of total modeling variance (%)")
        ax2.set_title(self._plot_title("Relative contribution"))
        ax2.grid(True, axis="x", alpha=0.30)

        if show_pct_labels:
            for yi, pv in enumerate(pmed):
                ax2.text(min(float(pv) + 1.0, 99.0), yi, f"{pv:.1f}%", va="center")

        self.save_plot(fig, out_dir, filename, prefix=self.cfg.plot_name_prefix, dpi=c.save_dpi)
        plt.show()
        return fig, axes, tab

    def plot_axiswise_percentage_bars(
        self,
        *,
        out_dir: str | Path | None = None,
        tiercases: list[str] | None = None,
        ratio_mode: Literal["var_over_sigma", "var_over_sigma2"] = "var_over_sigma",
        figsize: tuple[float, float] = (7.2, 4.2),
        filename: str = "axiswise_percentage_bars.pdf",
        annotate: bool = True,
    ) -> tuple[plt.Figure, plt.Axes, pd.DataFrame]:
        """
        Bar plot of axis-wise percentage contribution to total modeling variance,
        with credible-interval whiskers from posterior decomposition draws.
        """
        out_dir = _ensure_dir(out_dir)
        c = self.cfg

        tab = self.axiswise_modeling_decomposition_table(
            tiercases=tiercases,
            ratio_mode=ratio_mode,
            return_draws=False,
        )

        comp = tab["component"].tolist()
        y = np.arange(len(comp))
        pmed = tab["pct_med"].to_numpy(dtype=float)
        plo = tab["pct_lo"].to_numpy(dtype=float)
        phi = tab["pct_hi"].to_numpy(dtype=float)

        fig, ax = plt.subplots(figsize=figsize)
        ax.barh(y, pmed, alpha=0.80)
        ax.errorbar(
            pmed,
            y,
            xerr=[pmed - plo, phi - pmed],
            fmt="none",
            capsize=4,
            linewidth=1.2,
            color="black",
        )

        ax.set_yticks(y)
        ax.set_yticklabels(comp)
        ax.invert_yaxis()
        ax.set_xlim(0.0, 100.0)
        ax.set_xlabel("Percent of total modeling variance (%)")
        ax.set_title(self._plot_title("Axis-wise variance percentage"))
        ax.grid(True, axis="x", alpha=0.30)
        ax.grid(False, axis="y")

        if annotate:
            for yi, pv in enumerate(pmed):
                ax.text(min(float(pv) + 1.0, 99.0), yi, f"{pv:.1f}%", va="center")

        fig.tight_layout()
        self.save_plot(fig, out_dir, filename, prefix=self.cfg.plot_name_prefix, dpi=c.save_dpi)
        plt.show()
        return fig, ax, tab

    def plot_observed_vs_posterior_mean(
        self,
        *,
        out_dir: str | Path | None = None,
        original_edp_scale: bool = False,
        include_run: bool = True,
        color_by: Literal["none", "tiercase", "station"] = "tiercase",
        figsize: tuple[float, float] = (6.0, 5.5),
        alpha: float = 0.45,
        s: float = 20.0,
        filename: str = "observed_vs_posterior_mean.pdf",
    ) -> tuple[plt.Figure, Any]:
        """
        Scatter of observed values versus posterior mean fitted values.

        Parameters
        ----------
        include_run
            If True, uses posterior mean including run effect.
            If False, uses posterior mean without run effect.
        original_edp_scale
            If True, plots in original EDP scale (exp of log-space values).
        color_by
            "none", "tiercase", or "station" color grouping.
        """
        out_dir = _ensure_dir(out_dir)
        self._require_fit()
        c = self.cfg

        if color_by not in {"none", "tiercase", "station"}:
            raise ValueError("color_by must be one of: 'none', 'tiercase', 'station'.")

        df_fit = self.posterior_mean_fitted().copy()
        y_obs = df_fit["_y"].to_numpy(dtype=float)
        y_hat_col = "_yhat_mean_with_run" if include_run else "_yhat_mean_no_run"
        y_hat = df_fit[y_hat_col].to_numpy(dtype=float)

        y_obs_plot = _to_plot_edp_scale(y_obs, original_edp_scale)
        y_hat_plot = _to_plot_edp_scale(y_hat, original_edp_scale)

        finite = np.isfinite(y_obs_plot) & np.isfinite(y_hat_plot)
        y_obs_plot = y_obs_plot[finite]
        y_hat_plot = y_hat_plot[finite]
        df_plot = df_fit.loc[finite].copy()

        if y_obs_plot.size == 0:
            raise ValueError("No finite points available to plot.")

        fig, ax = plt.subplots(figsize=figsize)

        hue_col = None
        if color_by == "tiercase":
            hue_col = c.tiercase_col
        elif color_by == "station":
            hue_col = c.station_col

        if hue_col is None:
            ax.scatter(y_obs_plot, y_hat_plot, alpha=alpha, s=s)
        else:
            sns.scatterplot(
                data=df_plot.assign(_y_obs_plot=y_obs_plot, _y_hat_plot=y_hat_plot),
                x="_y_obs_plot",
                y="_y_hat_plot",
                hue=hue_col,
                alpha=alpha,
                s=s,
                ax=ax,
                legend="brief",
            )

        xy_min = float(np.nanmin([np.nanmin(y_obs_plot), np.nanmin(y_hat_plot)]))
        xy_max = float(np.nanmax([np.nanmax(y_obs_plot), np.nanmax(y_hat_plot)]))
        if not np.isfinite(xy_min) or not np.isfinite(xy_max) or (xy_min == xy_max):
            xy_min, xy_max = 0.0, 1.0

        ax.plot([xy_min, xy_max], [xy_min, xy_max], linestyle="--", linewidth=1.3)
        ax.set_xlim(xy_min, xy_max)
        ax.set_ylim(xy_min, xy_max)

        lbl_scale = _edp_scale_label(original_edp_scale)
        ax.set_xlabel(f"Observed ({lbl_scale})")
        y_label_mode = "with run" if include_run else "no run"
        ax.set_ylabel(f"Posterior mean fitted ({lbl_scale}, {y_label_mode})")
        ax.set_title(self._plot_title("Observed vs posterior mean"))
        ax.grid(True, alpha=0.3)

        r = np.corrcoef(y_obs_plot, y_hat_plot)[0, 1] if y_obs_plot.size > 1 else np.nan
        rmse = float(np.sqrt(np.mean((y_obs_plot - y_hat_plot) ** 2)))
        ax.text(
            0.02,
            0.98,
            f"N={y_obs_plot.size}\nr={r:.3f}\nRMSE={rmse:.3g}",
            transform=ax.transAxes,
            va="top",
            ha="left",
        )

        if hue_col is not None:
            leg = ax.get_legend()
            if leg is not None:
                leg.set_title(hue_col)

        fig.tight_layout()
        self.save_plot(fig, out_dir, filename, prefix=self.cfg.plot_name_prefix, dpi=c.save_dpi)
        plt.show()
        return fig, ax

    def plot_station_posterior_distributions(
        self,
        *,
        out_dir: str | Path | None = None,
        stations: list[str] | Literal["all"] | None = "all",
        mode: Literal["absolute", "difference"] = "absolute",
        ref_station: str | None = None,
        order_by: Literal["median", "input"] = "median",
        figsize: tuple[float, float] = (9.0, 5.5),
        filename: str = "station_posterior_distributions.pdf",
        show_credible: bool = True,
        violin_alpha: float = 0.30,
        box_width: float = 0.35,
    ) -> tuple[plt.Figure, Any]:
        """
        Compare posterior distributions across stations using posterior draws of
        station effects (delta_st).

        mode:
          - "absolute":  plots delta_st by station
          - "difference": plots delta_st - delta_ref by station

                Credible intervals are shown as horizontal boxplots when
                ``show_credible=True`` (boxes + whiskers).
        """
        out_dir = _ensure_dir(out_dir)
        self._require_fit()
        c = self.cfg

        st_all = [str(x) for x in self.coords["Station"]]
        if stations is None or stations == "all":
            st_sel = st_all
        else:
            st_req = [str(s) for s in stations]
            st_sel = [s for s in st_req if s in st_all]

        if len(st_sel) == 0:
            raise ValueError("No valid stations selected.")
        if mode not in {"absolute", "difference"}:
            raise ValueError("mode must be one of: 'absolute', 'difference'.")
        if order_by not in {"median", "input"}:
            raise ValueError("order_by must be one of: 'median', 'input'.")

        idx = np.array([st_all.index(s) for s in st_sel], dtype=int)
        delta = self._post("delta_st")[:, idx]  # (S, K)

        if mode == "difference":
            ref = str(ref_station) if ref_station is not None else str(c.station_col)
            if ref_station is None:
                ref = st_sel[0]
            if ref not in st_all:
                raise KeyError(f"ref_station={ref!r} not found. Available: {st_all}")
            iref = st_all.index(ref)
            delta = delta - self._post("delta_st")[:, [iref]]
            xlabel = rf"$\delta_s - \delta_{{{ref}}}$"
            title = f"Posterior station effects (difference vs {ref})"
        else:
            xlabel = r"$\delta_s$"
            title = "Posterior station effects"

        med = np.median(delta, axis=0)
        lo = np.quantile(delta, c.ci_lo, axis=0)
        hi = np.quantile(delta, c.ci_hi, axis=0)

        if order_by == "median":
            ord_idx = np.argsort(med)
            st_sel = [st_sel[i] for i in ord_idx]
            delta = delta[:, ord_idx]
            med = med[ord_idx]
            lo = lo[ord_idx]
            hi = hi[ord_idx]

        y = np.arange(len(st_sel))
        data = [delta[:, j].ravel() for j in range(delta.shape[1])]

        fig, ax = plt.subplots(figsize=figsize)
        parts = ax.violinplot(
            data,
            positions=y,
            vert=False,
            widths=0.80,
            showmeans=False,
            showextrema=False,
        )
        for body in parts["bodies"]:
            body.set_alpha(violin_alpha)

        if show_credible:
            bp = ax.boxplot(
                data,
                positions=y,
                vert=False,
                widths=box_width,
                whis=(100.0 * c.ci_lo, 100.0 * c.ci_hi),
                showfliers=False,
                patch_artist=True,
                manage_ticks=False,
            )
            for b in bp["boxes"]:
                b.set_facecolor((1.0, 1.0, 1.0, 0.0))
                b.set_edgecolor("black")
                b.set_linewidth(1.0)
            for w in bp["whiskers"]:
                w.set_color("black")
                w.set_linewidth(1.0)
            for ccap in bp["caps"]:
                ccap.set_color("black")
                ccap.set_linewidth(1.0)
            for mline in bp["medians"]:
                mline.set_color("black")
                mline.set_linewidth(1.2)
        ax.plot(med, y, "o", markersize=4.5, zorder=4)

        ax.axvline(0.0, linewidth=1.2, color="black", alpha=0.7)
        ax.set_yticks(y)
        ax.set_yticklabels(st_sel)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Station")
        ax.set_title(self._plot_title(title))
        ax.grid(True, axis="x", alpha=0.35)
        ax.grid(False, axis="y")

        fig.tight_layout()
        self.save_plot(fig, out_dir, filename, prefix=self.cfg.plot_name_prefix, dpi=c.save_dpi)
        plt.show()
        return fig, ax

    def plot_sigma_eps_by_tiercase(
        self,
        *,
        out_dir: str | Path | None = None,
        tiercases: list[str] | None = None,
        order_by: Literal["tier", "case", "input", "median"] = "tier",
        effective_student_t_sigma: bool = True,
        figsize: tuple[float, float] = (9.0, 5.5),
        filename: str = "sigma_eps_by_tiercase.pdf",
        show_credible: bool = True,
        violin_alpha: float = 0.30,
        box_width: float = 0.35,
    ) -> tuple[plt.Figure, Any]:
        """
        Compare posterior sigma_ij across TierCases using horizontal violin plots,
        with credible-interval box/whisker overlay and median markers.

        Parameters
        ----------
        effective_student_t_sigma
            If True and Student-t is used, plots effective residual sigma:
            sigma_eff = sigma_eps * sqrt(nu/(nu-2)).
        """
        out_dir = _ensure_dir(out_dir)
        self._require_fit()
        c = self.cfg

        order, idx = self._tc_subset(tiercases)
        if len(order) == 0:
            raise ValueError("No TierCases available to plot.")

        if "sigma_eps_tc" in self.idata.posterior:
            sig = self._post("sigma_eps_tc")[:, idx]
        elif "sigma_eps" in self.idata.posterior:
            sig_base = self._post("sigma_eps").ravel()
            sig = np.repeat(sig_base[:, None], repeats=len(order), axis=1)
        else:
            raise RuntimeError("No residual sigma variable found in posterior (sigma_eps_tc/sigma_eps).")

        if effective_student_t_sigma and ("nu_minus2" in self.idata.posterior):
            nu = self._post("nu_minus2").ravel() + 2.0
            t_factor = np.sqrt(nu / np.maximum(nu - 2.0, 1e-12))
            sig = sig * t_factor[:, None]

        med = np.median(sig, axis=0)
        lo = np.quantile(sig, c.ci_lo, axis=0)
        hi = np.quantile(sig, c.ci_hi, axis=0)

        if order_by == "median":
            ord_idx = np.argsort(med)
            order = [order[i] for i in ord_idx]
            sig = sig[:, ord_idx]
            med = med[ord_idx]
            lo = lo[ord_idx]
            hi = hi[ord_idx]
        elif order_by in {"tier", "case", "input"}:
            order_target = _order_tiercases(order, order_by=order_by)
            pos = {tc: i for i, tc in enumerate(order)}
            ord_idx = np.array([pos[tc] for tc in order_target], dtype=int)
            order = order_target
            sig = sig[:, ord_idx]
            med = med[ord_idx]
            lo = lo[ord_idx]
            hi = hi[ord_idx]
        else:
            raise ValueError("order_by must be one of: 'tier', 'case', 'input', 'median'.")

        y = np.arange(len(order))
        data = [sig[:, j].ravel() for j in range(sig.shape[1])]

        fig, ax = plt.subplots(figsize=figsize)
        parts = ax.violinplot(
            data,
            positions=y,
            vert=False,
            widths=0.80,
            showmeans=False,
            showextrema=False,
        )
        for body in parts["bodies"]:
            body.set_alpha(violin_alpha)

        if show_credible:
            bp = ax.boxplot(
                data,
                positions=y,
                vert=False,
                widths=box_width,
                whis=(100.0 * c.ci_lo, 100.0 * c.ci_hi),
                showfliers=False,
                patch_artist=True,
                manage_ticks=False,
            )
            for b in bp["boxes"]:
                b.set_facecolor((1.0, 1.0, 1.0, 0.0))
                b.set_edgecolor("black")
                b.set_linewidth(1.0)
            for w in bp["whiskers"]:
                w.set_color("black")
                w.set_linewidth(1.0)
            for ccap in bp["caps"]:
                ccap.set_color("black")
                ccap.set_linewidth(1.0)
            for mline in bp["medians"]:
                mline.set_color("black")
                mline.set_linewidth(1.2)

        ax.plot(med, y, "o", markersize=4.5, zorder=4)
        ax.set_yticks(y)
        ax.set_yticklabels(order)
        ax.set_ylabel("TierCase")
        if effective_student_t_sigma and ("nu_minus2" in self.idata.posterior):
            ax.set_xlabel(r"$\sigma^{\mathrm{eff}}_{\epsilon,ij}$")
            ttl = "Posterior residual sigma by TierCase (effective Student-t scale)"
        else:
            ax.set_xlabel(r"$\sigma_{\epsilon,ij}$")
            ttl = "Posterior residual sigma by TierCase"
        ax.set_title(self._plot_title(ttl))
        ax.grid(True, axis="x", alpha=0.35)
        ax.grid(False, axis="y")

        fig.tight_layout()
        self.save_plot(fig, out_dir, filename, prefix=self.cfg.plot_name_prefix, dpi=c.save_dpi)
        plt.show()
        return fig, ax

    def plot_sigma_stability_summary(
        self,
        *,
        out_dir: str | Path | None = None,
        tiercases: list[str] | None = None,
        ref: str | None = None,
        order_by: Literal["stability", "tier", "case", "input"] = "stability",
        effective_student_t_sigma: bool = True,
        figsize: tuple[float, float] = (13.0, 6.0),
        filename: str = "sigma_stability_summary.pdf",
        violin_alpha: float = 0.28,
        box_width: float = 0.28,
    ) -> tuple[plt.Figure, np.ndarray, pd.DataFrame]:
        """
        Three-panel summary for modeling stability based on sigma_ij posterior draws:

        Panel 1: Posterior sigma_ij violins + CI box/whiskers by TierCase.
        Panel 2: Relative CI width index = (CI_hi - CI_lo) / median.
        Panel 3: Probability of being at least as stable as reference,
                 P(sigma_ij <= sigma_ref).
        """
        out_dir = _ensure_dir(out_dir)
        self._require_fit()
        c = self.cfg
        ref = str(ref or c.ref_tiercase)

        # ---- select TierCases ----
        order, idx = self._tc_subset(tiercases)
        if len(order) == 0:
            raise ValueError("No TierCases available to plot.")
        if ref not in list(self.coords["TierCase"]):
            raise KeyError(f"ref={ref!r} not found in TierCase levels.")

        # ---- sigma posterior draws per TierCase ----
        if "sigma_eps_tc" in self.idata.posterior:
            sig = self._post("sigma_eps_tc")[:, idx]  # (S,K)
        elif "sigma_eps" in self.idata.posterior:
            sig0 = self._post("sigma_eps").ravel()
            sig = np.repeat(sig0[:, None], repeats=len(order), axis=1)
        else:
            raise RuntimeError("No residual sigma variable found in posterior (sigma_eps_tc/sigma_eps).")

        if effective_student_t_sigma and ("nu_minus2" in self.idata.posterior):
            nu = self._post("nu_minus2").ravel() + 2.0
            t_factor = np.sqrt(nu / np.maximum(nu - 2.0, 1e-12))
            sig = sig * t_factor[:, None]

        # ---- summary metrics ----
        med = np.median(sig, axis=0)
        ci_lo = np.quantile(sig, c.ci_lo, axis=0)
        ci_hi = np.quantile(sig, c.ci_hi, axis=0)
        ci_w = ci_hi - ci_lo
        rel_ci_w = ci_w / np.maximum(med, 1e-12)

        tc_all = [str(x) for x in self.coords["TierCase"]]
        iref_all = tc_all.index(ref)
        if "sigma_eps_tc" in self.idata.posterior:
            sig_ref = self._post("sigma_eps_tc")[:, iref_all]
        else:
            sig_ref = self._post("sigma_eps").ravel()
        if effective_student_t_sigma and ("nu_minus2" in self.idata.posterior):
            nu_ref = self._post("nu_minus2").ravel() + 2.0
            t_factor_ref = np.sqrt(nu_ref / np.maximum(nu_ref - 2.0, 1e-12))
            sig_ref = sig_ref * t_factor_ref

        p_le_ref = np.mean(sig <= sig_ref[:, None], axis=0)

        # ---- ordering ----
        if order_by == "stability":
            ord_idx = np.argsort(med)
        elif order_by in {"tier", "case", "input"}:
            target = _order_tiercases(order, order_by=order_by)
            pos = {tc: i for i, tc in enumerate(order)}
            ord_idx = np.array([pos[tc] for tc in target], dtype=int)
        else:
            raise ValueError("order_by must be one of: 'stability', 'tier', 'case', 'input'.")

        order = [order[i] for i in ord_idx]
        sig = sig[:, ord_idx]
        med = med[ord_idx]
        ci_lo = ci_lo[ord_idx]
        ci_hi = ci_hi[ord_idx]
        rel_ci_w = rel_ci_w[ord_idx]
        p_le_ref = p_le_ref[ord_idx]

        # ---- tabular output ----
        tab = pd.DataFrame({
            "TierCase": order,
            "sigma_med": med,
            "sigma_lo": ci_lo,
            "sigma_hi": ci_hi,
            "ci_width_rel": rel_ci_w,
            "p_le_ref": p_le_ref,
            "ref": ref,
        })

        # ---- plotting ----
        y = np.arange(len(order))
        data = [sig[:, j].ravel() for j in range(sig.shape[1])]

        fig, axes = plt.subplots(
            1,
            3,
            figsize=figsize,
            gridspec_kw={"width_ratios": [1.9, 1.05, 1.05]},
            sharey=True,
        )
        ax0, ax1, ax2 = axes

        # Panel 1: posterior shape + CI
        parts = ax0.violinplot(
            data,
            positions=y,
            vert=False,
            widths=0.80,
            showmeans=False,
            showextrema=False,
        )
        for body in parts["bodies"]:
            body.set_alpha(violin_alpha)

        bp = ax0.boxplot(
            data,
            positions=y,
            vert=False,
            widths=box_width,
            whis=(100.0 * c.ci_lo, 100.0 * c.ci_hi),
            showfliers=False,
            patch_artist=True,
            manage_ticks=False,
        )
        for b in bp["boxes"]:
            b.set_facecolor((1.0, 1.0, 1.0, 0.0))
            b.set_edgecolor("black")
            b.set_linewidth(1.0)
        for w in bp["whiskers"]:
            w.set_color("black")
            w.set_linewidth(1.0)
        for ccap in bp["caps"]:
            ccap.set_color("black")
            ccap.set_linewidth(1.0)
        for mline in bp["medians"]:
            mline.set_color("black")
            mline.set_linewidth(1.2)

        ax0.plot(med, y, "o", markersize=4.5, zorder=4)
        ax0.set_yticks(y)
        ax0.set_yticklabels(order)
        if effective_student_t_sigma and ("nu_minus2" in self.idata.posterior):
            ax0.set_xlabel(r"$\sigma^{\mathrm{eff}}_{\epsilon,ij}$")
        else:
            ax0.set_xlabel(r"$\sigma_{\epsilon,ij}$")
        ax0.set_ylabel("TierCase")
        ax0.set_title(self._plot_title("Posterior σ by model"))
        ax0.grid(True, axis="x", alpha=0.35)
        ax0.grid(False, axis="y")

        # Panel 2: relative CI width
        ax1.barh(y, rel_ci_w)
        ax1.set_xlabel(r"$(\mathrm{CI}_{hi}-\mathrm{CI}_{lo})/\mathrm{median}$")
        ax1.set_title(self._plot_title("CI width index"))
        ax1.grid(True, axis="x", alpha=0.30)
        ax1.grid(False, axis="y")

        # Panel 3: probability vs ref
        ax2.barh(y, p_le_ref)
        ax2.axvline(0.5, linestyle="--", linewidth=1.0)
        ax2.set_xlim(0.0, 1.0)
        ax2.set_xlabel(rf"$P(\sigma_{{ij}} \leq \sigma_{{{ref}}})$")
        ax2.set_title(self._plot_title(f"Stability vs {ref}"))
        ax2.grid(True, axis="x", alpha=0.30)
        ax2.grid(False, axis="y")

        fig.tight_layout()
        self.save_plot(fig, out_dir, filename, prefix=self.cfg.plot_name_prefix, dpi=c.save_dpi)
        plt.show()
        return fig, axes, tab

    def plot_sigma_run_probability_bars(
        self,
        *,
        out_dir: str | Path | None = None,
        ref: str | None = None,
        tiercases: list[str] | None = None,
        alpha: float = 0.1,
        prob_mode: Literal["not_exceed", "exceed"] = "not_exceed",
        figsize: tuple[float, float] = (8.0, 4.5),
        filename: str = "equivalence_probability_bars.pdf",
        show_ref: bool = True,
        annotate_beta: bool = True,
        xlim: tuple[float, float] = (0.0, 1.0),
        keep_order: bool = False,
    ) -> tuple[plt.Figure, Any]:

        out_dir = _ensure_dir(out_dir)
        self._require_fit()
        c = self.cfg
        ref = ref or c.ref_tiercase

        if alpha <= 0:
            raise ValueError("alpha must be > 0.")
        if prob_mode not in {"not_exceed", "exceed"}:
            raise ValueError("prob_mode must be one of: 'not_exceed', 'exceed'.")

        df = self.equivalence_sigma_run(ref=ref, alpha=alpha, tiercases=tiercases)

        if prob_mode == "not_exceed":
            df["P_plot"] = df["P_equiv"].to_numpy(dtype=float)
            xlab = rf"$P(|\Delta \mu_{{ij,{ref}}}| \leq {alpha:.2g}\,\sigma_{{run}})$"
            title = rf"Practical non-exceedance to reference {ref} ($\alpha$={alpha:.2g})"
        else:
            df["P_plot"] = 1.0 - df["P_equiv"].to_numpy(dtype=float)
            xlab = rf"$P(|\Delta \mu_{{ij,{ref}}}| > {alpha:.2g}\,\sigma_{{run}})$"
            title = rf"Practical exceedance vs reference {ref} ($\alpha$={alpha:.2g})"

        if not show_ref:
            df = df[df["TierCase"] != ref].copy()

        if keep_order:
            order, _ = self._tc_subset(tiercases)
            if not show_ref:
                order = [tc for tc in order if tc != ref]
            df = (
                df.assign(TierCase=df["TierCase"].astype(str))
                .set_index("TierCase")
                .reindex(order)
                .dropna(subset=["P_plot"])
                .reset_index()
            )
        else:
            df = df.sort_values("P_plot", ascending=True).reset_index(drop=True)

        fig, ax = plt.subplots(figsize=figsize)
        y = np.arange(len(df))
        ax.barh(y, df["P_plot"].values)

        ax.set_yticks(y)
        ax.set_yticklabels(df["TierCase"].values)

        ax.set_xlim(*xlim)
        ax.set_xlabel(xlab)
        ax.set_title(self._plot_title(title))

        for yi, (p, b) in enumerate(zip(df["P_plot"].values, df["beta_med"].values)):
            txt = f"{p:0.2f}" + (f"  (β~{b:+0.2f})" if annotate_beta else "")
            ax.text(min(p + 0.01, xlim[1] - 0.02), yi, txt, va="center")

        ax.grid(True, axis="x", alpha=0.3)
        ax.grid(False, axis="y")
        fig.tight_layout()

        self.save_plot(fig, out_dir, filename, prefix=self.cfg.plot_name_prefix, dpi=c.save_dpi)
        plt.show()
        return fig, ax

    def plot_equivalence_sigma_run_probability_bars_plus_sweep(
        self,
        *,
        out_dir: str | Path | None = None,
        ref: str | None = None,
        tiercases: list[str] | None = None,
        alpha: float = 0.1,
        prob_mode: Literal["not_exceed", "exceed"] = "not_exceed",
        alphas: np.ndarray | None = None,
        figsize: tuple[float, float] = (11.0, 5.5),
        filename: str = "equivalence_sigma_run_probability_bars_plus_sweep.pdf",
        show_ref: bool = True,
        annotate_beta: bool = True,
        prob_cutoff: float | None = None,
        show_bottom_legends: bool = False,
        legend_ncol: int = 4,
        legend_y_offset: float = -0.16,
    ) -> tuple[plt.Figure, Any]:

        out_dir = _ensure_dir(out_dir)
        self._require_fit()
        c = self.cfg
        ref = ref or c.ref_tiercase

        if alpha <= 0:
            raise ValueError("alpha must be > 0.")
        if prob_mode not in {"not_exceed", "exceed"}:
            raise ValueError("prob_mode must be one of: 'not_exceed', 'exceed'.")
        if legend_ncol <= 0:
            raise ValueError("legend_ncol must be >= 1.")

        if alphas is None:
            alphas = np.linspace(0.0, 1.0, 101)
        alphas = np.asarray(alphas, dtype=float)
        if alphas.ndim != 1 or alphas.size == 0:
            raise ValueError("alphas must be a non-empty 1D array.")
        if np.any(~np.isfinite(alphas)):
            raise ValueError("alphas must contain only finite values.")
        if np.any(alphas < 0.0) or np.any(alphas > 1.0):
            raise ValueError("alphas must be within [0, 1].")

        df_bar = self.equivalence_sigma_run(ref=ref, alpha=alpha, tiercases=tiercases)
        if prob_mode == "not_exceed":
            df_bar["P_plot"] = df_bar["P_equiv"].to_numpy(dtype=float)
            bar_xlabel = rf"$P(|\Delta \mu_{{ij,{ref}}}| \leq {alpha:.2g}\,\sigma_{{run}})$"
            bar_title = rf"Probability of non-exceedance to reference {ref} ($\alpha$={alpha:.2g})"
            sweep_ylabel = r"$P(|\Delta\mu|\leq\alpha\sigma_{run})$"
        else:
            df_bar["P_plot"] = 1.0 - df_bar["P_equiv"].to_numpy(dtype=float)
            bar_xlabel = rf"$P(|\Delta \mu_{{ij,{ref}}}| > {alpha:.2g}\,\sigma_{{run}})$"
            bar_title = rf"Probability of exceedance vs reference {ref} ($\alpha$={alpha:.2g})"
            sweep_ylabel = r"$P(|\Delta\mu|>\alpha\sigma_{run})$"

        if not show_ref:
            df_bar = df_bar[df_bar["TierCase"] != ref].copy()
        df_bar = df_bar.sort_values("P_plot", ascending=True).reset_index(drop=True)

        df_sw = self.equivalence_sigma_run_sweep(ref=ref, alphas=alphas, tiercases=tiercases)
        if prob_mode == "not_exceed":
            df_sw["P_plot"] = df_sw["P_equiv"].to_numpy(dtype=float)
        else:
            df_sw["P_plot"] = 1.0 - df_sw["P_equiv"].to_numpy(dtype=float)
        if not show_ref:
            df_sw = df_sw[df_sw["TierCase"] != ref].copy()

        order = list(df_bar["TierCase"].values)
        df_sw["TierCase"] = pd.Categorical(df_sw["TierCase"], categories=order, ordered=True)
        df_sw = df_sw.sort_values(["TierCase", "alpha"])

        palette = sns.color_palette("tab20", n_colors=max(len(order), 1))
        color_map = {tc: palette[i] for i, tc in enumerate(order)}
        bar_colors = [color_map[tc] for tc in order]

        fig = plt.figure(figsize=figsize)
        gs = fig.add_gridspec(nrows=1, ncols=2, width_ratios=[1.0, 1.0])
        ax0 = fig.add_subplot(gs[0, 0])
        ax1 = fig.add_subplot(gs[0, 1])

        # bars
        y = np.arange(len(df_bar))
        ax0.barh(y, df_bar["P_plot"].values, color=bar_colors)
        ax0.set_yticks(y)
        ax0.set_yticklabels(df_bar["TierCase"].values)
        ax0.set_xlim(0.0, 1.0)
        ax0.set_xlabel(bar_xlabel)
        ax0.set_title(self._plot_title(bar_title))

        for yi, (p, b) in enumerate(zip(df_bar["P_plot"].values, df_bar["beta_med"].values)):
            txt = f"{p:0.2f}" + (f"  (β~{b:+0.2f})" if annotate_beta else "")
            ax0.text(min(p + 0.01, 0.98), yi, txt, va="center")

        ax0.grid(True, axis="x", alpha=0.3)
        ax0.grid(False, axis="y")

        # sweep
        for tc in order:
            sub = df_sw[df_sw["TierCase"] == tc]
            if sub.empty:
                continue
            ax1.plot(sub["alpha"].values, sub["P_plot"].values, color=color_map[tc], label=str(tc))

        ax1.axvline(alpha, linestyle="--", linewidth=1.0)
        if prob_cutoff is not None:
            ax1.axhline(prob_cutoff, linestyle="--", linewidth=1.0)

        ax1.set_xlim(float(alphas.min()), float(alphas.max()))
        ax1.set_ylim(0.0, 1.0)
        ax1.set_xlabel(r"$\alpha$")
        ax1.set_ylabel(sweep_ylabel)
        ax1.set_title(self._plot_title("Equivalence sweep"))
        ax1.grid(True, alpha=0.3)

        if show_bottom_legends and len(order) > 0:
            handles = [Patch(facecolor=color_map[tc], edgecolor="none", label=str(tc)) for tc in order]
            ax0.legend(
                handles=handles,
                loc="upper center",
                bbox_to_anchor=(0.5, legend_y_offset),
                ncol=legend_ncol,
                frameon=True,
                title="TierCase",
            )
            ax1.legend(
                loc="upper center",
                bbox_to_anchor=(0.5, legend_y_offset),
                ncol=legend_ncol,
                frameon=True,
                title="TierCase",
            )
            fig.tight_layout(rect=(0.0, 0.08, 1.0, 1.0))
        else:
            fig.tight_layout()
        self.save_plot(fig, out_dir, filename, prefix=self.cfg.plot_name_prefix, dpi=c.save_dpi)
        plt.show()
        return fig, (ax0, ax1)

    def plot_epistemic_dendrogram(
        self,
        *,
        alpha: float = 0.40,
        prob_mode: Literal["not_exceed", "exceed"] = "not_exceed",
        tiercases: list[str] | None = None,
        method: str = "average",
        orientation: Literal["vertical", "horizontal", "top", "bottom", "left", "right"] = "vertical",
        color_threshold: float | None = None,
        link_palette: list[str] | tuple[str, ...] | None = None,
        above_threshold_color: str = "0.45",
        leaf_rotation: float = 90.0,
        figsize: tuple[float, float] = (9.5, 5.2),
        out_dir: str | Path | None = None,
        filename: str = "epistemic_dendrogram.pdf",
    ) -> tuple[plt.Figure, Any]:
        out_dir = _ensure_dir(out_dir)
        if not (0.0 <= float(alpha) <= 1.0):
            raise ValueError("alpha must be in [0, 1].")
        if prob_mode not in {"not_exceed", "exceed"}:
            raise ValueError("prob_mode must be one of: 'not_exceed', 'exceed'.")

        labels, D = self.epistemic_distance_matrix(alpha=alpha, tiercases=tiercases)

        y = squareform(D, checks=False)
        Z = linkage(y, method=method)

        if color_threshold is None:
            d_cut = (1.0 - float(alpha)) if prob_mode == "not_exceed" else float(alpha)
        else:
            d_cut = float(color_threshold)
        d_cut = float(np.clip(d_cut, 0.0, 1.0))

        orient = orientation
        if orientation == "vertical":
            orient = "top"
        elif orientation == "horizontal":
            orient = "left"

        fig, ax = plt.subplots(figsize=figsize)

        if link_palette is None:
            link_palette = ["#4E79A7", "#F28E2B", "#59A14F", "#E15759", "#B07AA1", "#76B7B2"]

        set_link_color_palette([str(c) for c in link_palette])
        try:
            dendrogram(
                Z,
                labels=labels,
                orientation=orient,
                leaf_font_size=10,
                leaf_rotation=leaf_rotation,
                color_threshold=d_cut,
                above_threshold_color=above_threshold_color,
                ax=ax,
            )
        finally:
            set_link_color_palette(None)

        if orient in {"top", "bottom"}:
            ax.axhline(d_cut, linestyle="--", linewidth=1.5)
            ax.set_ylabel(r"$d_{ij}=P(|\Delta\mu|>\alpha\sigma_{run})$")
            ax.set_xlabel("TierCase")
            ax.grid(True, axis="y", alpha=0.25)
            ax.grid(False, axis="x")
        else:
            ax.axvline(d_cut, linestyle="--", linewidth=1.5)
            ax.set_xlabel(r"$d_{ij}=P(|\Delta\mu|>\alpha\sigma_{run})$")
            ax.set_ylabel("TierCase")
            ax.grid(True, axis="x", alpha=0.25)
            ax.grid(False, axis="y")

        mode_txt = "not exceed" if prob_mode == "not_exceed" else "exceed"
        ax.set_title(self._plot_title(rf"Epistemic clustering ({mode_txt}, α={alpha:g}, cut={d_cut:g})"))
        fig.tight_layout()

        self.save_plot(fig, out_dir, filename, prefix=self.cfg.plot_name_prefix, dpi=self.cfg.save_dpi)
        plt.show()
        return fig, ax

    def plot_epistemic_equivalence_matrix(
        self,
        *,
        alpha: float = 0.40,
        prob_mode: Literal["not_exceed", "exceed"] = "not_exceed",
        tiercases: list[str] | None = None,
        order_by: Literal["similarity", "tier", "case", "input"] | None = "similarity",
        method: str = "average",
        cluster_order: bool = True,
        dendrogram_overlay: bool = False,
        dendrogram_color_threshold: float | None = None,
        square_cells: bool = True,
        figsize: tuple[float, float] = (7.5, 6.5),
        filename: str = "epistemic_equivalence_matrix.pdf",
        out_dir: str | Path | None = None,
        cmap: str | None = "Blues",
    ) -> tuple[plt.Figure, plt.Axes | np.ndarray, pd.DataFrame | dict[str, pd.DataFrame]]:
        """
        Heatmap of pairwise epistemic probability at threshold ``alpha``:

        - ``prob_mode='not_exceed'``: P_ij = P(|mu_i - mu_j| <= alpha * sigma_run)
        - ``prob_mode='exceed'``:     P_ij = P(|mu_i - mu_j| >  alpha * sigma_run)

        Ordering:
        - ``order_by='similarity'``: hierarchical clustering (if ``cluster_order=True``)
        - ``order_by='tier'`` / ``'case'`` / ``'input'``: deterministic label ordering
        - ``order_by=None``: compare multiple orderings as subplots

        If ``dendrogram_overlay=True``, adds top/left dendrograms aligned
        with the clustered matrix order. In this mode, square-cell forcing
        is disabled to preserve visual alignment with dendrogram axes.
        """
        out_dir = _ensure_dir(out_dir)
        labels, P_not_exceed = self.epistemic_equivalence_matrix(alpha=alpha, tiercases=tiercases)

        if prob_mode not in {"not_exceed", "exceed"}:
            raise ValueError("prob_mode must be one of: 'not_exceed', 'exceed'.")

        if prob_mode == "not_exceed":
            P = P_not_exceed.copy()
            cbar_label = rf"$P(|\Delta\mu|\leq {alpha:g}\sigma_{{run}})$"
            title_mode = "not exceed"
        else:
            P = 1.0 - P_not_exceed
            np.fill_diagonal(P, 0.0)
            cbar_label = rf"$P(|\Delta\mu|>{alpha:g}\sigma_{{run}})$"
            title_mode = "exceed"

        def _ordered_matrix(
            labels_in: list[str],
            P_in: np.ndarray,
            order_key: Literal["similarity", "tier", "case", "input"],
        ) -> tuple[list[str], np.ndarray, np.ndarray | None]:
            Z_local = None
            labels_local = list(labels_in)
            P_local = np.asarray(P_in, dtype=float).copy()

            if order_key == "similarity":
                if cluster_order and len(labels_local) > 1:
                    D_local = 1.0 - P_local
                    y_local = squareform(D_local, checks=False)
                    Z_local = linkage(y_local, method=method)
                    order_local = leaves_list(Z_local)
                    P_local = P_local[np.ix_(order_local, order_local)]
                    labels_local = [labels_local[i] for i in order_local]
            elif order_key in {"tier", "case", "input"}:
                labels_sorted = _order_tiercases(labels_local, order_by=order_key)
                pos = {lab: i for i, lab in enumerate(labels_local)}
                order_local = [pos[lab] for lab in labels_sorted]
                P_local = P_local[np.ix_(order_local, order_local)]
                labels_local = labels_sorted
            else:
                raise ValueError("order_by must be one of: None, 'similarity', 'tier', 'case', 'input'.")

            return labels_local, P_local, Z_local

        if dendrogram_overlay:
            if order_by is None:
                raise ValueError("dendrogram_overlay=True is not supported when order_by=None.")
            if order_by != "similarity":
                raise ValueError("dendrogram_overlay=True requires order_by='similarity'.")
            cluster_order = True

        if order_by is None:
            orders = ["similarity", "tier", "case"]
            fig, axes = plt.subplots(1, len(orders), figsize=figsize, constrained_layout=True, squeeze=False)
            axes_row = axes[0]

            P_df_map: dict[str, pd.DataFrame] = {}
            for j, ok in enumerate(orders):
                labels_j, P_j, _ = _ordered_matrix(labels, P, ok)
                P_df_j = pd.DataFrame(P_j, index=labels_j, columns=labels_j)
                P_df_map[ok] = P_df_j

                axj = axes_row[j]
                sns.heatmap(
                    P_df_j,
                    vmin=0.0,
                    vmax=1.0,
                    cmap=cmap,
                    square=square_cells,
                    cbar=(j == len(orders) - 1),
                    cbar_kws={"label": cbar_label} if (j == len(orders) - 1) else None,
                    ax=axj,
                )
                axj.set_xticklabels(labels_j, rotation=90)
                axj.set_yticklabels(labels_j)
                axj.set_title(self._plot_title(rf"{title_mode}, α={alpha:g}, order={ok}"))
                if square_cells:
                    axj.set_aspect("equal", adjustable="box")

            self.save_plot(fig, out_dir, filename, prefix=self.cfg.plot_name_prefix, dpi=self.cfg.save_dpi)
            plt.show()
            return fig, axes_row, P_df_map

        labels, P, Z = _ordered_matrix(labels, P, order_by)

        P_df = pd.DataFrame(P, index=labels, columns=labels)

        if dendrogram_overlay and (Z is not None):
            dcut = (1.0 - float(alpha)) if (dendrogram_color_threshold is None) else float(dendrogram_color_threshold)

            fig = plt.figure(figsize=figsize, constrained_layout=True)
            gs = fig.add_gridspec(
                2,
                2,
                width_ratios=[1.35, 6.0],
                height_ratios=[1.35, 6.0],
                wspace=0.02,
                hspace=0.02,
            )
            ax_top = fig.add_subplot(gs[0, 1])
            ax_left = fig.add_subplot(gs[1, 0])
            ax = fig.add_subplot(gs[1, 1])

            dendrogram(
                Z,
                orientation="top",
                no_labels=True,
                color_threshold=dcut,
                above_threshold_color="0.35",
                ax=ax_top,
            )
            dendrogram(
                Z,
                orientation="left",
                no_labels=True,
                color_threshold=dcut,
                above_threshold_color="0.35",
                ax=ax_left,
            )

            ax_top.set_xticks([])
            ax_top.set_yticks([])
            ax_left.set_xticks([])
            ax_left.set_yticks([])
            ax_top.set_frame_on(False)
            ax_left.set_frame_on(False)
        else:
            fig, ax = plt.subplots(figsize=figsize)

        heatmap_square = square_cells and (not dendrogram_overlay)

        sns.heatmap(
            P_df,
            vmin=0.0,
            vmax=1.0,
            cmap=cmap,
            square=heatmap_square,
            cbar_kws={"label": cbar_label},
            ax=ax,
        )
        ax.set_xticklabels(labels, rotation=90)
        ax.set_yticklabels(labels)
        ax.set_title(self._plot_title(rf"Epistemic matrix ({title_mode}, α={alpha:g}, order={order_by})"))
        if heatmap_square:
            ax.set_aspect("equal", adjustable="box")

        if not dendrogram_overlay:
            fig.tight_layout()

        self.save_plot(fig, out_dir, filename, prefix=self.cfg.plot_name_prefix, dpi=self.cfg.save_dpi)
        plt.show()
        return fig, ax, P_df

    def plot_axiswise_level_rankings(
        self,
        *,
        out_dir: str | Path | None = None,
        tiercases: list[str] | None = None,
        figsize: tuple[float, float] = (11.0, 4.8),
        filename: str = "axiswise_level_rankings.pdf",
        annotate: bool = True,
    ) -> tuple[plt.Figure, np.ndarray, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Plot level-wise rankings as percentage shares of main-effect energy.

        - Left: Tier ranking by median share (with CrI whiskers)
        - Right: Case ranking by median share (with CrI whiskers)
        """
        out_dir = out_dir = _ensure_dir(out_dir)
        c = self.cfg

        tier_tab, case_tab, spread_tab = self.axiswise_level_ranking_tables(
            tiercases=tiercases,
            return_draws=False,
        )

        fig, axes = plt.subplots(1, 2, figsize=figsize, constrained_layout=True)
        ax0, ax1 = axes

        y0 = np.arange(len(tier_tab))
        tv = tier_tab["share_med"].to_numpy(dtype=float)
        tl = tier_tab["share_lo"].to_numpy(dtype=float)
        th = tier_tab["share_hi"].to_numpy(dtype=float)
        tlabels = [f"Tier {int(v)}" for v in tier_tab["Tier"].tolist()]

        ax0.barh(y0, tv, alpha=0.8)
        ax0.errorbar(tv, y0, xerr=[tv - tl, th - tv], fmt="none", capsize=4, color="black", linewidth=1.2)
        ax0.set_yticks(y0)
        ax0.set_yticklabels(tlabels)
        ax0.invert_yaxis()
        ax0.set_xlim(0.0, 100.0)
        ax0.set_xlabel("Share of Tier main-effect energy (%)")
        ax0.set_title(self._plot_title("Tier ranking"))
        ax0.grid(True, axis="x", alpha=0.30)

        if annotate:
            for yi, val in enumerate(tv):
                ax0.text(min(float(val) + 1.0, 99.0), yi, f"{val:.1f}%", va="center")

        y1 = np.arange(len(case_tab))
        cv = case_tab["share_med"].to_numpy(dtype=float)
        cl = case_tab["share_lo"].to_numpy(dtype=float)
        ch = case_tab["share_hi"].to_numpy(dtype=float)
        clabels = [f"Case {str(v)}" for v in case_tab["Case"].tolist()]

        ax1.barh(y1, cv, alpha=0.8)
        ax1.errorbar(cv, y1, xerr=[cv - cl, ch - cv], fmt="none", capsize=4, color="black", linewidth=1.2)
        ax1.set_yticks(y1)
        ax1.set_yticklabels(clabels)
        ax1.invert_yaxis()
        ax1.set_xlim(0.0, 100.0)
        ax1.set_xlabel("Share of Case main-effect energy (%)")
        ax1.set_title(self._plot_title("Case ranking"))
        ax1.grid(True, axis="x", alpha=0.30)

        if annotate:
            for yi, val in enumerate(cv):
                ax1.text(min(float(val) + 1.0, 99.0), yi, f"{val:.1f}%", va="center")

        self.save_plot(fig, out_dir, filename, prefix=self.cfg.plot_name_prefix, dpi=c.save_dpi)
        plt.show()
        return fig, axes, tier_tab, case_tab, spread_tab