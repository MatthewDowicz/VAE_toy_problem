"""Reusable Matplotlib figures.

The shared look lives in ``styles/scientific.mplstyle``. Colour is assigned by role and
held fixed across every figure:

- ``C_TRUTH`` (ink): intrinsic truth and theoretical expectations
- ``C_OBSERVED`` (gray): noisy observed flux
- ``C_POPULATION`` (light gray): histograms of the true population and of sampled data
- ``C_MLE`` (blue): the unconstrained maximum-likelihood estimate and its likelihood
- ``C_CMLE`` (purple): the constrained maximum-likelihood estimate
- ``C_BAYES`` (orange): the Bayesian posterior mean
- ``C_POSTERIOR`` (aqua): the exact posterior and samples drawn from it
- the light-to-dark blue ramp: an ordered magnitude (alpha, or IVAR), with a colourbar

Notation is also fixed: ``alpha_true``, ``alpha_hat_MLE``, ``alpha_hat_CMLE``,
``alpha_hat_Bayes``, ``sigma_MLE`` (likelihood width), ``sigma_post`` (posterior standard
deviation), ``S`` (continuum S/N per pixel), ``S_eff`` (effective S/N), ``w`` (IVAR).

Figures drawn from a dataset take a ``label`` naming the noise regime and split, which is
printed with the number of spectra in the caption line above the panels.
"""

from __future__ import annotations

import functools
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from scipy import stats

from ivar_vae import analytical
from ivar_vae.config import MODEL_NAMES
from ivar_vae.data import Dataset, SpectralModel, conflicting_line_spectrum, regional_ivar
from ivar_vae.metrics import (
    SNR_BIN_EDGES,
    binned_rmse,
    out_of_range_fraction,
    select_examples,
    sensitivity_metrics,
)

STYLE_PATH = Path(__file__).parent / "styles" / "scientific.mplstyle"
STYLE = mpl.rc_params_from_file(STYLE_PATH, use_default_template=False)

SURFACE = STYLE["figure.facecolor"]
INK = STYLE["text.color"]
INK_SECONDARY = STYLE["axes.labelcolor"]
GRID = STYLE["grid.color"]
AXIS = STYLE["axes.edgecolor"]
MUTED = "#898781"

C_TRUTH = INK
C_OBSERVED = MUTED
C_POPULATION = AXIS
C_MLE = "#2a78d6"
C_CMLE = "#b84aa8"
C_BAYES = "#eb6834"
C_POSTERIOR = "#1baf7a"

# Five ordered steps of one hue, light to dark.
BLUE_STEPS = ("#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#0d366b")
BLUE_CMAP = LinearSegmentedColormap.from_list(
    "ivar_vae_blue", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
)

WAVELENGTH = "normalized wavelength"
A_TRUE = r"$\alpha_\mathrm{true}$"
A_MLE = r"$\hat\alpha_\mathrm{MLE}$"
A_BAYES = r"$\hat\alpha_\mathrm{Bayes}$"
S_EFF = r"effective S/N, $S_\mathrm{eff}$"
UNIFORM = r"$\mathcal{U}(0, 1)$"
DASHED = (0, (4, 3))


def _styled(func):
    """Apply the shared style for the duration of one figure function."""

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        with mpl.rc_context(STYLE):
            fig = func(*args, **kwargs)
            interactive = mpl.is_interactive()
        # Jupyter's inline backend loads on the first figure and turns interactive mode
        # on; leaving the context would undo that and later figures would not display.
        mpl.interactive(interactive)
        return fig

    return wrapper


def save_figure(fig: Figure, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context(STYLE):
        fig.savefig(path)
    return path


def _caption(fig: Figure, text: str) -> None:
    """One or two lines above the panels saying what the figure is drawn from."""
    fig.suptitle(text, x=0.01, ha="left", fontsize=8.5, color=INK_SECONDARY)


def _describe(label: str | None, n: int) -> str:
    return f"{label}, {n:,} spectra" if label else f"{n:,} spectra"


def _subsample(n: int, max_points: int, seed: int = 0) -> np.ndarray:
    if n <= max_points:
        return np.arange(n)
    return np.random.default_rng(seed).choice(n, size=max_points, replace=False)


def _snr_axis(ax, snr_min: float, snr_max: float) -> None:
    """Log S/N x-axis with plainly labelled ticks."""
    ticks = [t for t in (1, 2, 5, 10, 20, 50, 100) if snr_min * 0.99 <= t <= snr_max * 1.01]
    ax.set_xscale("log")
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.minorticks_off()


@_styled
def plot_intrinsic_spectra(
    model: SpectralModel, alphas: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
) -> Figure:
    """Figure 1: noiseless spectra spanning alpha, and the continuous family as an image."""
    if len(alphas) > len(BLUE_STEPS):
        raise ValueError(f"at most {len(BLUE_STEPS)} example spectra are supported")
    fig, (ax_lines, ax_image) = plt.subplots(
        1, 2, figsize=(9.5, 3.7), gridspec_kw={"width_ratios": [1.15, 1.0]}, layout="constrained"
    )

    for alpha, color in zip(alphas, BLUE_STEPS, strict=False):
        ax_lines.plot(model.wavelength, model.flux(alpha), color=color, label=f"{alpha:g}")
    ax_lines.set(
        xlabel=WAVELENGTH,
        ylabel=r"intrinsic flux, $F_\mathrm{true}$",
        title="Intrinsic spectral family",
    )
    ax_lines.legend(title=r"$\alpha$", loc="upper center", ncols=1)

    alpha_grid = np.linspace(0.0, 1.0, 201)
    image = ax_image.imshow(
        model.flux(alpha_grid),
        aspect="auto",
        origin="lower",
        extent=(model.wavelength[0], model.wavelength[-1], 0.0, 1.0),
        cmap=BLUE_CMAP,
    )
    ax_image.grid(False)
    ax_image.set(xlabel=WAVELENGTH, ylabel=r"$\alpha$", title="Intrinsic spectral manifold")
    fig.colorbar(image, ax=ax_image, label=r"intrinsic flux, $F_\mathrm{true}$")

    mu1, mu2 = model.line_centers
    _caption(
        fig,
        rf"$F_\mathrm{{true}}(\lambda;\alpha) = {model.continuum:g} + A\,[\alpha\,G_1(\lambda)"
        r" + (1-\alpha)\,G_2(\lambda)]$"
        "\n"
        rf"Gaussian lines $G_1$, $G_2$ centred at $\lambda$ = {mu1:.2f} and {mu2:.2f}, "
        rf"width $s$ = {model.line_width:g}, total line amplitude $A$ = {model.amplitude:g}, "
        rf"continuum {model.continuum:g}",
    )
    return fig


@_styled
def plot_intrinsic_population(
    model: SpectralModel,
    alpha: np.ndarray,
    flux_true: np.ndarray,
    label: str | None = None,
    max_points: int = 2000,
) -> Figure:
    """Figure 2: the uniform alpha population and the anticorrelated line fluxes.

    The line fluxes are integrated from ``flux_true`` over two fixed windows and divided
    by the fixed theoretical total, so a departure from flux conservation would show.
    """
    fig, (ax_hist, ax_joint) = plt.subplots(1, 2, figsize=(8.6, 4.0), layout="constrained")

    ax_hist.hist(
        alpha,
        bins=np.linspace(0, 1, 26),
        density=True,
        color=C_POPULATION,
        edgecolor=SURFACE,
        linewidth=1.0,
        label="sampled",
    )
    ax_hist.plot([0, 1], [1, 1], color=C_TRUTH, linestyle=DASHED, label=UNIFORM)
    ax_hist.set(
        xlabel=A_TRUE,
        ylabel="probability density",
        ylim=(0, 1.35),
        title="Intrinsic population",
    )
    ax_hist.legend(loc="upper right", ncols=2)

    keep = _subsample(alpha.size, max_points)
    fractions = model.line_fluxes(flux_true) / model.total_line_flux
    ax_joint.plot(
        [0, 1], [1, 0], color=C_TRUTH, linewidth=1.0, label=r"$L_1 + L_2 = L_\mathrm{total}$"
    )
    points = ax_joint.scatter(
        fractions[keep, 0],
        fractions[keep, 1],
        c=alpha[keep],
        cmap=BLUE_CMAP,
        vmin=0,
        vmax=1,
        s=14,
        linewidths=0,
        rasterized=True,
        zorder=3,
    )
    ax_joint.set(
        xlabel=r"measured line 1 flux, $L_1 / L_\mathrm{total}$",
        ylabel=r"measured line 2 flux, $L_2 / L_\mathrm{total}$",
        title="Integrated line fluxes are anticorrelated",
        aspect="equal",
    )
    ax_joint.legend(loc="upper right")
    fig.colorbar(points, ax=ax_joint, label=A_TRUE)

    boundary = 0.5 * (model.wavelength[0] + model.wavelength[-1])
    _caption(
        fig,
        f"{_describe(label, alpha.size)}.  "
        rf"$\alpha$: mean {alpha.mean():.4f} (theory 0.5000), "
        rf"std {alpha.std():.4f} (theory {np.sqrt(1 / 12):.4f}), "
        rf"variance {alpha.var():.4f} (theory {1 / 12:.4f})"
        "\n"
        rf"$L_1$, $L_2$: continuum-subtracted flux of each spectrum summed over "
        rf"$\lambda$ < {boundary:g} and $\lambda \geq$ {boundary:g}; "
        r"$L_\mathrm{total} = A\sqrt{2\pi}\,s$ is the fixed theoretical total",
    )
    return fig


@_styled
def plot_noise_examples(
    model: SpectralModel,
    alpha: float = 0.7,
    snrs: tuple[float, ...] = (1.0, 3.0, 10.0, 20.0, 50.0),
    seed: int = 0,
) -> Figure:
    """Figure 3: one intrinsic spectrum observed at several continuum S/N per pixel.

    Every panel uses the same unit-normal noise draw, scaled by 1 / (S/N).
    """
    flux_true = model.flux(alpha)
    eps = np.random.default_rng(seed).standard_normal(flux_true.shape)

    fig, axes = plt.subplots(
        1, len(snrs), figsize=(2.5 * len(snrs), 3.1), sharex=True, layout="constrained"
    )
    for ax, snr in zip(axes, snrs, strict=True):
        ax.plot(
            model.wavelength,
            flux_true + eps / snr,
            color=C_OBSERVED,
            linewidth=0.8,
            label=r"observed, $F_\mathrm{obs}$",
        )
        ax.plot(model.wavelength, flux_true, color=C_TRUTH, label=r"intrinsic, $F_\mathrm{true}$")
        ax.set(
            xlabel=WAVELENGTH,
            title=rf"$S$ = {snr:g}   $\sigma_i$ = {model.continuum / snr:.3f}",
        )
    axes[0].set_ylabel("flux")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    _caption(
        fig,
        rf"One intrinsic spectrum ($\alpha$ = {alpha:g}) and one unit-normal noise draw at "
        f"{len(snrs)} noise levels. Flux axes differ between panels.\n"
        r"$S$ is the continuum S/N per pixel and $\sigma_i = 1/S$ the noise standard "
        r"deviation per pixel, so IVAR is $w = S^2$.",
    )
    return fig


@_styled
def plot_regional_noise_examples(
    model: SpectralModel,
    boundary: float = 0.5,
    alpha: float = 0.7,
    snr_levels: tuple[float, float] = (3.0, 30.0),
    seed: int = 0,
) -> Figure:
    """Figure 3b: one intrinsic spectrum under the four combinations of two regional S/N.

    Each half of the spectrum, split at ``boundary``, is observed at the low or the high
    level of ``snr_levels``: rows set ``S_1``, columns set ``S_2``. Every panel uses the
    unit-normal noise draw of :func:`plot_noise_examples`, scaled per pixel by
    ``1 / sqrt(w)`` as the data generator does, so the panels differ only in their IVAR.
    The strip under each spectrum shows that IVAR vector.
    """
    low, high = sorted(snr_levels)
    x = model.wavelength
    flux_true = model.flux(alpha)
    eps = np.random.default_rng(seed).standard_normal(flux_true.shape)

    def weight(snr: float) -> float:
        return (snr / model.continuum) ** 2

    def describe(snr: float) -> str:
        return "noisy" if snr == low else "precise"

    # Log IVAR axis with the two levels a quarter of the way in from its edges, which
    # leaves the middle of the strip free for the labels of the two halves.
    w_low, w_high = weight(low), weight(high)
    w_margin = np.sqrt(w_high / w_low)
    w_floor, w_ceiling, w_label = w_low / w_margin, w_high * w_margin, w_low * w_margin
    halves = ((x[0] + boundary) / 2, (boundary + x[-1]) / 2)

    fig = plt.figure(figsize=(10.0, 6.7), layout="constrained")
    # One grid for all eight axes, so that the columns line up; the thin middle row
    # separates the two rows of panels.
    grid = fig.add_gridspec(5, 2, height_ratios=[3.0, 1.1, 0.12, 3.0, 1.1])
    ax_flux0 = ax_ivar0 = None
    for row, s1 in enumerate((low, high)):
        for col, s2 in enumerate((low, high)):
            ax_flux = fig.add_subplot(grid[3 * row, col], sharex=ax_flux0, sharey=ax_flux0)
            ax_ivar = fig.add_subplot(grid[3 * row + 1, col], sharex=ax_flux, sharey=ax_ivar0)
            ax_flux0, ax_ivar0 = ax_flux0 or ax_flux, ax_ivar0 or ax_ivar

            ivar = regional_ivar(x, weight(s1), weight(s2), boundary)
            snr_eff = float(analytical.effective_snr(ivar, model))

            ax_flux.plot(
                x,
                flux_true + eps / np.sqrt(ivar),
                color=C_OBSERVED,
                linewidth=0.8,
                label=r"observed, $F_\mathrm{obs}$",
            )
            ax_flux.plot(x, flux_true, color=C_TRUTH, label=r"intrinsic, $F_\mathrm{true}$")
            ax_flux.set_title(
                f"Both halves {describe(s1)}"
                if s1 == s2
                else f"First half {describe(s1)}, second half {describe(s2)}"
            )
            ax_flux.set_title(
                rf"$S_\mathrm{{eff}}$ = {snr_eff:.2f}", loc="right", fontweight="regular"
            )

            ax_ivar.fill_between(x, ivar, w_floor, step="mid", color=BLUE_CMAP(0.0), linewidth=0)
            ax_ivar.step(x, ivar, where="mid", color=BLUE_STEPS[3], linewidth=1.8)
            for center, k, snr in zip(halves, (1, 2), (s1, s2), strict=True):
                ax_ivar.text(
                    center,
                    w_label,
                    rf"$S_{k}$ = {snr:g},  $w_i$ = {weight(snr):g}",
                    ha="center",
                    va="center",
                    color=INK_SECONDARY,
                )
            ax_ivar.grid(False)

            for ax in (ax_flux, ax_ivar):
                ax.axvline(
                    boundary, color=INK_SECONDARY, linewidth=0.9, linestyle=DASHED, zorder=1.5
                )
                ax.tick_params(labelleft=col == 0, labelbottom=ax is ax_ivar and row == 1)
            if row == 1:
                ax_ivar.set_xlabel(WAVELENGTH)
            if col == 0:
                ax_flux.set_ylabel("flux")
                ax_ivar.set_ylabel(r"IVAR, $w_i$")

    ticks = np.linspace(x[0], x[-1], 5)
    ax_flux0.set(xlim=(x[0], x[-1]))
    ax_flux0.set_xticks(ticks, [f"{tick:g}" for tick in ticks])
    ax_ivar0.set(yscale="log", ylim=(w_floor, w_ceiling))
    ax_ivar0.set_yticks([w_low, w_high], [f"{w_low:g}", f"{w_high:g}"])
    ax_ivar0.minorticks_off()
    fig.legend(*ax_flux0.get_legend_handles_labels(), loc="outside lower center", ncols=2)
    _caption(
        fig,
        rf"One intrinsic spectrum ($\alpha$ = {alpha:g}) and one unit-normal noise draw in every "
        "panel; only the IVAR changes. Axes are shared.\n"
        r"$F_{\mathrm{obs},i} = F_{\mathrm{true},i} + \epsilon_i$, "
        r"$\epsilon_i \sim \mathcal{N}(0, \sigma_i^2)$, $w_i = 1/\sigma_i^2$, with "
        rf"$w_i = S_1^2$ for $\lambda$ < {boundary:g} and $w_i = S_2^2$ for "
        rf"$\lambda \geq$ {boundary:g}.",
    )
    return fig


@_styled
def plot_noise_distributions(
    model: SpectralModel,
    regimes: dict[str, Dataset],
    snr_range: tuple[float, float],
    label: str | None = None,
    n_rows: int = 40,
    max_points: int = 3000,
) -> Figure:
    """Figure 4: S/N distributions, representative IVAR vectors, and noise independence.

    ``regimes`` maps a row label to a dataset; one row of panels is drawn per regime.
    """
    fig, axes = plt.subplots(
        len(regimes), 3, figsize=(10.5, 3.1 * len(regimes)), squeeze=False, layout="constrained"
    )
    log_lo, log_hi = np.log10(snr_range)
    norm = LogNorm(vmin=snr_range[0] ** 2, vmax=snr_range[1] ** 2)

    for (name, dataset), (ax_hist, ax_image, ax_indep) in zip(regimes.items(), axes, strict=True):
        regional = dataset.snr.shape[1] > 1
        ax_hist.hist(
            np.log10(dataset.snr).ravel(),
            bins=np.linspace(log_lo, log_hi, 26),
            density=True,
            color=C_POPULATION,
            edgecolor=SURFACE,
            linewidth=1.0,
            label="sampled",
        )
        expected = 1.0 / (log_hi - log_lo)
        ax_hist.plot(
            [log_lo, log_hi],
            [expected, expected],
            color=C_TRUTH,
            linestyle=DASHED,
            label="log-uniform",
        )
        ax_hist.set(
            xlabel=(
                r"$\log_{10}$ regional continuum S/N ($S_1$ and $S_2$ pooled)"
                if regional
                else r"$\log_{10}$ spectrum continuum S/N, $S$"
            ),
            ylabel="probability density",
            ylim=(0, 1.4 * expected),
            title=f"{name} S/N",
        )
        ax_hist.legend(loc="upper right", ncols=2)

        image = ax_image.imshow(
            dataset.ivar[:n_rows],
            aspect="auto",
            origin="upper",
            norm=norm,
            cmap=BLUE_CMAP,
            extent=(dataset.wavelength[0], dataset.wavelength[-1], n_rows, 0),
            interpolation="nearest",
        )
        ax_image.grid(False)
        ax_image.set(
            xlabel=WAVELENGTH,
            ylabel="spectrum index",
            title=f"IVAR of the first {n_rows} spectra",
        )
        fig.colorbar(image, ax=ax_image, label=r"IVAR, $w = \sigma_i^{-2}$")

        keep = _subsample(len(dataset), max_points)
        snr_eff = analytical.effective_snr(dataset.ivar, model)
        correlation = stats.spearmanr(dataset.alpha, snr_eff).statistic
        ax_indep.scatter(
            snr_eff[keep],
            dataset.alpha[keep],
            s=5,
            color=C_OBSERVED,
            alpha=0.5,
            linewidths=0,
            rasterized=True,
        )
        ax_indep.set(
            xlabel=S_EFF,
            ylabel=A_TRUE,
            title=rf"Spearman $\rho(\alpha, S_\mathrm{{eff}})$ = {correlation:+.3f}",
        )
        _snr_axis(ax_indep, *snr_range)

    n = len(next(iter(regimes.values())))
    _caption(
        fig,
        f"{_describe(label, n)} per noise regime.\n"
        r"$S_\mathrm{eff} = \sqrt{\sum_i w_i d_i^2 \,/\, \sum_i d_i^2}$ with "
        r"$d_i = A\,(G_{1,i} - G_{2,i})$: the continuum S/N weighted by each pixel's "
        r"sensitivity to $\alpha$. With two regions, "
        r"$S_\mathrm{eff} \simeq \sqrt{(S_1^2 + S_2^2)/2}$.",
    )
    return fig


@_styled
def plot_analytical_estimator(
    model: SpectralModel,
    dataset: Dataset,
    label: str | None = None,
    edges: np.ndarray = SNR_BIN_EDGES,
    max_points: int = 4000,
) -> Figure:
    """Figure 5: recovered vs true alpha, RMSE vs S/N, and standardized MLE residuals.

    ``edges`` are the fixed effective-S/N bins of the RMSE panel; the same bins are meant
    to be reused when the VAEs are evaluated.
    """
    alpha_true = dataset.alpha
    alpha_mle, sigma_mle = analytical.mle_alpha(dataset.flux_obs, dataset.ivar, model)
    post = analytical.posterior(dataset.flux_obs, dataset.ivar, model)
    alpha_cmle = analytical.constrained_mle(alpha_mle, (post.lower, post.upper))
    alpha_bayes = post.mean()
    snr_eff = analytical.effective_snr(dataset.ivar, model)

    fig, axes = plt.subplots(2, 2, figsize=(8.6, 7.7), layout="constrained")
    (ax_mle, ax_bayes), (ax_rmse, ax_resid) = axes

    keep = _subsample(alpha_true.size, max_points)
    lo = min(alpha_mle[keep].min(), post.lower) - 0.05
    hi = max(alpha_mle[keep].max(), post.upper) + 0.05
    for ax, estimate, color, name, symbol in (
        (ax_mle, alpha_mle, C_MLE, "Unconstrained MLE", A_MLE),
        (ax_bayes, alpha_bayes, C_BAYES, "Bayesian posterior mean", A_BAYES),
    ):
        rmse = np.sqrt(np.mean((estimate - alpha_true) ** 2))
        for bound, va, offset in ((post.lower, "top", -0.012), (post.upper, "bottom", 0.012)):
            ax.axhline(bound, color=INK_SECONDARY, linewidth=0.8, linestyle=DASHED, zorder=2)
            ax.text(
                0.02 if bound == post.upper else 0.98,
                bound + offset,
                rf"physical bound, $\alpha$ = {bound:g}",
                transform=ax.get_yaxis_transform(),
                ha="left" if bound == post.upper else "right",
                va=va,
                fontsize=7.5,
                color=INK_SECONDARY,
            )
        ax.plot([0, 1], [0, 1], color=C_TRUTH, linewidth=1.0, zorder=4)
        ax.scatter(
            alpha_true[keep],
            estimate[keep],
            s=5,
            color=color,
            alpha=0.35,
            linewidths=0,
            rasterized=True,
            zorder=3,
        )
        ax.set(
            xlabel=A_TRUE,
            ylabel=symbol,
            xlim=(-0.02, 1.02),
            ylim=(lo, hi),
            title=f"{name} (RMSE = {rmse:.4f})",
        )

    centers = np.sqrt(edges[:-1] * edges[1:])
    # What the MLE error should be in each bin if sigma_MLE is correct: the square root
    # of the mean of sigma_MLE^2 over the bin, not the mean of sigma_MLE.
    ax_rmse.plot(
        centers,
        binned_rmse(sigma_mle, snr_eff, edges),
        color=C_TRUTH,
        linewidth=1.0,
        label="theoretical MLE RMSE",
    )
    for estimate, color, marker, linestyle, name in (
        (alpha_mle, C_MLE, "o", "-", "unconstrained MLE"),
        (alpha_cmle, C_CMLE, "s", DASHED, "constrained MLE"),
        (alpha_bayes, C_BAYES, "o", "-", "Bayesian posterior mean"),
    ):
        ax_rmse.plot(
            centers,
            binned_rmse(estimate - alpha_true, snr_eff, edges),
            color=color,
            marker=marker,
            markersize=5,
            markeredgecolor=SURFACE,
            linestyle=linestyle,
            label=name,
        )
    ax_rmse.set(
        yscale="log",
        xlabel=S_EFF,
        ylabel=r"RMSE of $\alpha$",
        title="Estimation error against measurement quality",
    )
    _snr_axis(ax_rmse, edges[0], edges[-1])
    ax_rmse.legend(loc="upper right")

    residual = (alpha_mle - alpha_true) / sigma_mle
    grid = np.linspace(-4.5, 4.5, 301)
    ax_resid.hist(
        residual,
        bins=np.linspace(-4.5, 4.5, 46),
        density=True,
        color=C_MLE,
        edgecolor=SURFACE,
        linewidth=0.8,
        label="MLE residuals",
    )
    ax_resid.plot(grid, stats.norm.pdf(grid), color=C_TRUTH, label=r"$\mathcal{N}(0, 1)$")
    ax_resid.set(
        xlabel=r"$(\hat\alpha_\mathrm{MLE} - \alpha_\mathrm{true}) \,/\, \sigma_\mathrm{MLE}$",
        ylabel="probability density",
        ylim=(0, 0.52),
        title="Standardized MLE residuals",
    )
    ax_resid.text(
        0.03,
        0.96,
        f"mean {residual.mean():+.3f}\nstd {residual.std():.3f}",
        transform=ax_resid.transAxes,
        va="top",
        fontsize=8,
        color=INK_SECONDARY,
    )
    ax_resid.legend(loc="upper right")

    _caption(
        fig,
        f"{_describe(label, alpha_true.size)}. Point estimates of $\\alpha$ from each noisy "
        f"spectrum; {min(alpha_true.size, max_points):,} shown in the scatter panels.\n"
        rf"RMSE in {len(edges) - 1} fixed logarithmic bins of $S_\mathrm{{eff}}$ from "
        rf"{edges[0]:g} to {edges[-1]:g}. Theoretical MLE RMSE in a bin is "
        r"$\sqrt{\mathrm{mean}(\sigma_\mathrm{MLE}^2)}$.",
    )
    return fig


@_styled
def plot_analytical_ivar_response(
    model: SpectralModel,
    boundary: float = 0.5,
    alpha_line1: float = 0.8,
    alpha_line2: float = 0.2,
    total_ivar: float = 26.0,
    low_total_ivar: float = 2.0,
    max_ratio: float = 25.0,
    ivar_range: tuple[float, float] = (1.0, 2500.0),
) -> Figure:
    """Figure 6: a fixed conflicting profile re-weighted by changing the regional IVAR.

    The flux is held fixed while ``w1 / w2`` varies at constant ``w1 + w2``. The MLE
    depends only on the ratio; the posterior mean also depends on the total, which is
    shown by repeating it at ``low_total_ivar``. Each posterior-mean curve is labelled by
    whether its regional IVAR values stay inside ``ivar_range``, the training range.
    """
    flux = conflicting_line_spectrum(model, alpha_line1, alpha_line2, boundary)
    ratios = np.geomspace(1.0 / max_ratio, max_ratio, 201)

    def regional_weights(ratio: np.ndarray, total: float) -> tuple[np.ndarray, np.ndarray]:
        ratio = np.asarray(ratio, dtype=float)
        return total * ratio / (1 + ratio), total / (1 + ratio)

    def infer(ratio: np.ndarray, total: float) -> tuple[np.ndarray, np.ndarray]:
        ivar = regional_ivar(model.wavelength, *regional_weights(ratio, total), boundary)
        alpha_mle, _ = analytical.mle_alpha(flux, ivar, model)
        return alpha_mle, analytical.posterior(flux, ivar, model).mean()

    def training_domain(total: float) -> str:
        weights = np.concatenate(regional_weights(ratios, total))
        inside = weights.min() >= ivar_range[0] * (1 - 1e-9) and weights.max() <= ivar_range[1]
        return "within training range" if inside else "outside training range"

    fig = plt.figure(figsize=(9.5, 7.2), layout="constrained")
    grid = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.25])

    examples = (1.0 / max_ratio, 1.0, max_ratio)
    example_axes = [fig.add_subplot(grid[0, k]) for k in range(3)]
    for ax, ratio in zip(example_axes, examples, strict=True):
        alpha_mle, _ = infer(ratio, total_ivar)
        w1, w2 = regional_weights(ratio, total_ivar)
        ax.plot(
            model.wavelength,
            flux,
            color=C_OBSERVED,
            linewidth=3.0,
            label="fixed observed profile",
        )
        ax.plot(model.wavelength, model.flux(alpha_mle), color=C_MLE, label="MLE reconstruction")
        ax.axvline(boundary, color=AXIS, linewidth=0.8)
        ratio_text = f"1 : {1 / ratio:g}" if ratio < 1 else f"{ratio:g} : 1"
        ax.set(
            xlabel=WAVELENGTH,
            ylim=(0.9, 2.3),
            title=rf"$w_1 : w_2$ = {ratio_text}   $\hat\alpha_\mathrm{{MLE}}$ = {alpha_mle:.3f}",
        )
        for x, k, weight in ((0.25, 1, w1), (0.75, 2, w2)):
            ax.text(
                x,
                0.86,
                rf"$S_{k}$ = {np.sqrt(weight):.2f}",
                transform=ax.transAxes,
                ha="center",
                color=INK_SECONDARY,
            )
    example_axes[0].set_ylabel("flux")
    example_axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, 0.8), fontsize=7.5)

    ax = fig.add_subplot(grid[1, :])
    alpha_mle, bayes = infer(ratios, total_ivar)
    _, bayes_low = infer(ratios, low_total_ivar)
    ax.axhline(alpha_line1, color=AXIS, linewidth=0.8)
    ax.axhline(alpha_line2, color=AXIS, linewidth=0.8)
    ax.text(
        ratios[0],
        alpha_line1 + 0.012,
        rf"line 1 alone: $\hat\alpha_1$ = {alpha_line1:g}",
        color=MUTED,
        fontsize=8,
    )
    ax.text(
        ratios[-1],
        alpha_line2 - 0.012,
        rf"line 2 alone: $\hat\alpha_2$ = {alpha_line2:g}",
        color=MUTED,
        fontsize=8,
        ha="right",
        va="top",
    )
    ax.plot(
        ratios,
        alpha_mle,
        color=C_MLE,
        linewidth=4.0,
        label="unconstrained MLE (the same for any total IVAR)",
    )
    ax.plot(
        ratios,
        bayes,
        color=C_BAYES,
        label=rf"Bayesian posterior mean, $w_1 + w_2$ = {total_ivar:g} "
        f"({training_domain(total_ivar)})",
    )
    ax.plot(
        ratios,
        bayes_low,
        color=C_BAYES,
        linestyle=DASHED,
        label=rf"Bayesian posterior mean, $w_1 + w_2$ = {low_total_ivar:g} "
        f"(very low precision, {training_domain(low_total_ivar)})",
    )
    ax.set(
        xscale="log",
        xlabel=r"relative IVAR, $w_1 / w_2$",
        ylabel=r"inferred $\alpha$",
        ylim=(alpha_line2 - 0.08, alpha_line1 + 0.08),
        title="Inferred parameter against relative IVAR, at fixed total IVAR",
    )
    ticks = [1 / 25, 1 / 5, 1, 5, 25]
    ax.set_xticks(ticks, ["1:25", "1:5", "1:1", "5:1", "25:1"])
    ax.minorticks_off()
    ax.legend(loc="upper left", bbox_to_anchor=(0.02, 0.86))

    _caption(
        fig,
        "A fixed, noiseless profile with conflicting measurements: line 1 alone gives "
        rf"$\hat\alpha_1$ = {alpha_line1:g}, line 2 alone gives $\hat\alpha_2$ = {alpha_line2:g}."
        "\n"
        "The flux is identical in every panel; only the IVAR changes. "
        r"Relative IVAR ($w_1 / w_2$) decides which line dominates."
        "\n"
        r"Absolute IVAR ($w_1 + w_2$) sets the uncertainty, and so how far the prior pulls "
        rf"the posterior mean. Training range: {ivar_range[0]:g} $\leq w \leq$ {ivar_range[1]:g}.",
    )
    return fig


@_styled
def plot_analytical_posterior(
    model: SpectralModel,
    dataset: Dataset,
    label: str | None = None,
    example_snrs: tuple[float, ...] = (1.2, 2.5, 6.0, 25.0),
    low_snr: float = 3.0,
    n_bins: int = 20,
    seed: int = 0,
) -> Figure:
    """Figure 7: exact posteriors of single spectra, and the population they add up to.

    Top row: the Gaussian likelihood and the truncated posterior of one spectrum near
    each of ``example_snrs``, drawn on one scale with the likelihood peak at 1, so the
    two coincide inside the prior range. The first example is chosen on purpose as the
    spectrum whose MLE lies furthest outside the prior range; the others are the first
    spectrum within 5% of the target S/N.

    Bottom row: the true alpha values, the posterior means and one posterior draw per
    spectrum (so every spectrum has equal weight), for the whole dataset and for the
    spectra with effective S/N below ``low_snr``.
    """
    alpha_true = dataset.alpha
    post = analytical.posterior(dataset.flux_obs, dataset.ivar, model)
    alpha_mle, sigma_mle = post.loc, post.scale
    alpha_bayes = post.mean()
    alpha_sample = post.sample(np.random.default_rng(seed))
    snr_eff = analytical.effective_snr(dataset.ivar, model)
    lower, upper = post.lower, post.upper

    examples = select_examples(snr_eff, alpha_mle, example_snrs, (lower, upper))
    sigma_post = analytical.AlphaPosterior(
        alpha_mle[examples], sigma_mle[examples], lower, upper
    ).std()

    fig = plt.figure(figsize=(10.5, 7.4), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.08, wspace=0.08)
    grid = fig.add_gridspec(3, 2 * len(examples), height_ratios=[0.07, 1.0, 1.15])

    pad = 0.4 * (upper - lower)
    # The grid step is far below the narrowest possible likelihood width in the dataset.
    alpha_grid = np.linspace(lower - pad, upper + pad, 14_401)
    inside = (alpha_grid >= lower) & (alpha_grid <= upper)

    example_axes = []
    for k, j in enumerate(examples):
        ax = fig.add_subplot(grid[1, 2 * k : 2 * k + 2])
        example_axes.append(ax)
        likelihood = np.exp(-0.5 * ((alpha_grid - alpha_mle[j]) / sigma_mle[j]) ** 2)
        posterior = np.where(inside, likelihood, 0.0)
        for edge, outside, name in (
            (lower, lower - pad, "outside the prior range"),
            (upper, upper + pad, None),
        ):
            ax.axvspan(*sorted((edge, outside)), color=GRID, alpha=0.6, linewidth=0, label=name)
        ax.plot(alpha_grid, likelihood, color=C_MLE, linewidth=1.0, label="Gaussian likelihood")
        ax.fill_between(alpha_grid, posterior, color=C_POSTERIOR, alpha=0.18, linewidth=0)
        ax.plot(alpha_grid, posterior, color=C_POSTERIOR, linewidth=2.2, label="exact posterior")
        # Markers stop below the printed values; the dashed MLE is drawn last so it
        # stays visible where it coincides with the posterior mean.
        ax.vlines(alpha_true[j], 0, 1.08, color=C_TRUTH, linewidth=1.2, label=A_TRUE)
        ax.vlines(alpha_bayes[j], 0, 1.08, color=C_BAYES, linewidth=2.4, label=A_BAYES)
        ax.vlines(alpha_mle[j], 0, 1.08, color=C_MLE, linestyle=(0, (3, 3)), label=A_MLE)
        ax.set(
            xlabel=r"$\alpha$",
            xlim=(lower - pad, upper + pad),
            ylim=(0, 1.62),
            yticks=[0, 0.5, 1.0],
            title=rf"$S_\mathrm{{eff}}$ = {snr_eff[j]:.1f}",
        )
        ax.text(
            0.5,
            0.975,
            rf"{A_TRUE} {alpha_true[j]:.3f}   {A_MLE} {alpha_mle[j]:.3f}"
            "\n"
            rf"{A_BAYES} {alpha_bayes[j]:.3f}"
            "\n"
            rf"$\sigma_\mathrm{{MLE}}$ {sigma_mle[j]:.3f}   "
            rf"$\sigma_\mathrm{{post}}$ {sigma_post[k]:.3f}",
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=7.5,
            linespacing=1.25,
            color=INK_SECONDARY,
        )
        if k:
            ax.tick_params(labelleft=False)
    example_axes[0].set_ylabel("relative density (peak-normalized)")
    ax_legend = fig.add_subplot(grid[0, :])
    ax_legend.axis("off")
    ax_legend.legend(
        *example_axes[0].get_legend_handles_labels(), loc="center", ncols=6, columnspacing=1.4
    )

    low = snr_eff < low_snr
    half = len(examples)
    panels = (
        (np.ones_like(low), n_bins, f"All {alpha_true.size:,} spectra"),
        (
            low,
            max(n_bins // 2, 1),
            rf"Low S/N only: $S_\mathrm{{eff}}$ < {low_snr:g} ({low.sum():,} spectra)",
        ),
    )
    hist_axes = []
    for k, (keep, bins, title) in enumerate(panels):
        ax = fig.add_subplot(
            grid[2, k * half : (k + 1) * half], sharey=hist_axes[0] if hist_axes else None
        )
        hist_axes.append(ax)
        edges = np.linspace(lower, upper, bins + 1)
        scale = (upper - lower) / np.sqrt(12.0)
        ax.hist(
            alpha_true[keep],
            bins=edges,
            density=True,
            color=C_POPULATION,
            edgecolor=SURFACE,
            linewidth=1.0,
            label=f"true population ({alpha_true[keep].std() / scale:.3f})",
        )
        for estimate, color, name in (
            (alpha_bayes, C_BAYES, "posterior means"),
            (alpha_sample, C_POSTERIOR, "posterior samples"),
        ):
            ax.stairs(
                np.histogram(estimate[keep], bins=edges, density=True)[0],
                edges,
                baseline=None,
                color=color,
                linewidth=2.0,
                label=f"{name} ({estimate[keep].std() / scale:.3f})",
            )
        ax.plot(
            [lower, upper],
            [1 / (upper - lower)] * 2,
            color=C_TRUTH,
            linewidth=1.2,
            linestyle=DASHED,
            label=f"theoretical {UNIFORM}",
        )
        ax.set(xlabel=r"$\alpha$", xlim=(lower, upper), title=title)
        ax.legend(
            loc="lower center",
            ncols=2,
            title=rf"standard deviation relative to {UNIFORM} in brackets",
            title_fontsize=7.5,
            fontsize=7.5,
            columnspacing=1.2,
            handlelength=1.4,
            frameon=True,
            facecolor=SURFACE,
            edgecolor="none",
            framealpha=0.9,
        )
        if k:
            ax.tick_params(labelleft=False)
    hist_axes[0].set_ylabel("probability density")

    _caption(
        fig,
        f"{_describe(label, alpha_true.size)}.\n"
        "Top: likelihood and posterior share one scale (likelihood peak = 1) and coincide "
        "inside the prior range.\n"
        r"$\sigma_\mathrm{MLE}$ is the likelihood width and $\sigma_\mathrm{post}$ the "
        "posterior standard deviation. Bottom: one posterior draw per spectrum, each "
        "weighted equally.",
    )
    return fig


@_styled
def plot_pixel_noise_residuals(
    dataset: Dataset, label: str | None = None, edges: np.ndarray = SNR_BIN_EDGES
) -> Figure:
    """Supplementary: standardized pixel residuals, overall and by continuum S/N.

    Tests the noise generator directly: ``sqrt(w) * (F_obs - F_true)`` should be standard
    normal in every pixel and at every noise level.
    """
    residual = np.sqrt(dataset.ivar) * (dataset.flux_obs - dataset.flux_true)
    snr = np.sqrt(dataset.ivar)

    fig, (ax_hist, ax_bins) = plt.subplots(1, 2, figsize=(8.6, 3.9), layout="constrained")

    grid = np.linspace(-4.5, 4.5, 301)
    ax_hist.hist(
        residual.ravel(),
        bins=np.linspace(-4.5, 4.5, 46),
        density=True,
        color=C_POPULATION,
        edgecolor=SURFACE,
        linewidth=0.8,
        label="pixel residuals",
    )
    ax_hist.plot(grid, stats.norm.pdf(grid), color=C_TRUTH, label=r"$\mathcal{N}(0, 1)$")
    ax_hist.set(
        xlabel=r"$r = \sqrt{w}\,(F_\mathrm{obs} - F_\mathrm{true})$",
        ylabel="probability density",
        ylim=(0, 0.52),
        title="Standardized pixel-noise residuals",
    )
    ax_hist.text(
        0.03,
        0.96,
        f"mean {residual.mean():+.4f}\nstd {residual.std():.4f}",
        transform=ax_hist.transAxes,
        va="top",
        fontsize=8,
        color=INK_SECONDARY,
    )
    ax_hist.legend(loc="upper right")

    index = np.digitize(snr, edges) - 1
    centers = np.sqrt(edges[:-1] * edges[1:])
    filled = [k for k in range(len(centers)) if np.any(index == k)]
    means = [residual[index == k].mean() for k in filled]
    stds = [residual[index == k].std() for k in filled]
    for target in (0.0, 1.0):
        ax_bins.axhline(target, color=C_TRUTH, linewidth=1.0, linestyle=DASHED)
    ax_bins.plot(
        centers[filled],
        stds,
        color=INK_SECONDARY,
        marker="s",
        markersize=5,
        markeredgecolor=SURFACE,
        label="standard deviation (expected 1)",
    )
    ax_bins.plot(
        centers[filled],
        means,
        color=C_OBSERVED,
        marker="o",
        markersize=5,
        markeredgecolor=SURFACE,
        label="mean (expected 0)",
    )
    ax_bins.set(
        xlabel=r"continuum S/N per pixel, $S = \sqrt{w}$",
        ylabel="residual statistic",
        ylim=(-0.15, 1.3),
        title="Residual moments by noise level",
    )
    _snr_axis(ax_bins, edges[0], edges[-1])
    ax_bins.legend(loc="center right")

    _caption(
        fig,
        f"{_describe(label, len(dataset))}, {residual.size:,} pixels. "
        "Validates the injected noise against the stored IVAR.",
    )
    return fig


@_styled
def plot_posterior_pit(
    model: SpectralModel,
    dataset: Dataset,
    label: str | None = None,
    low_snr: float = 3.0,
    n_bins: int = 20,
) -> Figure:
    """Supplementary: probability integral transform of the exact posterior.

    The posterior CDF evaluated at the true alpha is uniform when the posterior is
    correct, for the whole dataset and for any subset chosen from the noise level alone.
    """
    post = analytical.posterior(dataset.flux_obs, dataset.ivar, model)
    pit = post.cdf(dataset.alpha)
    low = analytical.effective_snr(dataset.ivar, model) < low_snr

    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.9), sharey=True, layout="constrained")
    panels = (
        (np.ones_like(low), n_bins, f"All {len(dataset):,} spectra"),
        (
            low,
            max(n_bins // 2, 1),
            rf"Low S/N only: $S_\mathrm{{eff}}$ < {low_snr:g} ({low.sum():,} spectra)",
        ),
    )
    for ax, (keep, bins, title) in zip(axes, panels, strict=True):
        ax.hist(
            pit[keep],
            bins=np.linspace(0, 1, bins + 1),
            density=True,
            color=C_POSTERIOR,
            edgecolor=SURFACE,
            linewidth=1.0,
            label="exact posterior",
        )
        ax.plot([0, 1], [1, 1], color=C_TRUTH, linestyle=DASHED, label=f"theoretical {UNIFORM}")
        ax.set(
            xlabel=r"PIT, $u = P(\alpha \leq \alpha_\mathrm{true} \mid F_\mathrm{obs}, w)$",
            xlim=(0, 1),
            ylim=(0, 1.5),
            title=title,
        )
        if keep.sum() > 1:
            p_value = stats.kstest(pit[keep], "uniform").pvalue
            ax.text(
                0.03,
                0.05,
                f"KS p-value {p_value:.2f}",
                transform=ax.transAxes,
                fontsize=8,
                color=INK,
            )
        ax.legend(loc="upper right", ncols=2)
    axes[0].set_ylabel("probability density")

    _caption(
        fig,
        f"{_describe(label, len(dataset))}. Posterior calibration: the PIT is uniform when "
        "the posterior is correct.",
    )
    return fig


# ======================================================================================
# Figures of trained models
# ======================================================================================
#
# In these figures colour identifies the learned model. Analytical references are drawn
# in ink and gray: the truth as a solid ink line or a gray histogram, the Bayesian
# oracle as a dashed ink line, and the maximum-likelihood estimates as thin gray lines.
# Each model also has its own marker, so no comparison rests on colour alone.

MODEL_ORDER = MODEL_NAMES
MODEL_LABELS = {
    "flux_only": "A — Flux only",
    "loss_ivar": "B — IVAR loss",
    "input_ivar": "C — Input IVAR",
    "weighted_input": "D — Weighted input",
    "joint_ivar": "E — Joint IVAR",
    "weighted_output": "F — Weighted output",
}
MODEL_COLORS = {
    "flux_only": "#2a78d6",
    "loss_ivar": "#eb6834",
    "input_ivar": "#1baf7a",
    "weighted_input": "#b84aa8",
    "joint_ivar": "#5c6f00",
    "weighted_output": "#007780",
}
MODEL_MARKERS = {
    "flux_only": "o",
    "loss_ivar": "s",
    "input_ivar": "^",
    "weighted_input": "D",
    "joint_ivar": "v",
    "weighted_output": "P",
}
DATASET_LABELS = {
    "clean": "No noise",
    "constant_snr": "Constant noise",
    "variable_snr": "Spectrum-dependent noise",
    "regional_snr": "Wavelength-dependent noise",
}
A_VAE = r"$\hat\alpha_\mathrm{VAE}$"
DOTTED = (0, (1, 2))
DASHDOT = (0, (6, 2, 1, 2))


def _run_caption(context: dict) -> str:
    """Which model, data and checkpoint a per-run figure shows."""
    model = MODEL_LABELS.get(context["model_name"], context["model_name"])
    dataset = DATASET_LABELS.get(context["dataset_name"], context["dataset_name"])
    return (
        f"{model}  ·  {dataset}, {context['split']} split, {context['n_spectra']:,} spectra"
        f"  ·  seed {context['seed']}, {context['when']}"
    )


def _model_color(context: dict) -> str:
    return MODEL_COLORS.get(context["model_name"], C_MLE)


@_styled
def plot_reconstructions(result, context: dict) -> Figure:
    """VAE figure 1: example observations, their intrinsic spectra and the reconstructions."""
    p = result.predictions
    color = _model_color(context)
    x = p["wavelength"]
    n = len(p["example_indices"])
    has_oracle = "example_flux_bayes" in p
    truth = p["example_flux_true"]
    posterior_mean, at_mean = p["example_flux_posterior_mean"], p["example_flux_decoder_at_mean"]
    # The decoder-at-mean curve is drawn only where it can be told apart.
    show_at_mean = float(np.max(np.abs(at_mean - posterior_mean))) > 0.02
    regional = p["example_snr"].shape[1] == 2

    fig, axes = plt.subplots(
        2, n, figsize=(2.9 * n, 6.1), sharex=True, squeeze=False, layout="constrained"
    )
    curves = [truth, posterior_mean] + ([p["example_flux_bayes"]] if has_oracle else [])
    lo, hi = min(c.min() for c in curves), max(c.max() for c in curves)
    for k in range(n):
        top, bottom = axes[0, k], axes[1, k]
        top.plot(
            x,
            p["example_flux_obs"][k],
            color=C_OBSERVED,
            linewidth=0.8,
            label=r"observed, $F_\mathrm{obs}$",
        )
        top.plot(x, truth[k], color=C_TRUTH, label=r"intrinsic truth, $F_\mathrm{true}$")
        snr_eff = p["example_effective_snr"][k]
        if not np.isfinite(snr_eff):
            title = "no noise"
        elif regional:
            s1, s2 = p["example_snr"][k]
            title = rf"$S_\mathrm{{eff}}$ = {snr_eff:.1f}  ($S_1$ = {s1:.1f}, $S_2$ = {s2:.1f})"
        else:
            title = rf"$S_\mathrm{{eff}}$ = {snr_eff:.1f}"
        top.set_title(title)

        bottom.plot(x, truth[k], color=C_TRUTH, linewidth=1.2)
        if has_oracle:
            bottom.plot(
                x,
                p["example_flux_bayes"][k],
                color=C_TRUTH,
                linestyle=DASHED,
                linewidth=1.2,
                label="analytical posterior mean",
            )
        if show_at_mean:
            bottom.plot(
                x,
                at_mean[k],
                color=color,
                linewidth=1.0,
                linestyle=DOTTED,
                label="VAE, decoder at encoder mean",
            )
        bottom.plot(x, posterior_mean[k], color=color, linewidth=1.8, label="VAE posterior mean")
        bottom.set(xlabel=WAVELENGTH, ylim=(lo - 0.08 * (hi - lo), hi + 0.45 * (hi - lo)))
        first = rf"{A_TRUE} {p['example_alpha_true'][k]:.3f}"
        if has_oracle:
            first += rf"   {A_BAYES} {p['example_alpha_bayes'][k]:.3f}"
        second = (
            rf"{A_VAE} {p['example_alpha_posterior_mean'][k]:.3f}   "
            rf"RMSE$_F$ {p['example_flux_rmse_posterior_mean'][k]:.4f}"
        )
        bottom.text(
            0.5,
            0.97,
            first + "\n" + second,
            transform=bottom.transAxes,
            ha="center",
            va="top",
            fontsize=7.5,
            linespacing=1.3,
            color=INK_SECONDARY,
        )
        if k:
            bottom.tick_params(labelleft=False)
    axes[0, 0].set_ylabel("flux")
    axes[1, 0].set_ylabel("intrinsic flux")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    more_handles, more_labels = axes[1, 0].get_legend_handles_labels()
    fig.legend(
        handles + more_handles,
        labels + more_labels,
        loc="outside lower center",
        ncols=len(handles) + len(more_handles),
    )
    _caption(
        fig,
        _run_caption(context)
        + "\nTop: each observation, on its own flux axis. Bottom: its intrinsic spectrum and the "
        r"reconstructions, on a common axis. RMSE$_F$ is the VAE's intrinsic spectral error.",
    )
    return fig


@_styled
def plot_alpha_recovery(result, context: dict, max_points: int = 4000) -> Figure:
    """VAE figure 2: recovered against true alpha, for the oracle and the model."""
    p, details = result.predictions, result.details
    truth = p["alpha_true"]
    lo, hi = details["alpha_range"]
    columns = []
    if "alpha_bayes" in p:
        columns.append(("Bayesian oracle", p["alpha_bayes"], INK_SECONDARY, A_BAYES))
    columns.append(("VAE posterior mean", p["alpha_posterior_mean"], _model_color(context), A_VAE))

    snr = p["effective_snr"]
    rows = [("all spectra", np.ones(truth.size, dtype=bool))]
    if np.all(np.isfinite(snr)):
        low = snr < details["low_snr_max"]
        if low.sum() > 1:
            rows.append((rf"$S_\mathrm{{eff}}$ < {details['low_snr_max']:g}", low))

    fig, axes = plt.subplots(
        len(rows),
        len(columns),
        figsize=(4.3 * len(columns), 4.1 * len(rows)),
        squeeze=False,
        layout="constrained",
    )
    every = np.concatenate([column[1] for column in columns])
    y_lo, y_hi = min(every.min(), lo) - 0.05, max(every.max(), hi) + 0.22
    for r, (row_label, select) in enumerate(rows):
        chosen = np.flatnonzero(select)
        chosen = chosen[_subsample(chosen.size, max_points)]
        for c, (name, estimate, point_color, symbol) in enumerate(columns):
            ax = axes[r, c]
            error = (estimate - truth)[select]
            for bound in (lo, hi):
                ax.axhline(bound, color=INK_SECONDARY, linewidth=0.8, linestyle=DASHED, zorder=2)
            ax.plot([lo, hi], [lo, hi], color=C_TRUTH, linewidth=1.0, zorder=4)
            ax.scatter(
                truth[chosen],
                estimate[chosen],
                s=5,
                color=point_color,
                alpha=0.35,
                linewidths=0,
                rasterized=True,
                zorder=3,
            )
            ax.set(
                xlabel=A_TRUE,
                ylabel=symbol,
                xlim=(lo - 0.02, hi + 0.02),
                ylim=(y_lo, y_hi),
                title=f"{name}, {row_label} ({int(select.sum()):,})",
            )
            ax.text(
                0.03,
                0.97,
                f"RMSE {np.sqrt(np.mean(error**2)):.4f}\nbias {error.mean():+.4f}",
                transform=ax.transAxes,
                va="top",
                fontsize=8,
                color=INK_SECONDARY,
            )
    _caption(
        fig,
        _run_caption(context)
        + "\nPoint estimates of each spectrum against the truth. Dashed lines are the physical "
        "bounds; estimates are not clipped to them.",
    )
    return fig


def _series(table: dict, key: str) -> np.ndarray:
    """A per-bin series from an evaluation table, with missing entries as NaN."""
    return np.array([np.nan if v is None else v for v in table[key]], dtype=float)


@_styled
def plot_error_vs_snr(result, context: dict) -> Figure:
    """VAE figure 3: reconstruction error against effective S/N, with the analytical references."""
    table = result.details["by_snr_bin"]
    color = _model_color(context)
    marker = MODEL_MARKERS.get(context["model_name"], "o")
    edges = np.asarray(table["edges"], dtype=float)
    centers = np.sqrt(edges[:-1] * edges[1:])
    has_oracle = "oracle_bayes_alpha_rmse" in table

    fig, (ax_rmse, ax_gap) = plt.subplots(1, 2, figsize=(10.0, 4.5), layout="constrained")
    if has_oracle:
        ax_rmse.plot(
            centers,
            _series(table, "oracle_mle_alpha_rmse"),
            color=MUTED,
            linewidth=1.0,
            linestyle=DASHDOT,
            label="unconstrained MLE",
        )
        ax_rmse.plot(
            centers,
            _series(table, "oracle_cmle_alpha_rmse"),
            color=MUTED,
            linewidth=1.0,
            linestyle=DOTTED,
            label="constrained MLE",
        )
        ax_rmse.plot(
            centers,
            _series(table, "oracle_bayes_alpha_rmse"),
            color=C_TRUTH,
            linestyle=DASHED,
            label="Bayesian oracle",
        )
    ax_rmse.plot(
        centers,
        _series(table, "decoder_at_mean_alpha_rmse"),
        color=color,
        linewidth=1.0,
        marker=marker,
        markersize=4.5,
        markerfacecolor=SURFACE,
        label="VAE, decoder at encoder mean",
    )
    ax_rmse.plot(
        centers,
        _series(table, "posterior_mean_alpha_rmse"),
        color=color,
        marker=marker,
        markersize=5,
        markeredgecolor=SURFACE,
        label="VAE posterior mean",
    )
    for center, count in zip(centers, table["n_spectra"], strict=True):
        if count:
            ax_rmse.text(
                center,
                0.015,
                f"{count:,}",
                transform=ax_rmse.get_xaxis_transform(),
                ha="center",
                fontsize=6.5,
                color=MUTED,
            )
    ax_rmse.set(
        yscale="log",
        xlabel=S_EFF,
        ylabel=r"RMSE of $\alpha$",
        title="Error of the recovered parameter",
    )
    _snr_axis(ax_rmse, edges[0], edges[-1])
    ax_rmse.legend(loc="upper right", fontsize=8)

    if has_oracle:
        ax_gap.plot(
            centers,
            _series(table, "oracle_bayes_alpha_rmse"),
            color=C_TRUTH,
            linestyle=DASHED,
            label="Bayesian oracle RMSE, for scale",
        )
        ax_gap.plot(
            centers,
            np.sqrt(_series(table, "decoder_at_mean_oracle_gap_mse")),
            color=color,
            linewidth=1.0,
            marker=marker,
            markersize=4.5,
            markerfacecolor=SURFACE,
            label="VAE, decoder at encoder mean",
        )
        ax_gap.plot(
            centers,
            np.sqrt(_series(table, "posterior_mean_oracle_gap_mse")),
            color=color,
            marker=marker,
            markersize=5,
            markeredgecolor=SURFACE,
            label="VAE posterior mean",
        )
    ax_gap.set(
        yscale="log",
        xlabel=S_EFF,
        ylabel=r"RMS of $\hat\alpha_\mathrm{VAE} - \hat\alpha_\mathrm{Bayes}$",
        title="Distance from the Bayesian posterior mean",
    )
    _snr_axis(ax_gap, edges[0], edges[-1])
    ax_gap.legend(loc="upper right", fontsize=8)
    _caption(
        fig,
        _run_caption(context)
        + f"\n{len(edges) - 1} fixed logarithmic bins of effective S/N; small numbers count the "
        "spectra in each bin. Right: how far the model's estimate is from the optimal one.",
    )
    return fig


def _population_panel(
    ax, title, truth, reference, model, color, alpha_range, bin_width=0.05, *, show_details=True
):
    """Histograms of alpha: the true population, an analytical reference and the model.

    Returns the height of the tallest histogram bar, for a shared axis limit.

    ``reference`` and ``model`` are ``(label, values)`` with values of shape ``(N,)`` or
    ``(repeats, N)``; the first repeat is drawn and the statistics average over repeats.
    """
    from ivar_vae.metrics import alpha_w1, dispersion_ratio

    lo, hi = alpha_range
    plotted = [np.atleast_2d(values)[0] for _, values in (reference, model) if values is not None]
    low_q = min(np.quantile(v, 0.001) for v in plotted)
    high_q = max(np.quantile(v, 0.999) for v in plotted)
    left = min(lo, np.floor(low_q / bin_width) * bin_width)
    right = max(hi, np.ceil(high_q / bin_width) * bin_width)
    edges = np.arange(left, right + 0.5 * bin_width, bin_width)

    def summary(values):
        repeats = np.atleast_2d(values)
        ratio = np.mean([dispersion_ratio(v, alpha_range) for v in repeats])
        distance = np.mean([alpha_w1(v, alpha_range) for v in repeats])
        return f"({ratio:.3f}; {distance:.4f})"

    heights, _, _ = ax.hist(
        truth,
        bins=edges,
        density=True,
        color=C_POPULATION,
        edgecolor=SURFACE,
        linewidth=0.8,
        label=f"intrinsic truth {summary(truth)}" if show_details else "intrinsic truth",
    )
    peak = float(np.max(heights))
    for (label, values), line_color, width in (
        (reference, INK_SECONDARY, 1.4),
        (model, color, 2.0),
    ):
        if values is None:
            continue
        density = np.histogram(np.atleast_2d(values)[0], bins=edges, density=True)[0]
        peak = max(peak, float(np.max(density)))
        ax.stairs(
            density,
            edges,
            baseline=None,
            color=line_color,
            linewidth=width,
            label=f"{label} {summary(values)}" if show_details else label,
        )
    ax.plot([lo, hi], [1 / (hi - lo)] * 2, color=C_TRUTH, linewidth=1.0, linestyle=DASHED)
    ax.set(xlabel=r"$\alpha$", xlim=(edges[0], edges[-1]), title=title)
    if show_details:
        outside = out_of_range_fraction(model[1], alpha_range)
        ax.text(
            0.02,
            0.03,
            f"{100 * outside:.1f}% of VAE values outside [{lo:g}, {hi:g}]",
            transform=ax.transAxes,
            fontsize=7.5,
            color=INK,
        )
        ax.legend(loc="upper center", ncols=1, fontsize=7.5, handlelength=1.4)
    return peak


@_styled
def plot_alpha_population(result, context: dict) -> Figure:
    """VAE figure 4: distributions of alpha for point estimates, posterior and prior samples."""
    p, details = result.predictions, result.details
    color = _model_color(context)
    alpha_range = tuple(details["alpha_range"])
    truth, snr = p["alpha_true"], p["effective_snr"]
    has_oracle = "alpha_bayes" in p
    samples = p["alpha_posterior_samples"]
    exact = p["alpha_exact_posterior_samples"] if has_oracle else None
    low = snr < details["low_snr_max"] if np.all(np.isfinite(snr)) else np.zeros(truth.size, bool)

    fig, axes = plt.subplots(2, 2, figsize=(10.0, 8.2), sharey=True, layout="constrained")
    (ax_point, ax_post), (ax_low, ax_prior) = axes
    peaks = []
    peaks.append(
        _population_panel(
            ax_point,
            "Point estimates",
            truth,
            ("analytical posterior means", p["alpha_bayes"] if has_oracle else None),
            ("VAE posterior means", p["alpha_posterior_mean"]),
            color,
            alpha_range,
        )
    )
    peaks.append(
        _population_panel(
            ax_post,
            "Posterior samples, one per spectrum",
            truth,
            ("exact posterior samples", exact),
            ("VAE posterior samples", samples),
            color,
            alpha_range,
        )
    )
    if low.sum() > 1:
        peaks.append(
            _population_panel(
                ax_low,
                rf"Posterior samples, $S_\mathrm{{eff}}$ < {details['low_snr_max']:g} "
                f"({int(low.sum()):,} spectra)",
                truth[low],
                ("exact posterior samples", exact[:, low] if has_oracle else None),
                ("VAE posterior samples", samples[:, low]),
                color,
                alpha_range,
            )
        )
    else:
        ax_low.axis("off")
        ax_low.text(0.5, 0.5, "no low-S/N spectra in this dataset", ha="center", color=MUTED)
    peaks.append(
        _population_panel(
            ax_prior,
            f"Prior samples ({result.prior['prior_alpha'].size:,} decoded latents)",
            truth,
            ("", None),
            ("VAE prior samples", result.prior["prior_alpha"]),
            color,
            alpha_range,
        )
    )
    # Room for the legends above a well-recovered population; more if a model piles up.
    ax_point.set_ylim(0, float(np.clip(1.5 * max(peaks), 1.75, 6.0)))
    for ax in (ax_point, ax_low):
        ax.set_ylabel("probability density")
    _caption(
        fig,
        _run_caption(context)
        + "\nBrackets: standard deviation relative to "
        + UNIFORM
        + "; Wasserstein-1 distance to it. The dashed line is the uniform density. "
        "Values outside the physical range are kept.",
    )
    return fig


@_styled
def plot_line_flux_joint(result, context: dict, max_points: int = 3000) -> Figure:
    """VAE figure 5: joint distribution of the two measured line fluxes."""
    p = result.predictions
    color = _model_color(context)
    panels = (
        ("Intrinsic truth", p["line_fractions_true"], C_OBSERVED),
        ("VAE posterior samples", p["sample_line_fractions"], color),
        ("VAE prior samples", result.prior["prior_line_fractions"], color),
    )
    every = np.concatenate([np.reshape(values, (-1, 2)) for _, values, _ in panels])
    lo = min(-0.1, float(np.quantile(every, 0.002)))
    hi = max(1.1, float(np.quantile(every, 0.998)))

    fig, axes = plt.subplots(
        1, 3, figsize=(11.0, 4.3), sharex=True, sharey=True, layout="constrained"
    )
    for ax, (title, fractions, point_color) in zip(axes, panels, strict=True):
        flat = np.reshape(fractions, (-1, 2))
        total = flat.sum(axis=1)
        # The first set of posterior samples is drawn; the statistics use all of them.
        shown = (
            np.reshape(fractions, (-1, fractions.shape[-2], 2))[0] if fractions.ndim == 3 else flat
        )
        keep = _subsample(shown.shape[0], max_points)
        ax.plot([0, 1], [1, 0], color=C_TRUTH, linewidth=1.0, zorder=4)
        ax.scatter(
            shown[keep, 0],
            shown[keep, 1],
            s=5,
            color=point_color,
            alpha=0.4,
            linewidths=0,
            rasterized=True,
            zorder=3,
        )
        ax.set(
            xlabel=r"measured line 1 flux, $L_1 / L_\mathrm{total}$",
            xlim=(lo, hi),
            ylim=(lo, hi),
            aspect="equal",
            title=title,
        )
        ax.text(
            0.97,
            0.97,
            f"flux-conservation RMSE {np.sqrt(np.mean((total - 1) ** 2)):.4f}\n"
            f"mean total line flux {total.mean():.4f}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=7.5,
            color=INK_SECONDARY,
        )
    axes[0].set_ylabel(r"measured line 2 flux, $L_2 / L_\mathrm{total}$")
    _caption(
        fig,
        _run_caption(context)
        + "\nLine fluxes are integrated from each decoded spectrum and divided by the fixed "
        r"theoretical total. The line is flux conservation, $L_1 + L_2 = L_\mathrm{total}$.",
    )
    return fig


@_styled
def plot_ivar_sensitivity(result, context: dict, max_points: int = 2500) -> Figure:
    """VAE figure 6: response of the inferred alpha to IVAR, with the flux held fixed."""
    s, values = result.sensitivity, result.metrics
    color = _model_color(context)
    flags = result.details.get("sensitivity_inputs", {})

    fig, (ax_curve, ax_ensemble) = plt.subplots(
        1, 2, figsize=(10.5, 4.7), gridspec_kw={"width_ratios": [1.45, 1.0]}, layout="constrained"
    )
    ratios, vae = s["smooth_ratios"], s["smooth_alpha_vae"]
    ax_curve.plot(
        ratios,
        s["smooth_alpha_mle"],
        color=MUTED,
        linewidth=1.0,
        linestyle=DASHDOT,
        label="unconstrained MLE",
    )
    ax_curve.plot(
        ratios, s["smooth_alpha_oracle"], color=C_TRUTH, linestyle=DASHED, label="Bayesian oracle"
    )
    ax_curve.fill_between(
        ratios,
        vae - s["smooth_alpha_std_vae"],
        vae + s["smooth_alpha_std_vae"],
        color=color,
        alpha=0.15,
        linewidth=0,
        label="VAE posterior, ±1 standard deviation",
    )
    ax_curve.plot(ratios, vae, color=color, linewidth=2.2, label="VAE posterior mean")
    ax_curve.set(
        xscale="log",
        xlabel=r"relative IVAR, $w_1 / w_2$",
        ylabel=r"inferred $\alpha$",
        title="Fixed conflicting profile",
    )
    ax_curve.set_xticks([1 / 25, 1 / 5, 1, 5, 25], ["1:25", "1:5", "1:1", "5:1", "25:1"])
    ax_curve.minorticks_off()
    ax_curve.legend(loc="upper left", fontsize=8)
    ax_curve.text(
        0.97,
        0.04,
        f"response amplitude {values['sensitivity/response_amplitude']:+.3f} "
        f"(oracle {values['sensitivity/oracle_response_amplitude']:+.3f})\n"
        f"centred response RMSE {values['sensitivity/response_rmse_vs_oracle']:.4f}\n"
        f"absolute RMSE {values['sensitivity/alpha_rmse_vs_oracle']:.4f}",
        transform=ax_curve.transAxes,
        ha="right",
        fontsize=7.5,
        color=INK_SECONDARY,
    )

    centre = s["ensemble_alpha_oracle"].shape[1] // 2
    changed = np.arange(s["ensemble_alpha_oracle"].shape[1]) != centre
    oracle = (s["ensemble_alpha_oracle"] - s["ensemble_alpha_oracle"][:, [centre]])[
        :, changed
    ].ravel()
    model = (s["ensemble_alpha_vae"] - s["ensemble_alpha_vae"][:, [centre]])[:, changed].ravel()
    keep = _subsample(oracle.size, max_points)
    limit = 1.05 * max(np.quantile(np.abs(oracle), 0.995), np.quantile(np.abs(model), 0.995), 1e-3)
    ax_ensemble.plot([-limit, limit], [-limit, limit], color=C_TRUTH, linewidth=1.0, zorder=4)
    ax_ensemble.axhline(0, color=AXIS, linewidth=0.8)
    ax_ensemble.scatter(
        oracle[keep],
        model[keep],
        s=6,
        color=color,
        alpha=0.4,
        linewidths=0,
        rasterized=True,
        zorder=3,
    )
    ax_ensemble.set(
        xlabel=r"exact response, $\Delta\hat\alpha_\mathrm{Bayes}$",
        ylabel=r"VAE response, $\Delta\hat\alpha_\mathrm{VAE}$",
        xlim=(-limit, limit),
        ylim=(-limit, limit),
        aspect="equal",
        title=f"{s['ensemble_alpha_oracle'].shape[0]} noisy spectra, IVAR ratio changed",
    )
    ax_ensemble.text(
        0.03,
        0.97,
        f"response gain {values['sensitivity/ensemble/response_gain']:.3f} (1 is exact)\n"
        f"centred response RMSE {values['sensitivity/ensemble/response_rmse_vs_oracle']:.4f}",
        transform=ax_ensemble.transAxes,
        va="top",
        fontsize=7.5,
        color=INK_SECONDARY,
    )
    note = "The flux is held fixed and only the IVAR changes; the same latent noise is used at every IVAR."
    if not flags.get("regional_profiles_in_training_distribution", True):
        note += (
            "\nThis dataset has no IVAR differences between the two regions, so these inputs "
            "lie outside the model's training distribution."
        )
    factors = s["ensemble_factors"]
    _caption(
        fig,
        _run_caption(context)
        + "\n"
        + note
        + f" Right: $w_1 / w_2$ of each spectrum multiplied by {factors.min():g} to {factors.max():g} "
        "at fixed total.",
    )
    return fig


def vae_figures(result, context: dict) -> dict[str, Figure]:
    """The primary figures of one trained model, keyed by their file and W&B names."""
    figures = {
        "reconstructions": plot_reconstructions(result, context),
        "alpha_recovery": plot_alpha_recovery(result, context),
    }
    if "by_snr_bin" in result.details:
        figures["error_vs_snr"] = plot_error_vs_snr(result, context)
    figures["alpha_distribution"] = plot_alpha_population(result, context)
    figures["line_flux_joint"] = plot_line_flux_joint(result, context)
    if result.sensitivity:
        figures["ivar_sensitivity"] = plot_ivar_sensitivity(result, context)
    return figures


# ======================================================================================
# Comparisons of trained models
# ======================================================================================
#
# ``runs`` maps a model name to its evaluations, one per training seed, in the order of
# MODEL_ORDER. Panels that show individual spectra or samples use the first seed; curves
# show the mean over seeds with a band from the lowest to the highest seed.


def _ordered(runs: dict) -> list[str]:
    return [name for name in MODEL_ORDER if name in runs] + [
        n for n in runs if n not in MODEL_ORDER
    ]


def _comparison_caption(context: dict, extra: str = "") -> str:
    dataset = DATASET_LABELS.get(context["dataset_name"], context["dataset_name"])
    seeds = ", ".join(str(seed) for seed in context["seeds"])
    text = f"{dataset}, {context['split']} split, {context['n_spectra']:,} spectra  ·  training seeds {seeds}"
    return text + ("\n" + extra if extra else "")


def _seed_band(ax, x, series: list[np.ndarray], color, marker, label, **kwargs):
    """Mean over seeds as a line with markers, and the seed-to-seed range as a band."""
    stack = np.stack(series)
    mean = np.nanmean(stack, axis=0)
    if len(series) > 1:
        ax.fill_between(
            x,
            np.nanmin(stack, axis=0),
            np.nanmax(stack, axis=0),
            color=color,
            alpha=0.18,
            linewidth=0,
        )
    ax.plot(
        x,
        mean,
        color=color,
        marker=marker,
        markersize=4.5,
        markeredgecolor=SURFACE,
        label=label,
        **kwargs,
    )


@_styled
def plot_comparison_reconstructions(runs: dict, context: dict) -> Figure:
    """Comparison figure 1: the same example spectra reconstructed by every model."""
    names = _ordered(runs)
    first = runs[names[0]][0].predictions
    x, n = first["wavelength"], len(first["example_indices"])
    has_oracle = "example_flux_bayes" in first
    regional = first["example_snr"].shape[1] == 2
    truth = first["example_flux_true"]
    every = [truth] + [runs[name][0].predictions["example_flux_posterior_mean"] for name in names]
    lo, hi = min(c.min() for c in every), max(c.max() for c in every)

    fig, axes = plt.subplots(
        len(names) + 1,
        n,
        figsize=(2.9 * n, 2.3 + 1.75 * len(names)),
        sharex=True,
        squeeze=False,
        layout="constrained",
        gridspec_kw={"height_ratios": [1.25] + [1.0] * len(names)},
    )
    for k in range(n):
        ax = axes[0, k]
        ax.plot(x, first["example_flux_obs"][k], color=C_OBSERVED, linewidth=0.8, label="observed")
        ax.plot(x, truth[k], color=C_TRUTH, label="intrinsic truth")
        snr_eff = first["example_effective_snr"][k]
        if regional:
            s1, s2 = first["example_snr"][k]
            title = rf"$S_\mathrm{{eff}}$ = {snr_eff:.1f}  ($S_1$ = {s1:.1f}, $S_2$ = {s2:.1f})"
        else:
            title = rf"$S_\mathrm{{eff}}$ = {snr_eff:.1f}"
        ax.set_title(
            title + "\n" + rf"{A_TRUE} = {first['example_alpha_true'][k]:.3f}", fontsize=8.5
        )
    axes[0, 0].set_ylabel("observed flux")
    for row, name in enumerate(names, start=1):
        p, color = runs[name][0].predictions, MODEL_COLORS.get(name, C_MLE)
        for k in range(n):
            ax = axes[row, k]
            ax.plot(x, truth[k], color=C_TRUTH, linewidth=1.1, label="intrinsic truth")
            if has_oracle:
                ax.plot(
                    x,
                    first["example_flux_bayes"][k],
                    color=C_TRUTH,
                    linestyle=DASHED,
                    linewidth=1.1,
                    label="analytical posterior mean",
                )
            ax.plot(
                x,
                p["example_flux_posterior_mean"][k],
                color=color,
                linewidth=1.7,
                label="VAE posterior mean",
            )
            ax.set_ylim(lo - 0.08 * (hi - lo), hi + 0.3 * (hi - lo))
            ax.text(
                0.5,
                0.95,
                rf"{A_VAE} {p['example_alpha_posterior_mean'][k]:.3f}   "
                rf"RMSE$_F$ {p['example_flux_rmse_posterior_mean'][k]:.4f}",
                transform=ax.transAxes,
                ha="center",
                va="top",
                fontsize=7.5,
                color=INK_SECONDARY,
            )
            if k:
                ax.tick_params(labelleft=False)
        axes[row, 0].set_ylabel(
            MODEL_LABELS.get(name, name), color=color, fontsize=8.5, fontweight="semibold"
        )
    for ax in axes[-1]:
        ax.set_xlabel(WAVELENGTH)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    more_handles, more_labels = axes[1, 0].get_legend_handles_labels()
    # The model curves are identified by the colour of their row label, not by the legend.
    keep = [
        i
        for i, label in enumerate(more_labels)
        if label not in labels and label != "VAE posterior mean"
    ]
    fig.legend(
        handles + [more_handles[i] for i in keep],
        labels + [more_labels[i] for i in keep],
        loc="outside lower center",
        ncols=5,
    )
    _caption(
        fig,
        _comparison_caption(
            context,
            f"Top row: the observations. Each row below: one model (seed {context['seeds'][0]}); the "
            "coloured curve is its posterior-mean reconstruction, over the truth and the analytical "
            r"posterior mean. RMSE$_F$ is the intrinsic spectral error.",
        ),
    )
    return fig


@_styled
def plot_comparison_alpha_recovery(runs: dict, context: dict, max_points: int = 3000) -> Figure:
    """Comparison figure 2: recovered against true alpha for the oracle and every model."""
    names = _ordered(runs)
    first = runs[names[0]][0]
    p, details = first.predictions, first.details
    truth, snr = p["alpha_true"], p["effective_snr"]
    lo, hi = details["alpha_range"]
    columns = []
    if "alpha_bayes" in p:
        columns.append(("Bayesian oracle", p["alpha_bayes"], INK_SECONDARY))
    for name in names:
        columns.append(
            (
                MODEL_LABELS.get(name, name),
                runs[name][0].predictions["alpha_posterior_mean"],
                MODEL_COLORS.get(name, C_MLE),
            )
        )
    rows = [("all spectra", np.ones(truth.size, dtype=bool))]
    if np.all(np.isfinite(snr)) and (snr < details["low_snr_max"]).sum() > 1:
        rows.append(
            (rf"$S_\mathrm{{eff}}$ < {details['low_snr_max']:g}", snr < details["low_snr_max"])
        )

    every = np.concatenate([column[1] for column in columns])
    y_lo, y_hi = (
        min(np.quantile(every, 0.0005), lo) - 0.05,
        max(np.quantile(every, 0.9995), hi) + 0.24,
    )
    fig, axes = plt.subplots(
        len(rows),
        len(columns),
        figsize=(2.55 * len(columns), 2.9 * len(rows)),
        sharex=True,
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    for r, (row_label, select) in enumerate(rows):
        chosen = np.flatnonzero(select)
        chosen = chosen[_subsample(chosen.size, max_points)]
        for c, (label, estimate, color) in enumerate(columns):
            ax = axes[r, c]
            error = (estimate - truth)[select]
            for bound in (lo, hi):
                ax.axhline(bound, color=INK_SECONDARY, linewidth=0.8, linestyle=DASHED, zorder=2)
            ax.plot([lo, hi], [lo, hi], color=C_TRUTH, linewidth=1.0, zorder=4)
            ax.scatter(
                truth[chosen],
                estimate[chosen],
                s=4,
                color=color,
                alpha=0.35,
                linewidths=0,
                rasterized=True,
                zorder=3,
            )
            ax.set(xlim=(lo - 0.02, hi + 0.02), ylim=(y_lo, y_hi))
            if r == 0:
                ax.set_title(label, fontsize=8.5)
            if r == len(rows) - 1:
                ax.set_xlabel(A_TRUE)
            ax.text(
                0.04,
                0.96,
                f"RMSE {np.sqrt(np.mean(error**2)):.4f}\nbias {error.mean():+.4f}",
                transform=ax.transAxes,
                va="top",
                fontsize=7.5,
                color=INK_SECONDARY,
            )
        axes[r, 0].set_ylabel(rf"recovered $\alpha$, {row_label}")
    _caption(
        fig,
        _comparison_caption(
            context,
            f"Posterior-mean estimates of the models (seed {context['seeds'][0]}) and of the exact posterior. "
            "Dashed lines are the physical bounds; estimates are not clipped.",
        ),
    )
    return fig


@_styled
def plot_comparison_error_vs_snr(regimes: dict, contexts: dict, *, include_flux=False) -> Figure:
    """Comparison figure 3: reconstruction error against effective S/N for every model.

    Each dataset has alpha RMSE and the alpha oracle gap, with an optional intrinsic
    flux RMSE panel. A single dataset is drawn as a row, several as one column each.
    """
    single = len(regimes) == 1
    n_metrics = 3 if include_flux else 2
    if single:
        fig, grid = plt.subplots(
            1, n_metrics, figsize=(5.4 * n_metrics, 4.7), squeeze=False, layout="constrained"
        )
        columns = grid
    else:
        fig, grid = plt.subplots(
            n_metrics,
            len(regimes),
            figsize=(5.4 * len(regimes), 4.0 * n_metrics),
            sharex=True,
            squeeze=False,
            layout="constrained",
        )
        columns = grid.T
    for axes, (dataset, runs) in zip(columns, regimes.items(), strict=True):
        ax_rmse, *middle, ax_gap = axes
        names = _ordered(runs)
        table = runs[names[0]][0].details["by_snr_bin"]
        edges = np.asarray(table["edges"], dtype=float)
        centers = np.sqrt(edges[:-1] * edges[1:])
        oracle = _series(table, "oracle_bayes_alpha_rmse")
        ax_rmse.plot(
            centers, oracle, color=C_TRUTH, linestyle=DASHED, label="Bayesian oracle", zorder=5
        )
        ax_gap.plot(
            centers,
            oracle,
            color=C_TRUTH,
            linestyle=DASHED,
            label="Bayesian oracle RMSE, for scale",
            zorder=5,
        )
        if include_flux:
            (ax_flux,) = middle
            oracle_flux_key = "oracle_bayes_flux_rmse"
            oracle_flux = next(
                (
                    _series(r.details["by_snr_bin"], oracle_flux_key)
                    for results in runs.values()
                    for r in results
                    if oracle_flux_key in r.details["by_snr_bin"]
                ),
                None,
            )
            if oracle_flux is not None:
                ax_flux.plot(centers, oracle_flux, color=C_TRUTH, linestyle=DASHED, zorder=5)
            ax_flux.set(
                yscale="log",
                ylabel="Intrinsic flux RMSE",
                title="Error of the recovered spectrum",
                xlabel=S_EFF if single else "",
            )
        for name in names:
            color, marker = MODEL_COLORS.get(name, C_MLE), MODEL_MARKERS.get(name, "o")
            label = MODEL_LABELS.get(name, name)
            _seed_band(
                ax_rmse, centers,
                [_series(r.details["by_snr_bin"], "posterior_mean_alpha_rmse") for r in runs[name]],
                color, marker, label,
            )  # fmt: skip
            _seed_band(
                ax_gap, centers,
                [np.sqrt(_series(r.details["by_snr_bin"], "posterior_mean_oracle_gap_mse")) for r in runs[name]],
                color, marker, label,
            )  # fmt: skip
            if include_flux:
                _seed_band(
                    ax_flux, centers,
                    [_series(r.details["by_snr_bin"], "posterior_mean_flux_rmse") for r in runs[name]],
                    color, marker, label,
                )  # fmt: skip
        ax_rmse.set(
            yscale="log",
            ylabel=r"RMSE of $\alpha$",
            title="Error of the recovered parameter"
            if single
            else DATASET_LABELS.get(dataset, dataset),
        )
        ax_gap.set(
            yscale="log",
            xlabel=S_EFF,
            ylabel=r"RMS of $\hat\alpha_\mathrm{VAE} - \hat\alpha_\mathrm{Bayes}$",
            title="Distance from the Bayesian posterior mean" if single else "",
        )
        if single:
            ax_rmse.set_xlabel(S_EFF)
        if include_flux:
            ax_gap.legend(handles=[ax_gap.lines[0]], loc="upper right", fontsize=7.5)
        for ax in axes:
            _snr_axis(ax, edges[0], edges[-1])
        for center, count in zip(centers, table["n_spectra"], strict=True):
            if count:
                ax_rmse.text(center, 0.015, f"{count:,}", transform=ax_rmse.get_xaxis_transform(),
                             ha="center", fontsize=6.5, color=MUTED)  # fmt: skip
    columns[0][0].legend(loc="upper right", fontsize=7.5)
    context = next(iter(contexts.values()))
    seeds = ", ".join(str(seed) for seed in context["seeds"])
    which = (
        DATASET_LABELS.get(next(iter(regimes)), "")
        + f", {context['split']} split, {context['n_spectra']:,} spectra"
        if single
        else f"{context['split'].capitalize()} split, {context['n_spectra']:,} spectra per noise regime"
    )
    _caption(
        fig,
        f"{which}  ·  training seeds {seeds}: lines are the mean over seeds, bands the range.\n"
        "Posterior-mean estimates in fixed logarithmic bins of effective S/N; small numbers count the spectra per bin.",
    )
    return fig


@_styled
def plot_weighted_flux_recovery(results: list, context: dict) -> Figure:
    """Model F's IVAR profiles and flux error by predicted IVAR at the latent mean."""
    color = MODEL_COLORS["weighted_output"]
    p = results[0].predictions
    diagnostics = [result.details["flux_recovery"] for result in results]
    fig, axes = plt.subplots(
        1, 3, figsize=(13.4, 4.5), layout="constrained", width_ratios=[1, 1, 2.0]
    )
    for ax, k in zip(axes[:2], (0, -1), strict=True):
        ax.step(
            p["wavelength"], p["example_ivar_obs"][k], where="mid", color=C_TRUTH, label="Measured"
        )
        ax.plot(p["wavelength"], p["example_ivar_decoder_at_mean"][k], color=color, label="Decoded")
        ax.set(
            xlabel=WAVELENGTH,
            yscale="log",
            title=rf"Effective S/N {p['example_effective_snr'][k]:.1f}",
        )
    axes[0].set_ylabel("Physical IVAR")
    axes[0].legend(fontsize=8)

    lower = diagnostics[0]["predicted_norm_ivar_bin_lower"]
    x = np.arange(len(lower))
    labels = [f"<{lower[1]:g}"]
    labels.extend(f"{lo:g}–{hi:g}" for lo, hi in zip(lower[1:-1], lower[2:], strict=True))
    labels.append(f"≥{lower[-1]:g}")
    ax = axes[2]
    ax.axvspan(-0.5, 0.5, color=GRID, alpha=0.45, linewidth=0)
    for key, marker, label in (
        ("intrinsic_flux_rmse", "o", "Intrinsic flux RMSE"),
        ("abs_flux_error_p99", "s", "99th percentile absolute flux error"),
    ):
        series = np.array([d[key] for d in diagnostics], dtype=float)
        present = np.isfinite(series).any(axis=0)
        _seed_band(
            ax,
            x[present],
            list(series[:, present]),
            color,
            marker,
            label,
            linestyle="-" if marker == "o" else DASHED,
        )
    ax.set(
        xlabel="Predicted normalized IVAR",
        ylabel="Physical flux error",
        yscale="log",
        title="Error when recovering physical flux",
        xlim=(-0.5, len(lower) - 0.5),
    )
    ax.set_xticks(x, labels, rotation=35, ha="right", fontsize=8)
    ax.legend(fontsize=8)
    _caption(
        fig,
        _comparison_caption(
            context,
            f"Decoder evaluated at the posterior latent mean. IVAR profiles use seed {context['seeds'][0]}.\n"
            "Flux errors use the simulated truth. Bands span the seeds. The shaded bin uses the denominator floor.",
        ),
    )
    return fig


@_styled
def plot_comparison_population(
    runs: dict, context: dict, *, posterior_only: bool = False
) -> Figure:
    """Compare alpha populations for each model, optionally focusing on the posterior draws."""
    names = _ordered(runs)
    first = runs[names[0]][0]
    details = first.details
    alpha_range = tuple(details["alpha_range"])
    truth, snr = first.predictions["alpha_true"], first.predictions["effective_snr"]
    has_oracle = "alpha_bayes" in first.predictions
    low = snr < details["low_snr_max"] if np.all(np.isfinite(snr)) else np.zeros(truth.size, bool)
    titles = [
        "Point estimates",
        "Posterior samples",
        rf"Posterior samples, $S_\mathrm{{eff}}$ < {details['low_snr_max']:g}",
        "Prior samples",
    ]
    columns = slice(1, 3) if posterior_only else slice(None)
    titles = titles[columns]

    fig, axes = plt.subplots(
        len(names),
        len(titles),
        figsize=(7.3 if posterior_only else 13.0, 2.75 * len(names)),
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    peaks = []
    for row, name in enumerate(names):
        p, color = runs[name][0].predictions, MODEL_COLORS.get(name, C_MLE)
        exact = p["alpha_exact_posterior_samples"] if has_oracle else None
        panels = [
            (
                truth,
                ("analytical means", p["alpha_bayes"] if has_oracle else None),
                ("VAE means", p["alpha_posterior_mean"]),
            ),
            (truth, ("exact samples", exact), ("VAE samples", p["alpha_posterior_samples"])),
            (
                truth[low],
                ("exact samples", exact[:, low] if has_oracle else None),
                ("VAE samples", p["alpha_posterior_samples"][:, low]),
            ),
            (truth, ("", None), ("VAE prior samples", runs[name][0].prior["prior_alpha"])),
        ]
        for column, (population, reference, model) in enumerate(panels[columns]):
            ax = axes[row, column]
            if population.size < 2:
                ax.axis("off")
                continue
            peaks.append(
                _population_panel(
                    ax,
                    titles[column] if row == 0 else "",
                    population,
                    reference,
                    model,
                    color,
                    alpha_range,
                )
            )
            ax.get_legend().remove()
            ax.legend(loc="upper center", fontsize=6.5, handlelength=1.2)
            if row < len(names) - 1:
                ax.set_xlabel("")
        axes[row, 0].set_ylabel(
            MODEL_LABELS.get(name, name), color=color, fontsize=8.5, fontweight="semibold"
        )
    axes[0, 0].set_ylim(0, float(np.clip(1.6 * max(peaks), 1.9, 6.0)))
    drawn = [ax for ax in axes.ravel() if ax.axison]
    if "weighted_output" in runs:
        lo, hi = alpha_range
        margin = 0.25 * (hi - lo)
        left, right = lo - margin, hi + margin
        range_note = " The view focuses on the intrinsic range. Scores include the tails."
    else:
        left, right = min(ax.get_xlim()[0] for ax in drawn), max(ax.get_xlim()[1] for ax in drawn)
        range_note = ""
    for ax in drawn:
        ax.set_xlim(left, right)
    caption = (
        f"One row per model (seed {context['seeds'][0]}). Brackets: standard deviation relative to "
        + UNIFORM
        + "; Wasserstein-1 distance to it. Gray: the true population. Dashed: the uniform density."
    )
    if posterior_only:
        caption = (
            f"Each row uses seed {context['seeds'][0]}. Gray shows intrinsic truth. "
            "The dashed line shows uniform density.\n"
            f"Legends show relative dispersion and Wasserstein-1 distance to {UNIFORM}."
        )
    _caption(fig, _comparison_caption(context, caption + range_note))
    return fig


@_styled
def plot_posterior_population_slide(runs: dict, context: dict) -> Figure:
    """A 16:9 posterior population comparison with models across the columns."""
    names = _ordered(runs)
    first = runs[names[0]][0]
    truth = first.predictions["alpha_true"]
    low_snr = first.details["low_snr_max"]
    alpha_range = tuple(first.details["alpha_range"])
    lo, hi = alpha_range
    low = first.predictions["effective_snr"] < low_snr
    groups = (
        ("All spectra", "", np.ones(truth.size, dtype=bool)),
        ("Low S/N", rf"$S_\mathrm{{eff}} < {low_snr:g}$" + "\n", low),
    )
    fig, axes = plt.subplots(
        2, len(names), figsize=(40 / 3, 7.5), sharex=True, sharey=True, squeeze=False
    )
    fig.subplots_adjust(left=0.16, right=0.98, bottom=0.115, top=0.81, wspace=0.15, hspace=0.25)
    peaks, limits = [], []
    for row, (heading, description, select) in enumerate(groups):
        bounds = axes[row, 0].get_position()
        middle = (bounds.y0 + bounds.y1) / 2
        fig.text(0.027, middle + 0.041, heading, fontsize=15, fontweight="semibold", va="top")
        fig.text(
            0.027,
            middle + 0.002,
            f"{description}n = {select.sum():,}",
            fontsize=12.5,
            color=INK_SECONDARY,
            va="top",
        )
        for ax, name in zip(axes[row], names, strict=True):
            color = MODEL_COLORS.get(name, C_MLE)
            if not select.any():
                ax.set_axis_off()
                continue
            samples = runs[name][0].predictions["alpha_posterior_samples"][:, select]
            peaks.append(
                _population_panel(
                    ax,
                    "",
                    truth[select],
                    ("", None),
                    ("VAE posterior samples", samples),
                    color,
                    alpha_range,
                    show_details=False,
                )
            )
            if row == 0:
                ax.set_title(
                    MODEL_LABELS.get(name, name), loc="center", fontsize=18, color=color, pad=11
                )
            limits.append(ax.get_xlim())
            ax.set_xlabel("")
            ax.tick_params(labelsize=11.5)
            ax.grid(axis="x", visible=False)
            outside = out_of_range_fraction(samples, alpha_range)
            ax.text(
                0.97,
                0.94,
                f"{100 * outside:.1f}% outside [{lo:g}, {hi:g}]",
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=12,
                color=INK,
            )
    ticks = np.linspace(lo, hi, 5)
    axes[0, 0].set_xticks(ticks, [f"{tick:g}" for tick in ticks])
    axes[0, 0].yaxis.set_major_locator(MaxNLocator(nbins=4))
    axes[0, 0].set(
        xlim=(min(x[0] for x in limits), max(x[1] for x in limits)),
        ylim=(0, max(1.65, 1.28 * max(peaks))),
    )
    fig.supxlabel(r"Line-flux fraction $\alpha$", x=0.57, y=0.025, fontsize=15)
    fig.supylabel("Probability density", x=0.113, y=0.462, fontsize=13, color=INK_SECONDARY)
    fig.text(
        0.027, 0.962, r"Posterior recovery of $\alpha$", fontsize=27, fontweight="bold", va="top"
    )
    dataset = DATASET_LABELS.get(context["dataset_name"], context["dataset_name"])
    fig.text(
        0.027,
        0.894,
        f"{dataset}  ·  {context['split'].capitalize()} split  ·  Seed {context['seeds'][0]}",
        fontsize=12.5,
        color=INK_SECONDARY,
        va="center",
    )
    fig.legend(
        handles=[
            Patch(facecolor=C_POPULATION, label="Intrinsic truth"),
            Line2D([], [], color=INK, linewidth=2, label="VAE posterior samples"),
            Line2D([], [], color=C_TRUTH, linestyle=DASHED, label="Uniform density"),
        ],
        loc="center right",
        bbox_to_anchor=(0.98, 0.894),
        ncols=3,
        fontsize=12,
        borderaxespad=0,
    )
    return fig


@_styled
def plot_comparison_line_fluxes(runs: dict, context: dict, max_points: int = 2500) -> Figure:
    """Comparison figure 5: joint line-flux distributions of posterior and prior samples."""
    names = _ordered(runs)
    sets = {
        name: (
            runs[name][0].predictions["sample_line_fractions"],
            runs[name][0].prior["prior_line_fractions"],
        )
        for name in names
    }
    every = np.concatenate([np.reshape(a, (-1, 2)) for pair in sets.values() for a in pair])
    lo = min(-0.1, float(np.quantile(every, 0.002)))
    hi = max(1.1, float(np.quantile(every, 0.998)))
    fig, axes = plt.subplots(
        2,
        len(names),
        figsize=(2.75 * len(names), 6.0),
        sharex=True,
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    for column, name in enumerate(names):
        color = MODEL_COLORS.get(name, C_MLE)
        for row, (fractions, label) in enumerate(
            zip(sets[name], ("posterior samples", "prior samples"), strict=True)
        ):
            ax = axes[row, column]
            flat = np.reshape(fractions, (-1, 2))
            shown = fractions[0] if fractions.ndim == 3 else flat
            keep = _subsample(shown.shape[0], max_points)
            ax.plot([0, 1], [1, 0], color=C_TRUTH, linewidth=1.0, zorder=4)
            ax.scatter(
                shown[keep, 0],
                shown[keep, 1],
                s=4,
                color=color,
                alpha=0.4,
                linewidths=0,
                rasterized=True,
                zorder=3,
            )
            ax.set(xlim=(lo, hi), ylim=(lo, hi), aspect="equal")
            total = flat.sum(axis=1)
            ax.text(
                0.96,
                0.96,
                f"conservation RMSE {np.sqrt(np.mean((total - 1) ** 2)):.4f}\nmean total {total.mean():.4f}",
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=7,
                color=INK_SECONDARY,
            )
            if row == 0:
                ax.set_title(MODEL_LABELS.get(name, name), fontsize=8.5, color=color)
            else:
                ax.set_xlabel(r"$L_1 / L_\mathrm{total}$")
            if column == 0:
                ax.set_ylabel(rf"{label}" + "\n" + r"$L_2 / L_\mathrm{total}$")
    _caption(
        fig,
        _comparison_caption(
            context,
            f"Line fluxes measured from decoded spectra (seed {context['seeds'][0]}) over the fixed theoretical total. "
            r"The line is flux conservation, $L_1 + L_2 = L_\mathrm{total}$.",
        ),
    )
    return fig


@_styled
def plot_comparison_ivar_sensitivity(
    runs: dict, context: dict, *, mle_reference: dict[str, np.ndarray] | None = None
) -> Figure:
    """Compare IVAR response to the posterior mean or to the benchmark's analytical MLE."""
    names = _ordered(runs)
    first = runs[names[0]][0]
    s = first.sensitivity
    ratios = s["smooth_ratios"]
    if mle_reference is None:
        smooth_reference = s["smooth_alpha_oracle"]
        reference_label, gain_label = "Bayesian oracle", "exact posterior"
    else:
        input_keys = ("smooth_ratios", "ensemble_sample_id", "ensemble_factors")
        if any(
            not np.array_equal(result.sensitivity[key], mle_reference[key])
            for results in runs.values()
            for result in results
            for key in input_keys
        ):
            raise ValueError("the MLE benchmark and saved runs use different sensitivity inputs")
        smooth_reference = mle_reference["smooth_alpha_mle"]
        reference_label = gain_label = "Analytical MLE"
    fig, (ax_curve, ax_gain) = plt.subplots(
        1, 2, figsize=(11.0, 4.9), gridspec_kw={"width_ratios": [1.5, 1.0]}, layout="constrained"
    )
    ax_curve.plot(
        ratios,
        smooth_reference,
        color=C_TRUTH,
        linestyle=DASHED,
        label=reference_label,
        zorder=5,
    )
    for name in names:
        color, marker = MODEL_COLORS.get(name, C_MLE), MODEL_MARKERS.get(name, "o")
        stack = np.stack([r.sensitivity["smooth_alpha_vae"] for r in runs[name]])
        if len(stack) > 1:
            ax_curve.fill_between(
                ratios, stack.min(axis=0), stack.max(axis=0), color=color, alpha=0.18, linewidth=0
            )
        ax_curve.plot(
            ratios, stack.mean(axis=0), color=color, marker=marker, markevery=5, markersize=4.5,
            markeredgecolor=SURFACE, label=MODEL_LABELS.get(name, name),
        )  # fmt: skip
    ax_curve.set(
        xscale="log",
        xlabel=r"relative IVAR, $w_1 / w_2$",
        ylabel=r"inferred $\alpha$",
        title="Fixed conflicting profile",
    )
    ax_curve.set_xticks([1 / 25, 1 / 5, 1, 5, 25], ["1:25", "1:5", "1:1", "5:1", "25:1"])
    ax_curve.minorticks_off()
    ax_curve.legend(loc="upper left", fontsize=8)

    ax_gain.axvline(1.0, color=C_TRUTH, linestyle=DASHED, linewidth=1.2)
    ax_gain.axvline(0.0, color=AXIS, linewidth=0.8)
    for position, name in enumerate(names):
        color, marker = MODEL_COLORS.get(name, C_MLE), MODEL_MARKERS.get(name, "o")
        if mle_reference is None:
            gains = [r.metrics["sensitivity/ensemble/response_gain"] for r in runs[name]]
        else:
            gains = [
                sensitivity_metrics(
                    r.sensitivity["ensemble_alpha_vae"], mle_reference["ensemble_alpha_mle"]
                )["response_gain"]
                for r in runs[name]
            ]
        ax_gain.plot(gains, [position] * len(gains), linestyle="none", marker=marker, markersize=6.5,
                     color=color, markeredgecolor=SURFACE, alpha=0.9)  # fmt: skip
        ax_gain.text(
            0.985,
            position,
            f"{np.mean(gains):.2f}",
            transform=ax_gain.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=8,
            color=INK,
        )
    ax_gain.set_yticks(range(len(names)), [MODEL_LABELS.get(name, name) for name in names])
    ax_gain.invert_yaxis()
    ax_gain.set(
        xlabel=f"response gain (1 = {gain_label}, 0 = no response)",
        title=f"{s['ensemble_alpha_oracle'].shape[0]} noisy spectra, IVAR ratio changed",
        xlim=(min(-0.1, ax_gain.get_xlim()[0]), max(1.45, ax_gain.get_xlim()[1] + 0.35)),
    )
    ax_gain.grid(axis="y", visible=False)
    note = "The flux is held fixed and only the IVAR changes. Left: mean over seeds, with the range as a band. Right: one marker per seed; the number is their mean."
    flags = first.details.get("sensitivity_inputs", {})
    if not flags.get("regional_profiles_in_training_distribution", True):
        note += "\nThis dataset has no IVAR differences between the two regions: these inputs lie outside the training distribution."
    _caption(fig, _comparison_caption(context, note))
    return fig


@_styled
def plot_training_curves(histories: dict, context: dict, oracle: dict | None = None) -> Figure:
    """Supplementary: validation metrics against epoch for every model.

    ``histories`` maps a model name to one validation history per seed, each a mapping
    from a logged key to its values over epochs. Used to judge whether training has
    converged: the same budget must be enough for every model in a comparison.
    """
    panels = (
        (
            "val/reconstruction/posterior_mean/alpha_rmse",
            r"RMSE of $\alpha$, posterior mean",
            "bayes_alpha_rmse",
            True,
        ),
        ("val/calibration/posterior_std_ratio", "posterior std / exact (median)", None, True),
        (
            "val/population/posterior/dispersion_ratio",
            "dispersion ratio, posterior samples",
            "posterior_dispersion_ratio",
            False,
        ),
        ("val/population/prior/alpha_w1", "Wasserstein-1, prior samples", "truth_alpha_w1", True),
    )
    names = [name for name in MODEL_ORDER if name in histories]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.4), sharex=True, layout="constrained")
    for ax, (key, title, reference, log_scale) in zip(axes.ravel(), panels, strict=True):
        for name in names:
            series = [
                np.asarray(history[key], dtype=float)
                for history in histories[name]
                if key in history
            ]
            if not series:
                continue
            length = min(len(values) for values in series)
            stack = np.stack([values[:length] for values in series])
            epochs = np.arange(1, length + 1)
            color = MODEL_COLORS.get(name, C_MLE)
            if len(series) > 1:
                ax.fill_between(
                    epochs,
                    stack.min(axis=0),
                    stack.max(axis=0),
                    color=color,
                    alpha=0.18,
                    linewidth=0,
                )
            ax.plot(epochs, stack.mean(axis=0), color=color, label=MODEL_LABELS.get(name, name))
        if reference is None:
            ax.axhline(1.0, color=C_TRUTH, linestyle=DASHED, linewidth=1.0, label="exact posterior")
        elif oracle is not None and reference in oracle:
            ax.axhline(
                oracle[reference],
                color=C_TRUTH,
                linestyle=DASHED,
                linewidth=1.0,
                label="analytical reference",
            )
        ax.set(title=title)
        if log_scale:
            ax.set_yscale("log")
    for ax in axes[1]:
        ax.set_xlabel("epoch")
    axes[0, 0].legend(loc="upper right", fontsize=7.5)
    dataset = DATASET_LABELS.get(context["dataset_name"], context["dataset_name"])
    seeds = ", ".join(str(seed) for seed in context["seeds"])
    _caption(
        fig,
        f"{dataset}  ·  fixed validation subset of {context['n_spectra']:,} spectra, evaluated every epoch  ·  "
        f"training seeds {seeds}\nLines are the mean over seeds, bands the range. Dashed: the analytical reference.",
    )
    return fig
