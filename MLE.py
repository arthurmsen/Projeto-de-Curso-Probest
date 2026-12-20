"""
  1. Cálculo dos estimadores MLE para as cinco variáveis de desempenho de rede
     (Global, 13 clientes e 7 servidores):
       - Throughput de Download e Upload : Gamma(k, beta)
       - RTT de Download e Upload        : Normal(mu, sigma^2)
       - Fração de Perda de Pacotes      : Binomial(n_t = 1000, p)
  2. Exportação das tabelas de estimativas e métricas de aderência em resultados_mle/;
  3. Geração dos gráficos diagnósticos (histogramas + PDF/PMF ajustada e QQ plots)
     para client13, server07 e o dataset global em graficos_mle/.
"""

import math
import os
from pathlib import Path
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import digamma, gammainc, gammaincinv, gammaln, ndtr, ndtri, polygamma, xlogy

# Configurações de caminhos e constantes do projeto
BASE_DIR = Path(__file__).resolve().parent
import Data
DATA_PATH = Data.CSV
OUTPUT_DIR = BASE_DIR / "resultados_mle"
PLOTS_DIR = Path(os.getenv("NDT_PLOTS", BASE_DIR)) / "graficos_mle"

SELECTED_CLIENT = "client13"
SELECTED_SERVER = "server07"
N_PACKETS_PER_TEST = 1000

DIAGNOSTIC_SCOPES = [
    ("client13", "client", "client13", "#2b6cb0"),
    ("server07", "server", "server07", "#dd6b20"),
    ("global", "global", "ALL", "#2f855a"),
]


# =============================================================================
# 1. CARREGAMENTO E LIMPEZA DOS DADOS
# =============================================================================

def load_clean_dataset(csv_path: Path) -> pd.DataFrame:
    """
    Carrega o dataset M-Lab NDT e substitui valores sentinela inválidos por NaN
    em cada variável de forma independente (<= 0 para throughput/RTT; < 0 para perda).
    """
    return Data.load(csv_path)


# =============================================================================
# 2. ESTIMADORES DE MÁXIMA VEROSSIMILHANÇA (MLE)
# =============================================================================

def fit_gamma_mle(y_bps: np.ndarray) -> dict[str, float]:
    """
    Calcula o MLE da distribuição Gamma(k, beta) resolvendo a equação de escore
      ln(k) - psi(k) = ln(mean(y)) - mean(ln(y))
    via método de Newton-Raphson com redução do passo para manter k positivo, e obtendo
    beta_hat = k_hat / mean(y) em forma fechada.
    """
    y_mbps = y_bps * 1e-6  # reescala numérica (k é invariante; beta_bps = beta_mbps * 1e-6)
    n = len(y_mbps)
    if n < 2 or np.any(y_mbps <= 0) or np.ptp(y_mbps) == 0:
        raise ValueError("Gamma exige amostra positiva com variação")
    mean_y = float(np.mean(y_mbps))
    mean_log_y = float(np.mean(np.log(y_mbps)))
    s = math.log(mean_y) - mean_log_y

    if not np.isfinite(s) or s <= 10 * np.finfo(float).eps:
        raise ValueError("Dispersão insuficiente para estimar o shape com precisão")
    # Aproximação inicial de Choi-Wette (precisão típica < 1,5%)
    k = (3.0 - s + math.sqrt((s - 3.0) ** 2 + 24.0 * s)) / (12.0 * s)

    # Refinamento por Newton-Raphson usando digamma e trigamma (polygamma(1, k))
    for _ in range(50):
        f_val = float(math.log(k) - digamma(k) - s)
        if abs(f_val) < 1e-13:
            break
        df_val = float(1.0 / k - polygamma(1, k))
        step = f_val / df_val
        k_new = k - step
        if k_new <= 0:
            k_new = k * 0.5
        if abs(k_new - k) <= 1e-13 * max(1.0, k):
            k = k_new
            break
        k = k_new

    if abs(math.log(k) - digamma(k) - s) > 1e-10:
        raise ArithmeticError("O escore Gamma não convergiu")
    k_mle = float(k)
    beta_mle_mbps = k_mle / mean_y
    beta_mle_bps = beta_mle_mbps * 1e-6

    ll_mbps = float(
        n * (k_mle * math.log(beta_mle_mbps) - math.lgamma(k_mle))
        + (k_mle - 1.0) * np.sum(np.log(y_mbps))
        - beta_mle_mbps * np.sum(y_mbps)
    )
    ll_bps = float(
        n * (k_mle * math.log(beta_mle_bps) - math.lgamma(k_mle))
        + (k_mle - 1.0) * np.sum(np.log(y_bps))
        - beta_mle_bps * np.sum(y_bps)
    )

    return {
        "n": int(n),
        "k_mle": k_mle,
        "beta_mle_bps": beta_mle_bps,
        "beta_mle_mbps": beta_mle_mbps,
        "media_ajustada_mbps": k_mle / beta_mle_mbps,
        "dp_ajustado_mbps": math.sqrt(k_mle) / beta_mle_mbps,
        "log_likelihood_bps": ll_bps,
        "log_likelihood_mbps": ll_mbps,
        "aic_mbps": 4.0 - 2.0 * ll_mbps,
    }


def fit_normal_mle(r_sec: np.ndarray) -> dict[str, float]:
    """
    Calcula o MLE exato em forma fechada da distribuição Normal(mu, sigma^2)
    na unidade original (segundos):
      mu_hat = mean(r),  sigma2_hat = (1/n) * sum((r - mu_hat)^2)
    """
    n = len(r_sec)
    mu_mle = float(np.mean(r_sec))
    sigma2_mle = float(np.mean((r_sec - mu_mle) ** 2))  # divisor n (MLE)
    if not sigma2_mle > 0:
        raise ValueError("Variância nula ou indefinida")
    sigma_mle = math.sqrt(sigma2_mle)

    ll = float(-0.5 * n * math.log(2.0 * math.pi * sigma2_mle) - 0.5 * n)
    prob_negativa = float(ndtr((0.0 - mu_mle) / sigma_mle))

    return {
        "n": int(n),
        "mu_mle_sec": mu_mle,
        "sigma2_mle_sec2": sigma2_mle,
        "sigma_mle_sec": sigma_mle,
        "mu_mle_ms": mu_mle * 1e3,
        "sigma_mle_ms": sigma_mle * 1e3,
        "prob_negativa_normal": prob_negativa,
        "log_likelihood": ll,
        "aic": 4.0 - 2.0 * ll,
    }


def fit_binomial_mle(loss_percent: np.ndarray, n_t: int = N_PACKETS_PER_TEST) -> dict[str, float]:
    """
    Converte a fração percentual de perda em contagens X_t em n_t = 1000 pacotes
    fixos por teste e calcula o MLE exato em forma fechada p_hat = x_tot / n_tot.
    """
    n_tests = len(loss_percent)
    x_counts = Data.loss_counts(loss_percent, n_t)

    x_tot = int(np.sum(x_counts))
    n_tot = int(n_tests * n_t)
    p_mle = x_tot / n_tot

    log_comb = gammaln(n_t + 1) - gammaln(x_counts + 1) - gammaln(n_t - x_counts + 1)
    if 0.0 < p_mle < 1.0:
        ll = float(np.sum(log_comb) + x_tot * math.log(p_mle) + (n_tot - x_tot) * math.log(1.0 - p_mle))
    else:
        ll = float(np.sum(log_comb))

    return {
        "n_testes": int(n_tests),
        "n_t": int(n_t),
        "n_tot": n_tot,
        "x_tot": x_tot,
        "p_mle": float(p_mle),
        "p_mle_percent": float(p_mle * 100.0),
        "erro_padrao_p": math.sqrt(p_mle * (1.0 - p_mle) / n_tot),
        "media_perdas_por_teste": float(n_t * p_mle),
        "dp_perdas_binomial": math.sqrt(n_t * p_mle * (1.0 - p_mle)),
        "log_likelihood": ll,
        "aic": 2.0 - 2.0 * ll,
    }


def compute_all_mle_tables(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Calcula e exporta as tabelas MLE para Global, 13 clientes e 7 servidores nas 5 variáveis."""
    clients = sorted(df["client"].dropna().unique())
    servers = sorted(df["server"].dropna().unique())

    specs = [
        ("dl", "download_throughput_bps", "download_throughput_mle.csv", fit_gamma_mle),
        ("ul", "upload_throughput_bps", "upload_throughput_mle.csv", fit_gamma_mle),
        ("rd", "rtt_download_sec", "rtt_download_mle.csv", fit_normal_mle),
        ("ru", "rtt_upload_sec", "rtt_upload_mle.csv", fit_normal_mle),
        ("pl", "packet_loss_percent", "packet_loss_mle.csv", fit_binomial_mle),
    ]

    OUTPUT_DIR.mkdir(exist_ok=True)
    tables: dict[str, pd.DataFrame] = {}

    for key, col, filename, fitter in specs:
        rows = [{"escopo": "global", "entidade": "ALL", **fitter(df[col].dropna().to_numpy())}]
        for c in clients:
            rows.append({"escopo": "client", "entidade": c, **fitter(df.loc[df["client"] == c, col].dropna().to_numpy())})
        for s in servers:
            rows.append({"escopo": "server", "entidade": s, **fitter(df.loc[df["server"] == s, col].dropna().to_numpy())})

        res = pd.DataFrame(rows)
        res.to_csv(OUTPUT_DIR / filename, index=False)
        tables[key] = res

    return tables


# =============================================================================
# 3. DISTRIBUIÇÕES EXATAS E DIAGNÓSTICO DE AJUSTE (PDF/PMF + QQ PLOTS)
# =============================================================================

class _ExactGamma:
    def __init__(self, k: float, beta: float) -> None:
        self.k = k
        self.beta = beta
        self._const = k * math.log(beta) - math.lgamma(k)

    def pdf(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        positive = np.maximum(x, 0)
        density = np.exp(self._const + xlogy(self.k - 1, positive) - self.beta * positive)
        return np.where(x < 0, 0., density)

    def cdf(self, x: np.ndarray) -> np.ndarray:
        return gammainc(self.k, np.maximum(x, 0.0) * self.beta)

    def ppf(self, p: np.ndarray) -> np.ndarray:
        return gammaincinv(self.k, p) / self.beta

    def std(self) -> float:
        return math.sqrt(self.k) / self.beta


class _ExactNormal:
    def __init__(self, mu: float, sigma: float) -> None:
        self.mu = mu
        self.sigma = sigma

    def pdf(self, x: np.ndarray) -> np.ndarray:
        z = (x - self.mu) / self.sigma
        return np.exp(-0.5 * z * z) / (self.sigma * math.sqrt(2.0 * math.pi))

    def cdf(self, x: np.ndarray) -> np.ndarray:
        return ndtr((x - self.mu) / self.sigma)

    def ppf(self, p: np.ndarray) -> np.ndarray:
        return self.mu + self.sigma * ndtri(p)

    def std(self) -> float:
        return self.sigma


class _ExactBinomial:
    def __init__(self, n: int, p: float) -> None:
        self.n = n
        self.p = p
        if p in (0, 1):
            self._pmf_all = np.zeros(n + 1)
            self._pmf_all[int(n*p)] = 1
            self._cdf_all = self._pmf_all.cumsum()
            return
        ks = np.arange(0, n + 1, dtype=float)
        log_pmf = (
            gammaln(n + 1.0)
            - gammaln(ks + 1.0)
            - gammaln(n - ks + 1.0)
            + ks * math.log(p)
            + (n - ks) * math.log(1.0 - p)
        )
        self._pmf_all = np.exp(log_pmf)
        self._cdf_all = np.minimum(1.0, np.cumsum(self._pmf_all))

    def pmf(self, k_arr: np.ndarray) -> np.ndarray:
        ki = np.asarray(k_arr, dtype=int)
        valid = (ki >= 0) & (ki <= self.n) & (ki == np.asarray(k_arr))
        out = np.zeros(len(ki), dtype=float)
        out[valid] = self._pmf_all[ki[valid]]
        return out

    def cdf(self, k_arr: np.ndarray) -> np.ndarray:
        ki = np.floor(np.asarray(k_arr, dtype=float)).astype(int)
        out = np.zeros(len(ki), dtype=float)
        out[ki >= self.n] = 1.0
        mid = (ki >= 0) & (ki < self.n)
        out[mid] = self._cdf_all[ki[mid]]
        return out

    def ppf(self, p: np.ndarray | float) -> np.ndarray | float:
        p_arr = np.atleast_1d(np.asarray(p, dtype=float))
        idx = np.clip(np.searchsorted(self._cdf_all, p_arr, side="left"), 0, self.n)
        if np.ndim(p) == 0:
            return float(idx[0])
        return idx.astype(float)

    def std(self) -> float:
        return math.sqrt(self.n * self.p * (1.0 - self.p))


def _ks_continuous(emp_sorted: np.ndarray, cdf_vals: np.ndarray) -> float:
    n = len(emp_sorted)
    ecdf_hi = np.arange(1, n + 1) / n
    ecdf_lo = np.arange(0, n) / n
    return float(np.max(np.maximum(np.abs(ecdf_hi - cdf_vals), np.abs(cdf_vals - ecdf_lo))))


def _prepare_diagnostic_items(sub_df: pd.DataFrame, entity: str, mle_tables: dict[str, pd.DataFrame]) -> list[dict]:
    dl = mle_tables["dl"][mle_tables["dl"]["entidade"] == entity].iloc[0]
    ul = mle_tables["ul"][mle_tables["ul"]["entidade"] == entity].iloc[0]
    rd = mle_tables["rd"][mle_tables["rd"]["entidade"] == entity].iloc[0]
    ru = mle_tables["ru"][mle_tables["ru"]["entidade"] == entity].iloc[0]
    pl = mle_tables["pl"][mle_tables["pl"]["entidade"] == entity].iloc[0]

    items = []

    for col, title, row in [
        ("download_throughput_bps", "Throughput de Download (Mbps)", dl),
        ("upload_throughput_bps", "Throughput de Upload (Mbps)", ul),
    ]:
        vals = sub_df[col].dropna().to_numpy() * 1e-6
        k_hat, beta_mbps = float(row["k_mle"]), float(row["beta_mle_mbps"])
        dist = _ExactGamma(k_hat, beta_mbps)
        emp_q = np.sort(vals)
        probs = (np.arange(1, len(vals) + 1) - 0.5) / len(vals)
        theo_q = dist.ppf(probs)
        items.append({
            "col": col,
            "title": title,
            "model_label": f"Gamma(k={k_hat:.2f}, β={beta_mbps:.4f})",
            "kind": "continuous",
            "vals": vals,
            "dist": dist,
            "emp_q": emp_q,
            "theo_q": theo_q,
            "ks_stat": _ks_continuous(emp_q, dist.cdf(emp_q)),
            "r2_qq": float(np.corrcoef(theo_q, emp_q)[0, 1] ** 2),
            "dp_emp": float(np.std(vals, ddof=1)),
            "dp_model": dist.std(),
        })

    for col, title, row in [
        ("rtt_download_sec", "RTT de Download (ms)", rd),
        ("rtt_upload_sec", "RTT de Upload (ms)", ru),
    ]:
        vals = sub_df[col].dropna().to_numpy() * 1e3
        mu_ms, sigma_ms = float(row["mu_mle_ms"]), float(row["sigma_mle_ms"])
        dist = _ExactNormal(mu_ms, sigma_ms)
        emp_q = np.sort(vals)
        probs = (np.arange(1, len(vals) + 1) - 0.5) / len(vals)
        theo_q = dist.ppf(probs)
        items.append({
            "col": col,
            "title": title,
            "model_label": f"Normal(μ={mu_ms:.2f} ms, σ={sigma_ms:.2f} ms)",
            "kind": "continuous",
            "vals": vals,
            "dist": dist,
            "emp_q": emp_q,
            "theo_q": theo_q,
            "ks_stat": _ks_continuous(emp_q, dist.cdf(emp_q)),
            "r2_qq": float(np.corrcoef(theo_q, emp_q)[0, 1] ** 2),
            "dp_emp": float(np.std(vals, ddof=1)),
            "dp_model": dist.std(),
        })

    n_t, p_hat = int(pl["n_t"]), float(pl["p_mle"])
    raw_loss = sub_df["packet_loss_percent"].dropna().to_numpy()
    x_counts = Data.loss_counts(raw_loss, n_t)
    dist = _ExactBinomial(n_t, p_hat)
    emp_q = np.sort(x_counts)
    probs = (np.arange(1, len(x_counts) + 1) - 0.5) / len(x_counts)
    theo_q = dist.ppf(probs)
    # Comparar as duas CDFs no mesmo lado de cada salto do suporte.
    grid = np.arange(n_t + 1)
    empirical = np.bincount(x_counts, minlength=n_t + 1).cumsum() / len(x_counts)
    ks_stat = float(np.max(np.abs(empirical - dist.cdf(grid))))
    r2_qq = float(np.corrcoef(theo_q, emp_q)[0, 1] ** 2) if np.std(theo_q) > 0 else np.nan
    items.append({
        "col": "packet_loss_percent",
        "title": f"Perda de Pacotes (contagem em {n_t})",
        "model_label": f"Binomial({n_t}, p={p_hat:.4f})",
        "kind": "discrete",
        "vals": x_counts,
        "dist": dist,
        "emp_q": emp_q,
        "theo_q": theo_q,
        "ks_stat": ks_stat,
        "r2_qq": r2_qq,
        "dp_emp": float(np.std(x_counts, ddof=1)),
        "dp_model": dist.std(),
    })

    return items


def _plot_hist_pdf_figure(items: list[dict], scope_label: str, color: str, save_path: Path) -> None:
    custom_ranges: dict[tuple[str, str], tuple[float, float]] = {
        ("client13", "download_throughput_bps"): (540.0, 650.0),
        ("client13", "upload_throughput_bps"): (230.0, 345.0),
        ("client13", "rtt_download_sec"): (0.0, 26.0),
        ("client13", "rtt_upload_sec"): (0.0, 28.0),
        ("server07", "rtt_download_sec"): (0.0, 260.0),
        ("server07", "rtt_upload_sec"): (0.0, 32.0),
    }
    entity_key = "client13" if "client13" in scope_label else ("server07" if "server07" in scope_label else "global")
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.2))
    axes_flat = axes.flatten()

    for idx, item in enumerate(items):
        ax = axes_flat[idx]
        vals = item["vals"]
        dist = item["dist"]

        if item["kind"] == "continuous":
            bounds = custom_ranges.get((entity_key, item["col"]))
            if bounds is not None:
                lo, hi = bounds
                vis = vals[(vals >= lo) & (vals <= hi)]
                outside = vals[(vals < lo) | (vals > hi)]
            else:
                lo = 0.0 if "rtt" in item["col"] else max(1e-6, float(np.min(vals)))
                hi = float(np.max(vals))
                vis = vals
                outside = np.array([], dtype=float)

            bins = np.linspace(lo, hi, 38)
            bin_width = float(bins[1] - bins[0])
            weights = np.full(len(vis), 1.0 / (len(vals) * bin_width))
            ax.hist(vis, bins=bins, weights=weights, color=color, alpha=0.45, edgecolor="white", label="Dados reais")

            x_grid = np.linspace(lo if "rtt" in item["col"] else max(1e-6, lo), hi, 600)
            ax.plot(x_grid, dist.pdf(x_grid), color="#c53030", linewidth=2.2, label=item["model_label"])
            ax.set_xlim(lo, hi)
            ax.set_ylabel("Densidade", fontsize=9.5)

            if len(outside) > 0:
                out_sorted = np.sort(outside)
                if len(out_sorted) <= 4:
                    vals_txt = ", ".join(f"{v:.1f}" for v in out_sorted)
                    note = f"Fora do eixo: {len(out_sorted)} outlier(s)\n({vals_txt})"
                else:
                    note = f"Fora do eixo: {len(out_sorted)} outliers\n(faixa: {out_sorted[0]:.1f} a {out_sorted[-1]:.1f})"
                is_left = entity_key == "client13" and idx < 2
                ax.text(
                    0.03 if is_left else 0.97,
                    0.74,
                    note,
                    transform=ax.transAxes,
                    ha="left" if is_left else "right",
                    va="top",
                    fontsize=7.9,
                    color="#333333",
                    bbox={"boxstyle": "round,pad=0.3", "facecolor": "#fffdf5", "alpha": 0.92, "edgecolor": "#d6c89c"},
                )
        else:
            k_max = int(max(np.max(vals), dist.ppf(0.999)))
            bins = np.arange(-0.5, k_max + 1.5, 1)
            ax.hist(vals, bins=bins, density=True, color=color, alpha=0.45, edgecolor="white", label="Dados reais")
            k_grid = np.arange(0, k_max + 1)
            ax.plot(
                k_grid,
                dist.pmf(k_grid),
                color="#c53030",
                linewidth=2.0,
                marker="o",
                markersize=2.5,
                markevery=max(1, len(k_grid) // 40),
                label=item["model_label"],
            )
            ax.set_ylabel("Probabilidade / Densidade", fontsize=9.5)

        ax.set_title(item["title"], fontsize=11, fontweight="bold")
        ax.set_xlabel(item["title"], fontsize=9.5)
        if entity_key == "client13" and idx < 2:
            legend_loc = "upper left"
        elif entity_key in ("server07", "global") and idx == 0:
            legend_loc = "upper center"
        else:
            legend_loc = "upper right"
        ax.legend(fontsize=8.2, frameon=True, loc=legend_loc)
        ax.grid(axis="y", alpha=0.25)

    axes_flat[-1].axis("off")
    fig.suptitle(
        f"Avaliação do Ajuste MLE — Histograma Real vs. PDF/PMF Ajustada ({scope_label})",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    fig.subplots_adjust(left=0.06, right=0.98, top=0.90, bottom=0.08, wspace=0.25, hspace=0.34)
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_qq_figure(items: list[dict], scope_label: str, color: str, save_path: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.2))
    axes_flat = axes.flatten()

    for idx, item in enumerate(items):
        ax = axes_flat[idx]
        theo_q, emp_q = item["theo_q"], item["emp_q"]
        ax.scatter(theo_q, emp_q, color=color, alpha=0.55, s=14, edgecolors="none", label="Quantis observados")
        low = min(float(np.min(theo_q)), float(np.min(emp_q)))
        high = max(float(np.max(theo_q)), float(np.max(emp_q)))
        ax.plot([low, high], [low, high], color="#c53030", linestyle="--", linewidth=1.7, label="Referência y = x")

        r2_str = f"{item['r2_qq']:.4f}" if not np.isnan(item["r2_qq"]) else "N/A"
        ax.set_title(f"{item['title']}\n[{item['model_label']}]", fontsize=10, fontweight="bold")
        ax.set_xlabel("Quantis Teóricos (MLE)", fontsize=9)
        ax.set_ylabel("Quantis Empíricos (Dados Reais)", fontsize=9)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, loc="upper left", frameon=True)
        ax.text(
            0.97,
            0.05,
            f"KS = {item['ks_stat']:.4f}\nR² (QQ) = {r2_str}",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=8.3,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.88, "edgecolor": "#cccccc"},
        )

    axes_flat[-1].axis("off")
    fig.suptitle(f"Avaliação do Ajuste MLE — QQ Plots ({scope_label})", fontsize=14, fontweight="bold", y=0.98)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.89, bottom=0.08, wspace=0.26, hspace=0.38)
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def run_diagnostics_and_plots(df: pd.DataFrame, mle_tables: dict[str, pd.DataFrame], generate_plots: bool = True) -> pd.DataFrame:
    plt.rcParams.update({
        "axes.facecolor": "white",
        "axes.edgecolor": "#cccccc",
        "axes.grid": True,
        "grid.color": "#dddddd",
        "grid.alpha": 0.6,
        "font.sans-serif": ["DejaVu Sans"],
    })
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    diag_rows = []
    for slug, scope_type, entity, color in DIAGNOSTIC_SCOPES:
        sub_df = df if scope_type == "global" else df[df[scope_type] == entity]
        label = "Dataset Global (ALL)" if scope_type == "global" else f"{entity} (n = {len(sub_df)})"
        items = _prepare_diagnostic_items(sub_df, entity, mle_tables)

        if generate_plots:
            _plot_hist_pdf_figure(items, label, color, PLOTS_DIR / f"mle_hist_pdf_{slug}.png")
            _plot_qq_figure(items, label, color, PLOTS_DIR / f"mle_qqplot_{slug}.png")

        for item in items:
            diag_rows.append({
                "entidade": entity,
                "variavel": item["col"],
                "modelo": item["model_label"],
                "n": int(len(item["vals"])),
                "ks_stat": item["ks_stat"],
                "r2_qq": item["r2_qq"],
                "dp_empirico": item["dp_emp"],
                "dp_modelo": item["dp_model"],
                "razao_dp_emp_modelo": item["dp_emp"] / item["dp_model"] if item["dp_model"] > 0 else np.nan,
            })

    diag_df = pd.DataFrame(diag_rows)
    diag_df.to_csv(OUTPUT_DIR / "diagnostico_ajuste_mle.csv", index=False)
    return diag_df


# =============================================================================
# 4. EXECUÇÃO PRINCIPAL
# =============================================================================

def main() -> None:
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 190)

    df = load_clean_dataset(DATA_PATH)
    mle_tables = compute_all_mle_tables(df)

    titles = [
        ("dl", "THROUGHPUT DE DOWNLOAD — Gamma(k, beta)"),
        ("ul", "THROUGHPUT DE UPLOAD — Gamma(k, beta)"),
        ("rd", "RTT DE DOWNLOAD — Normal(mu, sigma^2)"),
        ("ru", "RTT DE UPLOAD — Normal(mu, sigma^2)"),
        ("pl", f"FRAÇÃO DE PERDA DE PACOTES — Binomial(n_t={N_PACKETS_PER_TEST}, p)"),
    ]

    for key, title in titles:
        res = mle_tables[key]
        print("=" * 115)
        print(f"MLE — {title}")
        print("=" * 115)
        print(res[res["entidade"].isin(["ALL", SELECTED_CLIENT, SELECTED_SERVER])].to_string(index=False))

    skip_plots = "--skip-plots" in sys.argv
    diag_df = run_diagnostics_and_plots(df, mle_tables, generate_plots=not skip_plots)

    print("\n" + "=" * 115)
    print("DIAGNÓSTICO QUANTITATIVO DE AJUSTE MLE (client13, server07 e Global)")
    print("=" * 115)
    print(diag_df.to_string(index=False))
    print(f"\nCSVs salvos em: {OUTPUT_DIR}")
    if not skip_plots:
        print(f"Gráficos salvos em: {PLOTS_DIR}")


if __name__ == "__main__":
    main()
