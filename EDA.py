"""
Calcula as estatísticas descritivas (contagem, média, mediana, variância,
desvio padrão e quantis selecionados) para todas as variáveis de desempenho
de rede do dataset M-Lab NDT, agregadas globalmente, por cliente e por servidor.
"""

import os
from pathlib import Path
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Configurações de caminhos
BASE_DIR = Path(__file__).resolve().parent
import Data
DATA_PATH = Data.CSV
OUTPUT_DIR = BASE_DIR / "resultados_eda"
PLOTS_DIR = Path(os.getenv("NDT_PLOTS", BASE_DIR)) / "graficos_eda"

# Entidades selecionadas para análise gráfica e modelagem (Item 3.1)
SELECTED_CLIENT = "client13"
SELECTED_SERVER = "server07"

# Variáveis de interesse e seus rótulos/unidades conforme especificação do projeto
VARIABLES = {
    "download_throughput_bps": "Throughput de Download (bps)",
    "upload_throughput_bps": "Throughput de Upload (bps)",
    "rtt_download_sec": "RTT de Download (s)",
    "rtt_upload_sec": "RTT de Upload (s)",
    "packet_loss_percent": "Fração de Perda de Pacotes (%)",
}

# Par de variáveis relevante selecionado para todos os gráficos exploratórios
# (histogramas, boxplots e scatter plot) de client13 e server07
PLOT_SPECS = [
    ("download_throughput_bps", "Throughput de Download (Mbps)", 1e-6),
    ("rtt_download_sec", "RTT de Download (ms)", 1e3),
]

# Quantis selecionados (justificados na seção EDA do Overleaf)
QUANTILES = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]


def load_and_clean_data(csv_path: Path) -> tuple[pd.DataFrame, dict[str, int]]:
    """
    Carrega o dataset NDT e substitui valores sentinela negativos (< 0) por NaN
    em cada coluna numérica de forma independente, preservando medições válidas
    das demais variáveis na mesma linha.
    """
    df = pd.read_csv(csv_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

    invalid_counts: dict[str, int] = {}
    for col in VARIABLES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        invalid_mask = df[col] < 0
        invalid_counts[col] = int(invalid_mask.sum())
        df.loc[invalid_mask, col] = np.nan

    return df, invalid_counts


def compute_series_stats(series: pd.Series) -> dict[str, float]:
    """Calcula estatísticas descritivas e quantis para uma série numérica válida."""
    clean = series.dropna()
    stats: dict[str, float] = {
        "n": int(clean.count()),
        "media": float(clean.mean()),
        "mediana": float(clean.median()),
        "variancia": float(clean.var(ddof=1)),
        "desvio_padrao": float(clean.std(ddof=1)),
    }
    quantiles = clean.quantile(QUANTILES)
    for q in QUANTILES:
        col_name = f"q{int(round(q * 100)):02d}"
        stats[col_name] = float(quantiles.loc[q])
    return stats


def compute_global_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Calcula estatísticas descritivas globais para todas as variáveis."""
    rows = []
    for var_name in VARIABLES:
        row = {"variavel": var_name}
        row.update(compute_series_stats(df[var_name]))
        rows.append(row)
    return pd.DataFrame(rows)


def compute_grouped_stats(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """
    Calcula estatísticas descritivas para cada variável de interesse agrupada
    por `group_col` ('client' ou 'server').
    """
    rows = []
    groups = sorted(df[group_col].dropna().unique())
    for var_name in VARIABLES:
        for grp in groups:
            subset = df.loc[df[group_col] == grp, var_name]
            row = {"variavel": var_name, group_col: grp}
            row.update(compute_series_stats(subset))
            rows.append(row)
    return pd.DataFrame(rows)


def format_table_for_display(df_var: pd.DataFrame, var_name: str, group_col: str | None) -> pd.DataFrame:
    """Formata uma tabela de uma única variável para visualização amigável no terminal."""
    display = df_var.copy()
    if group_col:
        display = display.drop(columns=["variavel"]).set_index(group_col)
    else:
        display = display.set_index("variavel")

    # Remove q50 da exibição no terminal para evitar redundância com 'mediana'
    if "q50" in display.columns:
        display = display.drop(columns=["q50"])

    if "throughput" in var_name:
        # Converte para Mbps na exibição de console (mantendo bps nos CSVs exportados)
        linear_cols = ["media", "mediana", "desvio_padrao", "q05", "q10", "q25", "q75", "q90", "q95", "q99"]
        for c in linear_cols:
            display[c] = display[c] / 1e6
        display["variancia"] = display["variancia"] / 1e12
        display = display.rename(columns={
            "media": "media (Mbps)",
            "mediana": "mediana (Mbps)",
            "variancia": "var (Mbps²)",
            "desvio_padrao": "dp (Mbps)",
        })
        return display.round(2)

    if "rtt" in var_name:
        return display.round(6)

    return display.round(4)


def _add_kde_line(ax: plt.Axes, values: np.ndarray, bin_edges: np.ndarray, color: str) -> None:
    """Sobrepõe curva KDE gaussiana (regra de Silverman) em numpy puro escalada para frequência."""
    n = len(values)
    std = float(np.std(values, ddof=1)) if n > 1 else 0.0
    if n < 3 or std == 0.0:
        return
    iqr = float(np.subtract(*np.percentile(values, [75, 25])))
    sigma = min(std, iqr / 1.34) if iqr > 0 else std
    bw = 0.9 * sigma * (n ** (-0.2))
    if bw <= 0:
        bw = 1.06 * std * (n ** (-0.2))
    grid = np.linspace(float(values.min()), float(values.max()), 300)
    # Avaliação vetorizada em blocos para manter baixo uso de memória
    dens = np.zeros_like(grid)
    chunk = 500
    inv_norm = 1.0 / (n * bw * np.sqrt(2.0 * np.pi))
    for i in range(0, n, chunk):
        diff = (grid[:, None] - values[None, i : i + chunk]) / bw
        dens += np.sum(np.exp(-0.5 * diff * diff), axis=1)
    dens *= inv_norm
    bin_width = float(bin_edges[1] - bin_edges[0])
    ax.plot(grid, dens * n * bin_width, color=color, linewidth=1.8)


def plot_histograms(sub_df: pd.DataFrame, entity_name: str, color: str, save_path: Path) -> None:
    """
    Gera histogramas (1x2) com curva KDE e linhas de média/mediana para o par de
    variáveis selecionado (Throughput de Download e RTT de Download), usando escalas
    diretamente legíveis (sem painéis de zoom sobrepostos). Quando existem raros
    outliers extremos que comprimiriam o eixo horizontal, restringe o recorte visual
    à faixa principal dos dados e informa explicitamente os outliers fora do eixo,
    mantendo média e mediana calculadas sobre 100% da amostra.
    """
    # Recortes visuais legíveis para evitar compressão por 2–4 outliers extremos
    custom_ranges: dict[tuple[str, str], tuple[float, float]] = {
        ("client13", "download_throughput_bps"): (574.0, 602.0),
        ("client13", "rtt_download_sec"): (6.5, 24.5),
        ("server07", "rtt_download_sec"): (0.0, 260.0),
    }

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))

    for idx, (col, label, scale) in enumerate(PLOT_SPECS):
        ax = axes[idx]
        vals = (sub_df[col].dropna() * scale).to_numpy()
        mean_val = float(np.mean(vals))
        med_val = float(np.median(vals))

        bounds = custom_ranges.get((entity_name, col))
        if bounds is not None:
            lo, hi = bounds
            vis = vals[(vals >= lo) & (vals <= hi)]
            outside = vals[(vals < lo) | (vals > hi)]
        else:
            lo, hi = float(vals.min()), float(vals.max())
            vis = vals
            outside = np.array([], dtype=float)

        bins = np.linspace(lo, hi, 34)
        _, bin_edges, _ = ax.hist(vis, bins=bins, color=color, alpha=0.58, edgecolor="white")
        _add_kde_line(ax, vis, bin_edges, color)

        ax.axvline(mean_val, color="#d62728", linestyle="--", linewidth=1.7, label=f"Média (total): {mean_val:.2f}")
        ax.axvline(med_val, color="#111111", linestyle="-", linewidth=1.7, label=f"Mediana (total): {med_val:.2f}")
        ax.set_xlim(lo, hi)
        ax.set_title(label, fontsize=11.5, fontweight="bold")
        ax.set_xlabel(label, fontsize=10)
        ax.set_ylabel("Frequência", fontsize=10)

        if entity_name == SELECTED_CLIENT and idx == 0:
            legend_loc = "upper left"
        elif entity_name == SELECTED_SERVER and idx == 0:
            legend_loc = "upper center"
        else:
            legend_loc = "upper right"
        ax.legend(fontsize=8.8, frameon=True, loc=legend_loc)
        ax.grid(axis="y", alpha=0.25)

        if len(outside) > 0:
            out_sorted = np.sort(outside)
            if len(out_sorted) <= 4:
                vals_txt = ", ".join(f"{v:.1f}" for v in out_sorted)
                note = f"Fora da escala visual: {len(out_sorted)} outlier(s)\n({vals_txt})"
            else:
                note = (
                    f"Fora da escala visual: {len(out_sorted)} outliers\n"
                    f"(faixa: {out_sorted[0]:.1f} a {out_sorted[-1]:.1f})"
                )
            note_x, note_ha = (0.03, "left") if (entity_name == SELECTED_CLIENT and idx == 0) else (0.97, "right")
            note_y = 0.74 if (entity_name == SELECTED_CLIENT and idx == 0) else 0.74
            ax.text(
                note_x,
                note_y,
                note,
                transform=ax.transAxes,
                ha=note_ha,
                va="top",
                fontsize=8.3,
                color="#333333",
                bbox={"boxstyle": "round,pad=0.32", "facecolor": "#fffdf5", "alpha": 0.92, "edgecolor": "#d6c89c"},
            )

    fig.suptitle(
        f"Histogramas do Par Selecionado (Throughput × RTT de Download) — {entity_name} (n = {len(sub_df)})",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    fig.subplots_adjust(left=0.07, right=0.98, top=0.86, bottom=0.14, wspace=0.24)
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_boxplots(sub_df: pd.DataFrame, entity_name: str, color: str, save_path: Path) -> None:
    """
    Gera boxplots (1x2) para o par de variáveis selecionado (Throughput de Download
    e RTT de Download), anotando mediana, IQR e contagem de outliers de Tukey (1,5 × IQR).
    """
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 5.1))

    for idx, (col, label, scale) in enumerate(PLOT_SPECS):
        ax = axes[idx]
        vals = (sub_df[col].dropna() * scale).to_numpy()
        q25, med, q75 = np.quantile(vals, [0.25, 0.50, 0.75])
        iqr = float(q75 - q25)
        low_fence = q25 - 1.5 * iqr
        high_fence = q75 + 1.5 * iqr
        n_out = int(((vals < low_fence) | (vals > high_fence)).sum())

        bp = ax.boxplot(
            vals,
            widths=0.38,
            patch_artist=True,
            flierprops={"marker": "o", "markersize": 4.0, "alpha": 0.45, "markerfacecolor": "#444444", "markeredgecolor": "none"},
            medianprops={"color": "#111111", "linewidth": 1.8},
            boxprops={"facecolor": color, "alpha": 0.78, "edgecolor": "#333333", "linewidth": 1.2},
            whiskerprops={"color": "#333333", "linewidth": 1.2},
            capprops={"color": "#333333", "linewidth": 1.2},
        )
        _ = bp
        ax.set_title(label, fontsize=11, fontweight="bold", pad=10)
        ax.set_ylabel(label, fontsize=10)
        ax.set_xticks([])
        ax.grid(axis="y", alpha=0.25)
        ax.set_xlabel(f"Mediana: {med:.2f}  |  IQR: {iqr:.2f}\nOutliers (Tukey): {n_out} ({100*n_out/len(vals):.1f}%)", fontsize=9.2)

    fig.suptitle(
        f"Boxplots do Par Selecionado (Throughput × RTT de Download) — {entity_name} (n = {len(sub_df)})",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    fig.subplots_adjust(left=0.09, right=0.97, top=0.86, bottom=0.14, wspace=0.28)
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_scatter_pair(df: pd.DataFrame, client_name: str, server_name: str, save_path: Path) -> dict[str, dict[str, float]]:
    """
    Gera scatter plots lado a lado para o par relevante selecionado:
    RTT de Download (ms) × Throughput de Download (Mbps), com anotações de
    correlação de Pearson (r) e Spearman (rho).
    """
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.2))
    corrs: dict[str, dict[str, float]] = {}

    panels = [
        (axes[0], df[df["client"] == client_name], client_name, "Cliente selecionado", "#2b6cb0"),
        (axes[1], df[df["server"] == server_name], server_name, "Servidor selecionado", "#dd6b20"),
    ]

    for ax, sub, name, role, color in panels:
        valid = sub[["rtt_download_sec", "download_throughput_bps"]].dropna()
        x = valid["rtt_download_sec"] * 1e3  # ms
        y = valid["download_throughput_bps"] * 1e-6  # Mbps

        r_pearson = float(x.corr(y, method="pearson"))
        r_spearman = float(x.rank().corr(y.rank(), method="pearson"))
        corrs[name] = {"n": int(len(valid)), "pearson_r": r_pearson, "spearman_rho": r_spearman}

        ax.scatter(x, y, color=color, alpha=0.55, s=24, edgecolors="none")
        ax.set_title(f"{role}: {name} (n = {len(valid)})", fontsize=11.5, fontweight="bold")
        ax.set_xlabel("RTT de Download (ms)", fontsize=10)
        ax.set_ylabel("Throughput de Download (Mbps)", fontsize=10)
        ax.grid(alpha=0.25)

        text_box = f"Pearson r = {r_pearson:.3f}\nSpearman ρ = {r_spearman:.3f}"
        ax.text(
            0.97,
            0.96,
            text_box,
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=9.5,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.88, "edgecolor": "#cccccc"},
        )

    fig.suptitle(
        "Scatter Plot do Par Selecionado — RTT de Download (ms) × Throughput de Download (Mbps)",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    fig.subplots_adjust(left=0.07, right=0.98, top=0.87, bottom=0.13, wspace=0.22)
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return corrs


def plot_supplement(frame, entity):
    fig, axes = plt.subplots(2, 3, figsize=(13, 6), constrained_layout=True)
    for i, (key, scale, label) in enumerate([
        ("upload_throughput_bps", 1e-6, "Upload (Mbps)"),
        ("rtt_upload_sec", 1000, "RTT upload (ms)"),
        ("packet_loss_percent", 1, "Perda (%)"),
    ]):
        values = frame[key].dropna() * scale
        axes[0, i].hist(values, bins=35)
        axes[0, i].set_title(f"{label}, n={len(values)}")
        axes[1, i].boxplot(values, orientation="horizontal")
        axes[1, i].set_yticks([])
    axes[0, 0].set_ylabel("Frequência")
    fig.suptitle(entity)
    fig.savefig(PLOTS_DIR / f"{entity}_complemento.png", dpi=180)
    plt.close(fig)


def generate_eda_plots(df: pd.DataFrame) -> None:
    """Gera todos os gráficos exploratórios do Item 3.1 para o par selecionado em client13 e server07."""
    plt.rcParams.update({
        "axes.facecolor": "white",
        "axes.edgecolor": "#cccccc",
        "axes.grid": True,
        "grid.color": "#dddddd",
        "grid.alpha": 0.6,
        "font.sans-serif": ["DejaVu Sans"],
    })
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    df_client = df[df["client"] == SELECTED_CLIENT]
    df_server = df[df["server"] == SELECTED_SERVER]

    plot_supplement(df_client, SELECTED_CLIENT)
    plot_supplement(df_server, SELECTED_SERVER)
    plot_histograms(df_client, SELECTED_CLIENT, "#2b6cb0", PLOTS_DIR / f"{SELECTED_CLIENT}_histogramas.png")
    plot_histograms(df_server, SELECTED_SERVER, "#dd6b20", PLOTS_DIR / f"{SELECTED_SERVER}_histogramas.png")
    plot_boxplots(df_client, SELECTED_CLIENT, "#4299e1", PLOTS_DIR / f"{SELECTED_CLIENT}_boxplots.png")
    plot_boxplots(df_server, SELECTED_SERVER, "#ed8936", PLOTS_DIR / f"{SELECTED_SERVER}_boxplots.png")
    corrs = plot_scatter_pair(
        df,
        SELECTED_CLIENT,
        SELECTED_SERVER,
        PLOTS_DIR / f"scatter_rtt_vs_throughput_{SELECTED_CLIENT}_{SELECTED_SERVER}.png",
    )

    print("\n" + "=" * 100)
    print(f"DIAGNÓSTICO GRÁFICO — {SELECTED_CLIENT} e {SELECTED_SERVER}")
    print("=" * 100)
    for name, sub in [(SELECTED_CLIENT, df_client), (SELECTED_SERVER, df_server)]:
        print(f"\n[{name}] Assimetria, curtose e outliers de Tukey (1,5 × IQR):")
        for col, label, scale in PLOT_SPECS:
            vals = sub[col].dropna() * scale
            q25, q75 = vals.quantile([0.25, 0.75])
            iqr = q75 - q25
            n_out = int(((vals < q25 - 1.5 * iqr) | (vals > q75 + 1.5 * iqr)).sum())
            print(
                f"  - {label:32s} | skew={vals.skew():6.2f} | kurt={vals.kurt():7.2f} "
                f"| IQR={iqr:8.2f} | outliers={n_out:4d} ({100*n_out/len(vals):5.1f}%)"
            )
        cinfo = corrs[name]
        print(
            f"  - Scatter (RTT Download × Throughput Download): "
            f"Pearson r = {cinfo['pearson_r']:.4f}, Spearman ρ = {cinfo['spearman_rho']:.4f} (n={cinfo['n']})"
        )

    print(f"\nGráficos salvos em: {PLOTS_DIR}")
    for p in sorted(PLOTS_DIR.glob("*.png")):
        print(f"  - {p.name}")


def evaluate_candidate_models(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compara modelos paramétricos candidatos (Normal, Gamma, Log-Normal e Weibull)
    por AIC e estatística de Kolmogorov-Smirnov (KS) nas 4 variáveis contínuas,
    além de avaliar a massa de probabilidade negativa sob a Normal e a razão de
    sobredispersão da Binomial (n_t = 1000) em packet_loss_percent, abrangendo
    o dataset global, todos os 13 clientes e todos os 7 servidores.
    """
    from scipy import stats

    continuous_specs = [
        ("download_throughput_bps", 1e-6),
        ("upload_throughput_bps", 1e-6),
        ("rtt_download_sec", 1.0),
        ("rtt_upload_sec", 1.0),
    ]
    dists = [
        ("Normal", stats.norm, {}),
        ("Gamma", stats.gamma, {"floc": 0}),
        ("LogNormal", stats.lognorm, {"floc": 0}),
        ("Weibull", stats.weibull_min, {"floc": 0}),
    ]

    scopes: list[tuple[str, str, pd.DataFrame]] = [("global", "ALL", df)]
    for c in sorted(df["client"].dropna().unique()):
        scopes.append(("client", c, df[df["client"] == c]))
    for s in sorted(df["server"].dropna().unique()):
        scopes.append(("server", s, df[df["server"] == s]))

    rows = []
    for scope_type, entity, sub in scopes:
        for col, scale in continuous_specs:
            x = sub[col].dropna().to_numpy() * scale
            p_neg_norm = float(stats.norm.cdf(0.0, loc=np.mean(x), scale=np.std(x, ddof=0)))
            aics: dict[str, float] = {}
            kss: dict[str, float] = {}
            for dist_name, dist_obj, kwargs in dists:
                params = dist_obj.fit(x, **kwargs)
                ll = float(np.sum(dist_obj.logpdf(x, *params)))
                aics[dist_name] = 4.0 - 2.0 * ll  # k = 2 parâmetros livres
                kss[dist_name] = float(stats.kstest(x, dist_obj.cdf, args=params).statistic)
            rows.append({
                "escopo": scope_type,
                "entidade": entity,
                "variavel": col,
                "n": int(len(x)),
                "melhor_aic": min(aics, key=aics.get),
                "melhor_ks": min(kss, key=kss.get),
                "aic_normal": aics["Normal"],
                "aic_gamma": aics["Gamma"],
                "aic_lognormal": aics["LogNormal"],
                "aic_weibull": aics["Weibull"],
                "ks_normal": kss["Normal"],
                "ks_gamma": kss["Gamma"],
                "ks_lognormal": kss["LogNormal"],
                "ks_weibull": kss["Weibull"],
                "prob_negativa_normal": p_neg_norm,
                "taxa_zeros": np.nan,
                "var_emp_perda": np.nan,
                "var_bin_1000": np.nan,
                "razao_sobredispersao": np.nan,
            })

        # Diagnóstico de perda de pacotes (Binomial com n_t = 1000)
        raw = sub["packet_loss_percent"].dropna().to_numpy()
        p = Data.loss_counts(raw) / 1000.0
        p_hat = float(np.mean(p))
        var_emp = float(np.var(p, ddof=1))
        var_bin = p_hat * (1.0 - p_hat) / 1000.0
        rows.append({
            "escopo": scope_type,
            "entidade": entity,
            "variavel": "packet_loss_percent",
            "n": int(len(p)),
            "melhor_aic": np.nan,
            "melhor_ks": np.nan,
            "aic_normal": np.nan,
            "aic_gamma": np.nan,
            "aic_lognormal": np.nan,
            "aic_weibull": np.nan,
            "ks_normal": np.nan,
            "ks_gamma": np.nan,
            "ks_lognormal": np.nan,
            "ks_weibull": np.nan,
            "prob_negativa_normal": np.nan,
            "taxa_zeros": float(np.mean(raw == 0)),
            "var_emp_perda": var_emp,
            "var_bin_1000": var_bin,
            "razao_sobredispersao": var_emp / var_bin if var_bin > 0 else np.nan,
        })

    res_df = pd.DataFrame(rows)
    res_df.to_csv(OUTPUT_DIR / "comparacao_modelos_candidatos.csv", index=False)

    print("\n" + "=" * 100)
    print("AVALIAÇÃO DE MODELOS PARAMÉTRICOS CANDIDATOS (GLOBAL, 13 CLIENTES E 7 SERVIDORES)")
    print("=" * 100)
    for scope_type in ["client", "server"]:
        sub_scope = res_df[(res_df["escopo"] == scope_type) & (res_df["variavel"] != "packet_loss_percent")]
        print(f"\nVitórias por AIC ({scope_type}):")
        print(sub_scope.groupby(["variavel", "melhor_aic"]).size().unstack(fill_value=0).to_string())
        print(f"\nVitórias por KS ({scope_type}):")
        print(sub_scope.groupby(["variavel", "melhor_ks"]).size().unstack(fill_value=0).to_string())
    print(f"\nTabela completa salva em: {OUTPUT_DIR / 'comparacao_modelos_candidatos.csv'}")
    return res_df


def main() -> None:
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_rows", 100)

    df, invalid_counts = load_and_clean_data(DATA_PATH)

    print("=" * 100)
    print("RESUMO DO DATASET M-Lab NDT")
    print("=" * 100)
    print(f"Arquivo: {DATA_PATH.name}")
    print(f"Total de registros: {len(df)}")
    print(f"Período de coleta (UTC): {df['timestamp'].min()} até {df['timestamp'].max()}")
    print(f"Clientes únicos ({df['client'].nunique()}): {sorted(df['client'].unique())}")
    print(f"Servidores únicos ({df['server'].nunique()}): {sorted(df['server'].unique())}")
    print("\nValores sentinela negativos (< 0) substituídos por NaN:")
    for var_name, count in invalid_counts.items():
        print(f"  - {var_name}: {count} registro(s)")

    global_stats = compute_global_stats(df)
    client_stats = compute_grouped_stats(df, "client")
    server_stats = compute_grouped_stats(df, "server")

    # Exporta CSVs com todas as métricas nas unidades originais (bps, s, %)
    OUTPUT_DIR.mkdir(exist_ok=True)
    global_stats.to_csv(OUTPUT_DIR / "estatisticas_globais.csv", index=False)
    client_stats.to_csv(OUTPUT_DIR / "estatisticas_por_cliente.csv", index=False)
    server_stats.to_csv(OUTPUT_DIR / "estatisticas_por_servidor.csv", index=False)

    print("\n" + "=" * 100)
    print("ESTATÍSTICAS GLOBAIS (UNIDADES ORIGINAIS: bps, s, %)")
    print("=" * 100)
    print(global_stats.drop(columns=["q50"]).to_string(index=False))

    for var_name, label in VARIABLES.items():
        unit_note = " [exibido em Mbps / Mbps²; CSV exportado em bps / bps²]" if "throughput" in var_name else ""
        print("\n" + "=" * 100)
        print(f"POR CLIENTE — {label}{unit_note}")
        print("=" * 100)
        sub_c = client_stats[client_stats["variavel"] == var_name]
        print(format_table_for_display(sub_c, var_name, "client").to_string())

        print("\n" + "-" * 100)
        print(f"POR SERVIDOR — {label}{unit_note}")
        print("-" * 100)
        sub_s = server_stats[server_stats["variavel"] == var_name]
        print(format_table_for_display(sub_s, var_name, "server").to_string())

    print("\n" + "=" * 100)
    print(f"Arquivos CSV salvos em: {OUTPUT_DIR}")
    print("  - estatisticas_globais.csv")
    print("  - estatisticas_por_cliente.csv")
    print("  - estatisticas_por_servidor.csv")
    print("=" * 100)

    generate_eda_plots(df)
    if "--skip-models" not in sys.argv:
        evaluate_candidate_models(df)


if __name__ == "__main__":
    main()
