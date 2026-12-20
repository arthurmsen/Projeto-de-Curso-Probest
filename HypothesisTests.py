"""LRT com parâmetros comuns calibrados antes da janela de comparação."""
import numpy as np
import pandas as pd
from scipy import stats, special

import Data
import MLE
import matplotlib.pyplot as plt

CLIENTS = ("client11", "client13")


def lrt(a, b, family, fixed, alpha=.05):
    if not (len(a) and len(b) and fixed > 0 and 0 < alpha < 1):
        raise ValueError("Amostras, parâmetro comum ou nível inválidos")
    pooled = np.concatenate([a, b])
    if not np.isfinite(fixed) or not np.isfinite(pooled).all():
        raise ValueError("Valores não finitos no LRT")
    if family == "Gamma" and (pooled <= 0).any():
        raise ValueError("Vazão deve ser positiva")
    mean = pooled.mean()
    if family == "Gamma":
        def parameter(x):
            return fixed/x.mean()

        def loglik(x):
            return stats.gamma.logpdf(x, fixed, scale=1/parameter(x)).sum()

        w = 2*fixed*sum(len(x)*np.log(mean/x.mean()) for x in (a, b))
    elif family == "Normal":
        def parameter(x):
            return x.mean()

        def loglik(x):
            return stats.norm.logpdf(x, parameter(x), np.sqrt(fixed)).sum()

        w = len(a)*len(b)/len(pooled)*(a.mean()-b.mean())**2/fixed
    else:
        raise ValueError(family)
    null = loglik(pooled)
    alternative = loglik(a)+loglik(b)
    if not np.isclose(w, 2*(alternative-null), atol=1e-7) or w < -1e-7:
        raise ArithmeticError("Razão de verossimilhanças inconsistente")
    w = max(0., w)
    critical = stats.chi2.ppf(1-alpha, 1)
    # Para 1 gl, p = 2 Phi(-sqrt(W)). Preservar a cauda em escala log.
    log_p = np.log(2) + special.log_ndtr(-np.sqrt(w))
    return dict(log_p=log_p, family=family, fixed=fixed, nA=len(a), nB=len(b), meanA=a.mean(),
                meanB=b.mean(), mean=mean, theta0=parameter(pooled), thetaA=parameter(a),
                thetaB=parameter(b), logL0=null, logL1=alternative, log_ratio=null-alternative,
                ratio=np.exp(null-alternative) or np.nan, W=w, df=1, alpha=alpha, critical=critical,
                p=stats.chi2.sf(w, 1) or np.nan, reject=w > critical)


def main():
    train, test = Data.split_chronological(Data.load())
    rows = []
    for key, family, scale in [("download_throughput_bps", "Gamma", 1e-6),
                               ("rtt_download_sec", "Normal", 1.)]:
        groups = [part.loc[part.client == client, key].dropna().to_numpy()*scale
                  for part in (train, test) for client in CLIENTS]
        early = groups[:2]
        if family == "Gamma":
            normalized = np.concatenate([x/x.mean() for x in early])
            fixed = MLE.fit_gamma_mle(normalized*1e6)["k_mle"]
        else:
            residuals = np.concatenate([x-x.mean() for x in early])
            fixed = MLE.fit_normal_mle(residuals)["sigma2_mle_sec2"]
        row = lrt(*groups[2:], family, fixed)
        row.update(A=CLIENTS[0], B=CLIENTS[1], variable=key, unit="Mbps" if scale != 1 else "s",
                   trainA=early[0].mean(), trainB=early[1].mean(),
                   train_nA=len(early[0]), train_nB=len(early[1]))
        rows.append(row)
    Data.OUT.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(Data.OUT/"lrt.csv", index=False)
    plots = Data.ROOT/"graficos_testes"
    plots.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    grid = np.linspace(.01, 10, 1000)
    density = stats.chi2.pdf(grid, 1)
    for ax, row in zip(axes, rows):
        ax.plot(grid, density)
        ax.fill_between(grid, density, where=grid > row["critical"], color="firebrick")
        ax.axvline(row["critical"], color="firebrick", ls="--")
        if row["W"] <= 10:
            ax.axvline(row["W"], color="black")
        ax.set(title=f'{row["family"]} · W = {row["W"]:.3f}', xlabel="W", ylabel="Densidade")
    fig.suptitle("Referência χ²(1) · região crítica em vermelho · eixo limitado a 10")
    fig.savefig(plots/"lrt.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
