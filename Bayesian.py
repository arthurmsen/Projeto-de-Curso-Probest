"""Inferência conjugada e previsão de uma nova medição NDT."""
import hashlib
import json

import numpy as np
import pandas as pd
from scipy import stats

import Data
import MLE
import matplotlib.pyplot as plt


def posterior(variable, values, *, prior=None):
    if variable not in Data.VARIABLES or not np.isfinite(values).all():
        raise ValueError("Variável desconhecida ou amostra não finita")
    default = (.05, .01) if variable.startswith("rtt") else (1, 1 if variable == "packet_loss_percent" else 100)
    first, second = default if prior is None else prior
    if (not np.isfinite([first, second]).all() or second <= 0
            or (not variable.startswith("rtt") and first <= 0)):
        raise ValueError("Hiperparâmetros inválidos")
    n = len(values)
    if n < 2:
        raise ValueError(f"Treino insuficiente para {variable}")
    if variable.startswith("rtt"):
        fit = MLE.fit_normal_mle(values)
        variance = fit["sigma2_mle_sec2"]
        mle = fit["mu_mle_sec"]
        tau2 = 1 / (1 / second + n / variance)
        mu = tau2 * (first / second + n * mle / variance)
        params = dict(unit="s", fixed=variance, mle=mle, mu=mu, tau2=tau2)
        return params, stats.norm(mu, np.sqrt(tau2)), stats.norm(mu, np.sqrt(variance + tau2))

    if variable == "packet_loss_percent":
        fit = MLE.fit_binomial_mle(values)
        packets = fit["n_t"]
        a = first + fit["x_tot"]
        b = second + fit["n_tot"] - fit["x_tot"]
        params = dict(unit="fração", fixed=packets, mle=fit["p_mle"], a=a, b=b,
                      x_tot=fit["x_tot"], n_tot=fit["n_tot"])
        return params, stats.beta(float(a), float(b)), stats.betabinom(packets, float(a), float(b))

    fit = MLE.fit_gamma_mle(values)
    k = fit["k_mle"]
    a = first + n*k
    b = second + np.sum(values * 1e-6)
    params = dict(unit="Mbps", fixed=k, mle=fit["beta_mle_mbps"], a=a, b=b)
    # Equação 23: Y/b segue BetaPrime(k,a). b é escala da preditiva.
    return params, stats.gamma(a, scale=1/b), stats.betaprime(k, a, scale=b)


def compare(variable, train, test=None, ax=None, *, prior=None):
    row, post, pred = posterior(variable, train, prior=prior)
    low, high = post.interval(.95)
    row.update(n_train=len(train), estimate=post.mean(), post_var=post.var(),
               delta=post.mean()-row["mle"], ci_low=low, ci_high=high)
    if test is None:
        return row
    if len(test) < 2:
        raise ValueError(f"Teste insuficiente para {variable}")
    scale = 1
    observed = test
    if row["unit"] == "fração":
        scale = row["fixed"]
        observed = Data.loss_counts(test, scale)
        row.update(count_mean=pred.mean(), count_var=pred.var(),
                   raw_mean=test.mean()/100, raw_var=test.var(ddof=1)/10000)
    elif row["unit"] == "Mbps":
        observed = test * 1e-6
    left, right = pred.interval(.95)
    row.update(n_test=len(test), pred_mean=pred.mean()/scale, pred_var=pred.var()/scale**2,
               test_mean=observed.mean()/scale, test_var=observed.var(ddof=1)/scale**2,
               pi_low=left/scale, pi_high=right/scale,
               coverage=np.mean((observed >= left) & (observed <= right)))
    row["mean_exists"] = np.isfinite(row["pred_mean"])
    row["var_exists"] = np.isfinite(row["pred_var"])
    row["mean_error"] = row["pred_mean"] - row["test_mean"]
    row["var_error"] = row["pred_var"] - row["test_var"]
    if row["unit"] == "s":
        row["negative_mass"] = pred.cdf(0)
    if ax is not None:
        if scale > 1:
            grid = np.arange(max(int(right), observed.max())+1)
            ax.bar(grid/scale, np.bincount(observed, minlength=len(grid))/len(test),
                   width=.9/scale, alpha=.6)
            ax.plot(grid/scale, pred.pmf(grid), color="firebrick")
        else:
            grid = np.linspace(min(left, observed.min()), max(right, observed.max()), 1500)
            ax.hist(observed, bins=35, density=True, alpha=.6)
            ax.plot(grid, pred.pdf(grid), color="firebrick")
        ax.axvspan(left/scale, right/scale, alpha=.12, color="orange")
        if row["mean_exists"]:
            ax.axvline(row["pred_mean"], color="firebrick", ls="--")
        ax.set_title(f'{variable.replace("_sec", "").replace("_bps", "")} · {row["unit"]}', fontsize=10)
    return row


def main():
    frame = Data.load()
    train, test = Data.split_chronological(frame)
    Data.OUT.mkdir(exist_ok=True)
    plots = Data.ROOT / "graficos_bayes"
    plots.mkdir(exist_ok=True)
    manifest = dict(sha256=hashlib.sha256(Data.CSV.read_bytes()).hexdigest(),
                    cutoff=str(test.timestamp.min()), train=len(train), test=len(test),
                    priors=dict(normal=[.05, .01], beta=[1, 1], gamma_rate=[1, 100]))
    (Data.OUT/"split.json").write_text(json.dumps(manifest, indent=2))
    scopes = [("global", "ALL", frame)]
    for key in ["client", "server"]:
        scopes.extend((key, name, group) for name, group in frame.groupby(key))
    full, predictions = [], []
    for scope, entity, group in scopes:
        early = group.loc[group.index.isin(train.index)]
        late = group.loc[group.index.isin(test.index)]
        axes = [None]*5
        if entity in ["ALL", "client13", "server07"]:
            fig, panels = plt.subplots(2, 3, figsize=(14, 7), constrained_layout=True)
            axes = panels.ravel()
            axes[-1].axis("off")
            axes[-1].text(.05, .5, "Azul: teste\nVermelho: preditiva e média\nFaixa: intervalo preditivo de 95%")
            fig.suptitle(entity)
        for ax, variable in zip(axes, Data.VARIABLES):
            keys = dict(scope=scope, entity=entity, variable=variable)
            full.append({**keys, **compare(variable, group[variable].dropna().to_numpy())})
            row = compare(variable, early[variable].dropna().to_numpy(),
                          late[variable].dropna().to_numpy(), ax)
            predictions.append({**keys, **row})
        if axes[0] is not None:
            fig.savefig(plots/f"{entity}.pdf")
            plt.close(fig)
    pd.DataFrame(full).rename(columns={"n_train":"n_full"}).to_csv(Data.OUT/"full.csv", index=False)
    pd.DataFrame(predictions).to_csv(Data.OUT/"predictions.csv", index=False)


if __name__ == "__main__":
    main()
