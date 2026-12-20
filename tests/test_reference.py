"""Referências independentes para a amostra NDT e casos de fronteira."""
import unittest
import numpy as np
import pandas as pd
from scipy import stats
import Data
import EDA
import MLE


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-12)


class Reference(unittest.TestCase):
    def test_support(self):
        close(MLE._ExactGamma(1, 2).pdf(np.array([-1., 0., 1.])), [0, 2, 2*np.exp(-2)])
        close(MLE._ExactBinomial(10, .5).pmf([1.5]), [0])

    def test_discrete_distance(self):
        frame = Data.load().iloc[:30].copy()
        frame["packet_loss_percent"] = 0.
        tables = {}
        for key, var in zip(["dl","ul","rd","ru","pl"], Data.VARIABLES):
            fit = (MLE.fit_gamma_mle if "throughput" in var else
                   MLE.fit_normal_mle if "rtt" in var else MLE.fit_binomial_mle)
            tables[key] = pd.DataFrame([dict(entidade="ALL", **fit(frame[var].dropna().to_numpy()))])
        item = MLE._prepare_diagnostic_items(frame, "ALL", tables)[-1]
        close(item["ks_stat"], 0)

    def test_every_series(self):
        frame, invalid = EDA.load_and_clean_data(Data.CSV)
        self.assertEqual(sum(invalid.values()), 19)
        pd.testing.assert_frame_equal(frame, Data.load())
        for group in [None, "client", "server"]:
            table = EDA.compute_grouped_stats(frame, group) if group else EDA.compute_global_stats(frame)
            self.assertEqual(len(table), 5*(frame[group].nunique() if group else 1))
            for _, row in table.iterrows():
                part = frame[frame[group] == row[group]] if group else frame
                var = row.variavel
                x = part[var].dropna().to_numpy()
                close(row[["n","media","mediana","variancia","desvio_padrao"]].astype(float),
                      [len(x), x.mean(), np.median(x), x.var(ddof=1), x.std(ddof=1)])
                for q in EDA.QUANTILES:
                    close(row[f"q{round(100*q):02d}"], np.quantile(x, q))
                if "throughput" in var:
                    fit = MLE.fit_gamma_mle(x)
                    k, _, scale = stats.gamma.fit(x/1e6, floc=0)
                    close([fit["k_mle"], fit["beta_mle_mbps"], fit["beta_mle_bps"]],
                          [k, 1/scale, 1e-6/scale])
                    close(fit["log_likelihood_bps"], stats.gamma.logpdf(x,k,scale=scale*1e6).sum())
                    model = MLE._ExactGamma(k, 1/scale)
                    ref = stats.gamma(k, scale=scale)
                    x = x/1e6
                    ll = fit["log_likelihood_mbps"]
                    close(fit["aic_mbps"], 4-2*ll)
                elif "rtt" in var:
                    fit = MLE.fit_normal_mle(x)
                    mu, sd = stats.norm.fit(x)
                    close([fit["mu_mle_ms"],fit["sigma2_mle_sec2"],fit["sigma_mle_ms"]],
                          [mu*1000, sd**2, sd*1000])
                    close(fit["prob_negativa_normal"], stats.norm.cdf(-mu/sd))
                    model = MLE._ExactNormal(mu, sd)
                    ref = stats.norm(mu, sd)
                    ll = fit["log_likelihood"]
                    close(fit["aic"], 4-2*ll)
                else:
                    fit = MLE.fit_binomial_mle(x)
                    counts = np.round(x*10)
                    p = counts.mean()/1000
                    close(fit["p_mle"], p)
                    model = MLE._ExactBinomial(1000, p)
                    ref = stats.binom(1000,p)
                    close(fit["log_likelihood"], ref.logpmf(counts).sum())
                    close(fit["aic"], 2-2*ref.logpmf(counts).sum())
                    grid = np.arange(1001)
                    close(model.pmf(grid), ref.pmf(grid))
                    close(model.cdf(grid), ref.cdf(grid))
                    probs = (np.arange(len(x))+.5)/len(x)
                    close(model.ppf(probs), ref.ppf(probs))
                    continue
                close(ll, ref.logpdf(x).sum())
                close(model.pdf(x), ref.pdf(x))
                close(model.cdf(x), ref.cdf(x))
                close(model.std(), ref.std())
                probs = (np.arange(len(x))+.5)/len(x)
                close(model.ppf(probs), ref.ppf(probs))
                close(MLE._ks_continuous(np.sort(x), model.cdf(np.sort(x))),
                      stats.kstest(x, ref.cdf).statistic)

    def test_candidates(self):
        import contextlib
        import io
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        frame = Data.load().iloc[:300].copy()
        frame["client"] = "one"
        frame["server"] = "two"
        with tempfile.TemporaryDirectory() as folder, patch.object(EDA,"OUTPUT_DIR",Path(folder)):
            with contextlib.redirect_stdout(io.StringIO()):
                results = EDA.evaluate_candidate_models(frame)
        for _, row in results[results.escopo == "global"].iterrows():
            x = frame[row.variavel].dropna().to_numpy()
            if "loss" in row.variavel:
                self.assertTrue(pd.isna(row.melhor_ks) and pd.isna(row.melhor_aic))
                fraction = np.round(x*10)/1000
                close(row.razao_sobredispersao,
                      fraction.var(ddof=1)*1000/(fraction.mean()*(1-fraction.mean())))
                continue
            if "throughput" in row.variavel:
                x = x/1e6
            for name, dist in [("normal",stats.norm), ("gamma",stats.gamma),
                               ("lognormal",stats.lognorm), ("weibull",stats.weibull_min)]:
                params = dist.fit(x) if name=="normal" else dist.fit(x,floc=0)
                close(row["aic_"+name], 4-2*dist.logpdf(x,*params).sum())
                empirical = np.arange(1,len(x)+1)/len(x)
                reference = dist.cdf(np.sort(x),*params)
                close(row["ks_"+name], max(max(empirical-reference), max(reference-empirical+1/len(x))))

    def test_nearly_constant(self):
        with self.assertRaises(ValueError):
            MLE.fit_gamma_mle(np.array([1e8, 1e8+1e-6]))
