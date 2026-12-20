"""Integração, momentos fechados e otimização independente dos LRTs."""
import unittest
import numpy as np
from scipy import integrate, optimize, stats
import Data
import Bayesian
import HypothesisTests as ht


def check(result, reference):
    np.testing.assert_allclose(result, reference, rtol=1e-6, atol=1e-10)


class Inference(unittest.TestCase):
    def test_invalid(self):
        with self.assertRaises(ValueError):
            ht.lrt(np.array([-1., 2.]), np.array([1., 2.]), "Gamma", 1)
        with self.assertRaises(ValueError):
            Bayesian.posterior("unknown", np.array([1., 2.]))

    def test_moments(self):
        frame = Data.load()
        train, test = Data.split_chronological(frame)
        self.assertLess(train.timestamp.max(), test.timestamp.min())
        groups = [frame] + [part for key in ["client","server"] for _,part in frame.groupby(key)]
        for group in groups:
            for key in Data.VARIABLES:
                future = group.loc[group.index.isin(test.index), key].dropna().to_numpy()
                for whole in [True, False]:
                    part = group if whole else group.loc[group.index.isin(train.index)]
                    x = part[key].dropna().to_numpy()
                    n = len(x)
                    row = Bayesian.compare(key, x, None if whole else future)
                    if "rtt" in key:
                        v = x.var()
                        estimate = (.05*v + .01*x.sum())/(v+.01*n)
                        variance = .01*v/(v+.01*n)
                        mean, spread = estimate, variance+v
                        observed = future
                        fixed = v
                    elif "loss" in key:
                        a = 1 + float(np.round(x*10).sum())
                        total = 2. + 1000*n
                        estimate = a/total
                        variance = estimate*(1-estimate)/(total+1)
                        mean = estimate
                        spread = variance + (estimate*(1-estimate)-variance)/1000
                        observed = np.round(future*10)/1000
                        fixed = 1000
                    else:
                        k = stats.gamma.fit(x/1e6, floc=0)[0]
                        a, b = 1+n*k, 100+x.sum()/1e6
                        estimate, variance = a/b, a/b**2
                        mean = k*b/(a-1)
                        spread = k*b**2*(k+a-1)/((a-1)**2*(a-2))
                        observed = future/1e6
                        fixed = k
                    check([row["estimate"],row["post_var"],row["fixed"]], [estimate,variance,fixed])
                    if not whole:
                        check([row["pred_mean"],row["pred_var"],row["test_mean"],row["test_var"]],
                              [mean,spread,observed.mean(),observed.var(ddof=1)])

    def test_marginalization(self):
        for var, sample, value in [
            ("rtt_upload_sec", [.01,.02,.03], .025),
            ("packet_loss_percent", [1.,2.,3.], 19),
            ("download_throughput_bps", [1e8,2e8,3e8], 180.)]:
            row, post, pred = Bayesian.posterior(var, np.array(sample))
            def integrand(z):
                theta = post.mean()+z*post.std()
                if "rtt" in var:
                    likelihood = stats.norm.pdf(value, theta, np.sqrt(row["fixed"]))
                elif theta <= 0:
                    return 0.
                elif "loss" in var:
                    likelihood = stats.binom.pmf(value, 1000, theta)
                else:
                    likelihood = stats.gamma.pdf(value, row["fixed"], scale=1/theta)
                return likelihood*post.pdf(theta)*post.std()
            integral = integrate.quad(integrand,-15,25,epsabs=1e-12)[0]
            check(integral, pred.pmf(value) if "loss" in var else pred.pdf(value))

    def test_maxima(self):
        train, test = Data.split_chronological(Data.load())
        for key, family, factor in [("download_throughput_bps","Gamma",1e-6),
                                    ("rtt_download_sec","Normal",1.)]:
            a,b,c,d = [part.loc[part.client==client,key].dropna().to_numpy()*factor
                       for part in (train,test) for client in ht.CLIENTS]
            if family == "Gamma":
                fixed = stats.gamma.fit(np.r_[a/a.mean(),b/b.mean()],floc=0)[0]
                def objective(rate, x):
                    return -stats.gamma.logpdf(x,fixed,scale=1/rate).sum()
                bounds = (1e-7,1.)
            else:
                fixed = (a.var()*a.size+b.var()*b.size)/(a.size+b.size)
                def objective(mu,x):
                    return -stats.norm.logpdf(x,mu,np.sqrt(fixed)).sum()
                bounds = (-1,1)
            def maximum(x):
                result = optimize.minimize_scalar(objective, args=(x,), bounds=bounds,
                                                  method="bounded", options={"xatol":1e-12})
                self.assertTrue(result.success)
                return -result.fun
            null = maximum(np.r_[c,d])
            alternative = maximum(c)+maximum(d)
            row = ht.lrt(c,d,family,fixed)
            check([row["logL0"], row["logL1"], row["W"]], [null,alternative,2*(alternative-null)])
            check(row["critical"], stats.norm.ppf(.975)**2)
            check(row["log_p"], np.log(2)+stats.norm.logsf(np.sqrt(row["W"])))
            self.assertEqual(row["reject"], row["log_p"] < np.log(.05))
