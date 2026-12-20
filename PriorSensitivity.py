"""Bayes empírico entre clientes, restrito ao treino."""
import numpy as np
import pandas as pd
import Data
import Bayesian
import MLE


def donors(train, client, variable):
    for _, group in train[train.client != client].groupby('client'):
        x = group[variable].dropna().to_numpy()
        if not len(x):
            continue
        if variable.startswith('rtt'):
            yield x.mean()
        elif variable == 'packet_loss_percent':
            yield Data.loss_counts(x).mean()/1000
        elif len(x) >= 2 and x.max() > x.min():
            yield MLE.fit_gamma_mle(x)['beta_mle_mbps']


def moments(values, variable):
    if len(values) < 2 or np.ptp(values) == 0:
        raise ValueError('Doadores insuficientes ou sem variação')
    m, v = np.mean(values), np.var(values, ddof=1)
    if not np.isfinite([m,v]).all() or v <= 0:
        raise ValueError('Momentos inválidos')
    if variable.startswith('rtt'):
        return m, v
    if variable == 'packet_loss_percent':
        concentration = m*(1-m)/v - 1
        if concentration <= 0:
            raise ValueError('Momentos incompatíveis com Beta')
        return m*concentration, (1-m)*concentration
    return m*m/v, m/v


def empirical_prior(train: pd.DataFrame, client: str, variable: str) -> tuple[float, float]:
    return moments(list(donors(train, client, variable)), variable)


def main():
    train, test = Data.split_chronological(Data.load())
    ref = pd.read_csv(Data.OUT/'predictions.csv').set_index(['entity','variable'])
    rows = []
    for client in sorted(train.client.unique()):
        for v in Data.VARIABLES:
            samples = [part.loc[part.client == client,v].dropna().to_numpy() for part in (train,test)]
            for scenario in ('base','empirical'):
                row = dict(entity=client, variable=v, scenario=scenario, donors=0)
                rows.append(row)
                prior = (.05,.01) if v.startswith('rtt') else (1,1 if v=='packet_loss_percent' else 100)
                if scenario == 'empirical':
                    values = list(donors(train, client, v))
                    row['donors'] = len(values)
                    try:
                        prior = moments(values, v)
                    except ValueError as e:
                        row['reason'] = str(e)
                        continue
                metrics = Bayesian.compare(v,*samples,prior=prior)
                row.update(metrics, first=prior[0], second=prior[1],
                           width=metrics['pi_high']-metrics['pi_low'])
                for key in ('fixed','estimate','pred_mean','pred_var','coverage','mean_error') if scenario=='base' else ('fixed',):
                    np.testing.assert_allclose(row[key],ref.loc[(client,v),key],rtol=1e-6,atol=1e-10)
    pd.DataFrame(rows).to_csv(Data.OUT/'priors.csv', index=False)


if __name__ == '__main__':
    main()
