"""Diagnósticos dos ajustes de amostra completa."""
import numpy as np
import pandas as pd
from scipy import stats
import Data


def diagnostics(frame: pd.DataFrame, full: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for fit in full.itertuples():
        if fit.variable not in Data.VARIABLES[2:] or fit.entity.startswith('server'):
            continue
        group = frame if fit.entity == 'ALL' else frame[frame.client == fit.entity]
        x = group[fit.variable].dropna().to_numpy()
        row = dict(entity=fit.entity, variable=fit.variable, n=len(x))
        if fit.variable.startswith('rtt'):
            row['negative_mass'] = stats.norm.cdf(-fit.mle / np.sqrt(fit.fixed))
        else:
            counts = Data.loss_counts(x, int(fit.fixed))
            variance = fit.fixed * fit.mle * (1-fit.mle)
            valid = len(x) >= 2 and variance > 0
            row.update(raw_zero=np.mean(x == 0), zero=np.mean(counts == 0),
                       model_zero=stats.binom.pmf(0, int(fit.fixed), fit.mle),
                       dispersion=counts.var(ddof=1)/variance if valid else np.nan,
                       reason='' if valid else 'n < 2 ou variância binomial nula')
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    rows = diagnostics(Data.load(), pd.read_csv(Data.OUT/'full.csv'))
    if len(rows) != 42 or rows.duplicated(['entity','variable']).any():
        raise ValueError('Esperados 42 ajustes únicos')
    rows.to_csv(Data.OUT/'diagnostics.csv', index=False)


if __name__ == '__main__':
    main()
