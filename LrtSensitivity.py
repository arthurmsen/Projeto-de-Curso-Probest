"""Recortes exploratórios do teste com calibração comum no treino."""
import numpy as np
import pandas as pd
import Data
import MLE
from HypothesisTests import CLIENTS, lrt


def sensitivity(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    rows = []
    mid = test.timestamp.min() + (test.timestamp.max()-test.timestamp.min())/2
    for key, family, scale in [('download_throughput_bps','Gamma',1e-6),
                               ('rtt_download_sec','Normal',1.)]:
        early = [train.loc[train.client==c,key].dropna().to_numpy() for c in CLIENTS]
        if family == 'Normal':
            fixed = MLE.fit_normal_mle(np.concatenate([x-x.mean() for x in early]))['sigma2_mle_sec2']
        else:
            fixed = MLE.fit_gamma_mle(np.concatenate([x/x.mean() for x in early])*1e6)['k_mle']
        valid = test[test.client.isin(CLIENTS) & test[key].notna()]
        common = set.intersection(*(set(valid.loc[valid.client==c,'server']) for c in CLIENTS))
        for window, frame in [('full',valid), ('first',valid[valid.timestamp<mid]),
                              ('last',valid[valid.timestamp>=mid]),
                              ('common',valid[valid.server.isin(common)])]:
            groups = [frame[frame.client==c] for c in CLIENTS]
            a,b = [group[key].to_numpy()*scale for group in groups]
            row = dict(window=window, variable=key, family=family, midpoint=mid,
                       nA=len(a), nB=len(b), fixed=fixed, W=np.nan,
                       serversA=','.join(sorted(groups[0].server.unique())),
                       serversB=','.join(sorted(groups[1].server.unique())))
            if min(len(a),len(b)) < 2:
                row['reason'] = 'Amostra insuficiente'
            else:
                result = lrt(a,b,family,fixed)
                row.update(result, difference=(a.mean()-b.mean())*(1000 if family=='Normal' else 1),
                           unit_difference='ms' if family=='Normal' else 'Mbps',
                           reject01=result['log_p'] < np.log(.01), reject05=result['reject'])
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    rows = sensitivity(*Data.split_chronological(Data.load()))
    ref = pd.read_csv(Data.OUT/'lrt.csv').set_index('family')
    for row in rows.query("window=='full'").itertuples():
        np.testing.assert_allclose([row.W,row.log_p],ref.loc[row.family,['W','log_p']].astype(float),rtol=1e-6)
    rows.to_csv(Data.OUT/'lrt_sensitivity.csv',index=False)


if __name__ == '__main__':
    main()
