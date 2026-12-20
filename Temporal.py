"""Vazão diária por janela UTC."""
import json
import matplotlib.dates as dates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import Data

CLIENTS = ('client08', 'client11', 'client13')


def daily(frame: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    rows = []
    for window, part in frame.groupby(np.where(frame.timestamp < cutoff, 'train', 'test')):
        start = frame.timestamp.min() if window == 'train' else cutoff
        end = cutoff - pd.Timedelta(1, 'ns') if window == 'train' else frame.timestamp.max()
        days = pd.date_range(start.floor('D'), end.floor('D'))
        for client, group in part[part.client.isin(CLIENTS)].groupby('client'):
            for direction in ('download', 'upload'):
                values = group[direction + '_throughput_bps'] / 1e6
                by_day = values.groupby(group.timestamp.dt.floor('D'))
                stats = by_day.agg(n='count', median='median')
                stats['q25'], stats['q75'] = by_day.quantile(.25), by_day.quantile(.75)
                stats = stats.reindex(days)
                stats['n'] = stats.n.fillna(0).astype(int)
                rows.append(stats.assign(day=days, client=client, window=window,
                                         direction=direction, window_mean=values.mean()))
    return pd.concat(rows, ignore_index=True).sort_values(['client','direction','day','window'])


def main():
    frame = Data.load()
    train, test = Data.split_chronological(frame)
    cutoff = test.timestamp.min()
    if cutoff != pd.Timestamp(json.loads((Data.OUT/'split.json').read_text())['cutoff']):
        raise ValueError('Corte divergente')
    rows = daily(frame, cutoff)
    pred = pd.read_csv(Data.OUT/'predictions.csv').set_index(['entity','variable'])
    fig, axes = plt.subplots(3, 2, figsize=(10, 7), sharex=True, sharey=True, layout='constrained')
    for ax, ((client, direction), group) in zip(axes.flat, rows.groupby(['client','direction'])):
        key = direction + '_throughput_bps'
        ref = pred.loc[(client, key)]
        for window, part, color in [('train',train,'#166a92'), ('test',test,'#ac461c')]:
            x = group[group.window == window]
            if x.n.sum() != part.loc[part.client == client, key].count():
                raise ValueError('Contagem diária inconsistente')
            if window == 'test':
                np.testing.assert_allclose(x.window_mean, ref.test_mean, rtol=1e-6)
            # Ponto no centro do trecho do dia que pertence à janela.
            left, right = x.day, x.day + pd.Timedelta(days=1)
            mid = (left + (right.clip(upper=cutoff)-left)/2 if window == 'train'
                   else right - (right-left.clip(lower=cutoff))/2)
            ax.fill_between(mid, x.q25, x.q75, color=color, alpha=.22)
            ax.plot(mid, x['median'], '.-', color=color, label='Treino' if window=='train' else 'Teste')
        ax.axvline(cutoff, color='black', ls=':', lw=1)
        ax.hlines(ref.pred_mean, cutoff, test.timestamp.max(), color='black', ls='--', label='Previsão média')
        ax.set_title(f'{client} · {direction}')
        ax.xaxis.set_major_formatter(dates.DateFormatter('%d/%m'))
    axes[0,0].legend(fontsize=8, ncol=3, loc='upper left')
    axes[0,0].set_ylim(bottom=0, top=rows.q75.max()*1.25)
    fig.supylabel('Vazão (Mbps)')
    fig.supxlabel('Agosto de 2025 (UTC) · mediana diária e intervalo interquartil')
    folder = Data.ROOT/'graficos_bayes'
    folder.mkdir(exist_ok=True)
    fig.savefig(folder/'temporal.pdf', metadata={'CreationDate': None})
    plt.close(fig)
    rows.to_csv(Data.OUT/'temporal.csv', index=False)


if __name__ == '__main__':
    main()
