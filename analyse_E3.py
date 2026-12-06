"""Paired analysis for E3. Value V = rerefer(S0) - rerefer(S) per seed (positive = better than nearest).
Recovery share = (V_S - V_S2) / (V_live - V_S2), reported only where the lost benefit is > MIN_LOSS,
with a seed-bootstrap 95% CI. The S3 - S2 step is in-flight tracking only; S4 - S3 is the forecast."""
import glob, numpy as np, pandas as pd
D = './results/E3'
df = pd.concat([pd.read_csv(f) for f in glob.glob(f'{D}/N*.csv')])
ref = pd.read_csv(f'{D}/refs.csv')
s0 = ref[ref.S == 'S0'].set_index('seed').rerefer
live = s0 - ref[ref.S == 'S3live'].set_index('seed').rerefer
MIN_LOSS, rng = 0.03, np.random.default_rng(0)
rows = []
for (N, p), g in df.groupby(['N', 'p']):
    V = {S: (s0 - gg.set_index('seed').rerefer) for S, gg in g.groupby('S')}
    loss = (live - V['S2'])
    for S in ('S3', 'S4a', 'S4g', 'S4h'):
        gain = V[S] - V['S2']
        row = dict(N=N, p=p, S=S, V=V[S].mean(), V_stale=V['S2'].mean(), V_live=live.mean(),
                   gain=gain.mean(), gain_ci=1.96 * gain.std(ddof=1) / np.sqrt(len(gain)),
                   vs_S3=(V[S] - V['S3']).mean(), loss=loss.mean())
        if loss.mean() > MIN_LOSS:
            bs = [(gain.values[i].sum() / loss.values[i].sum()) for i in rng.integers(0, len(gain), (2000, len(gain)))]
            row.update(recovered=gain.sum() / loss.sum(), rec_lo=np.percentile(bs, 2.5), rec_hi=np.percentile(bs, 97.5))
        rows.append(row)
out = pd.DataFrame(rows).sort_values(['p', 'N', 'S'])
out.to_csv('./results/E3_summary.csv', index=False)
pd.set_option('display.width', 200)
print(out[out.p == 0][['N', 'S', 'V', 'V_stale', 'V_live', 'gain', 'vs_S3', 'recovered', 'rec_lo', 'rec_hi']].round(3).to_string(index=False))
