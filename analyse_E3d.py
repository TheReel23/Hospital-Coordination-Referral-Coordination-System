"""Value over the information-free spreader (S5-noinfo) at each reporting interval N (load 0.7, p_miss=0).
Positive = strategy beats a recommender that receives no hospital reports at all."""
import glob, numpy as np, pandas as pd
base = pd.read_csv('./results/E3c/load0.7.csv'); base = base[base.label == 'S5-noinfo'].set_index('seed').rerefer
s0 = pd.read_csv('./results/E3c/load0.7.csv'); s0 = s0[s0.label == 'S0'].set_index('seed').rerefer
df = pd.concat([pd.read_csv(f) for f in glob.glob('./results/E3/N*.csv')]); df = df[df.p == 0]
rows = []
for (N, S), g in df.groupby(['N', 'S']):
    r = g.set_index('seed').rerefer; d = base - r
    rows.append(dict(N=N, S=S, V_vs_nearest=(s0 - r).mean(), gain_vs_noinfo=d.mean(), ci=1.96 * d.std(ddof=1) / np.sqrt(len(d))))
out = pd.DataFrame(rows).sort_values(['S', 'N']); out.to_csv('./results/E3d_vs_noinfo.csv', index=False)
print(out.pivot(index='N', columns='S', values='gain_vs_noinfo').round(3).to_string())
