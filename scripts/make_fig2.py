"""Figure 2: Docking Benchmark 5.5 (antibody-antigen + all other complexes), residual Ca RMSD after fitting
12 rigid segments to the true apo, grouped like ApoField's evaluation (flex > 2 A, mid 1-2 A, rigid <= 1 A).
Medians with 95% bootstrap CI."""
import csv, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

T1, T2, GRID = '#191919', '#666666', '#e5e5e5'
SERIES = [('equal_K12', 'Equal-length cuts', '#a6a6a6'),
          ('anm_K12_c13_m20', 'Hinge-based cuts (ANM, holo only)', '#257de0'),
          ('oracle_K12', 'Best possible cuts (uses true apo)', '#5c5c5c')]
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'text.color': T1,
                     'axes.labelcolor': T2, 'xtick.color': T2, 'ytick.color': T2})

rows = [r for p in ('results/ab_hinge_robust.csv', 'results/bm5_hinge.csv') for r in csv.DictReader(open(p))
        if r['status'] == 'ok' and not np.isnan(float(r['anm_K12_c13_m20']))]
groups = [('Flex\n(holo–apo > 2 Å)', lambda x: x > 2), ('Mid\n(1–2 Å)', lambda x: 1 < x <= 2), ('Rigid\n(≤ 1 Å)', lambda x: x <= 1)]
rng = np.random.default_rng(0)

fig, ax = plt.subplots(figsize=(9, 5.2), dpi=200)
w = 0.26; x = np.arange(len(groups))
labels = []
for gi, (gname, sel) in enumerate(groups):
    s = [r for r in rows if sel(float(r['rmsd']))]
    labels.append(f'{gname}\nn = {len(s)}')
    for j, (key, _, col) in enumerate(SERIES):
        v = np.array([float(r[key]) for r in s])
        b = [np.median(rng.choice(v, len(v))) for _ in range(10000)]
        m, lo, hi = np.median(v), *np.percentile(b, [2.5, 97.5])
        xi = gi + (j - 1) * (w + 0.02)
        ax.bar(xi, m, width=w, color=col, lw=0, zorder=2, label=SERIES[j][1] if gi == 0 else None)
        ax.errorbar(xi, m, yerr=[[m - lo], [hi - m]], fmt='none', ecolor=T1, elinewidth=1, capsize=3, zorder=3)
        ax.text(xi, hi + 0.03, f'{m:.2f}', ha='center', va='bottom', fontsize=9.5, color=T1,
                weight='bold' if j == 1 else 'normal')
        print(gname.split()[0], len(s), key, f'{m:.2f} [{lo:.2f},{hi:.2f}]')
ax.set_xticks(x, labels, fontsize=10); ax.tick_params(axis='x', length=0)
ax.set_ylabel('Remaining Cα RMSD to apo (Å)')
ax.set_ylim(0, 1.85); ax.yaxis.grid(True, color=GRID, lw=.8); ax.set_axisbelow(True)
for sp in ('top', 'right', 'left'): ax.spines[sp].set_visible(False)
ax.spines['bottom'].set_color(GRID)
ax.set_title('Same 12 segments, different cut positions', loc='left', fontsize=13, weight='bold', color=T1, pad=30)
ax.text(0, 1.035, 'Docking Benchmark 5.5, 497 chains. Bars are medians, whiskers 95% bootstrap CI.',
        transform=ax.transAxes, fontsize=9, color=T2)
ax.legend(frameon=False, loc='upper right', fontsize=9.5)
fig.tight_layout(); fig.savefig('figs/fig2_preliminary.png', facecolor='white')
