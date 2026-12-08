"""Redraws the three figures of the JBHI manuscript from the summary numbers in results/README.md and
results/v2_results.md (plain matplotlib). Manuscript Fig. 1 = fig1_floor.png, Fig. 2 = fig3_update.png,
Fig. 3 = fig2_defer.png. Styling differs slightly from the submitted PNGs; the numbers are the same."""
from pathlib import Path
import matplotlib.pyplot as plt, matplotlib.ticker as mt
plt.rcParams.update({'font.size': 9, 'axes.labelsize': 9, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'legend.fontsize': 7, 'legend.frameon': False, 'axes.spines.top': False,
                     'axes.spines.right': False, 'savefig.dpi': 400, 'savefig.bbox': 'tight'})
OUT = Path(__file__).parent
C = {'Derma': '#D55E00', 'Path': '#0072B2', 'Blood': '#009E73', 'OrganA': '#CC79A7'}
cross = {'Derma': [.420, .387, .367], 'Path': [.270, .224, .186], 'Blood': [.093, .088, .085], 'OrganA': [.079, .064, .054]}
within = {'Derma': [.325, .256], 'Path': [.252, .202], 'Blood': [.063, .049], 'OrganA': [.070, .054]}
sd4 = {'Derma': .011, 'Path': .010, 'Blood': .006, 'OrganA': .003}
scal = {'Derma': ([876, 1752, 3503], [.449, .402, .367], [.053, .016, .011], [.323, .283, .256]),
        'Blood': ([1495, 2990, 5979], [.102, .083, .085], [.006, .009, .006], [.066, .059, .049])}
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={'wspace': 0.4})
for d, c in C.items():
    a.plot([1, 2, 4], cross[d], '-o', color=c, ms=4, lw=1.5)
    a.plot([1, 2], within[d], '--', color=c, lw=1, marker='o', mfc='white', ms=4)
    a.errorbar([4], [cross[d][2]], yerr=[sd4[d]], color=c, capsize=2, lw=1)
    a.text(4.3, cross[d][2], d, color=c, va='center', fontsize=8)
a.set_xscale('log', base=2); a.set_xticks([1, 2, 4]); a.xaxis.set_major_formatter(mt.FormatStrFormatter('%d'))
a.xaxis.set_minor_locator(mt.NullLocator()); a.set_xlim(0.85, 6.4); a.set_ylim(0, 0.47)
a.set_xlabel('Models averaged per ensemble (K)'); a.set_ylabel('Cases whose sets differ')
a.set_title('Ensembling leaves a floor', fontsize=9, loc='left')
a.plot([], [], 'k-o', ms=4, label='different training data'); a.plot([], [], 'k--o', mfc='white', ms=4, lw=1, label='same data, seeds only')
a.legend(loc='center right', bbox_to_anchor=(1.02, 0.66))
for d, (n, cr, sd, w) in scal.items():
    b.errorbar(n, cr, yerr=sd, fmt='-o', color=C[d], ms=4, lw=1.5, capsize=2)
    b.plot(n, w, '--o', color=C[d], mfc='white', ms=4, lw=1)
    b.text(n[-1] * 1.12, cr[-1], d, color=C[d], va='center', fontsize=8)
b.set_xscale('log'); b.xaxis.set_minor_locator(mt.NullLocator()); b.set_xticks([1000, 2000, 4000])
b.set_xticklabels(['1k', '2k', '4k']); b.set_xlim(700, 9500); b.set_ylim(0, 0.52)
b.set_xlabel('Training images per half'); b.set_ylabel('Cases whose sets differ'); b.set_title('More data shrinks it slowly', fontsize=9, loc='left')
for ax, l in ((a, 'a'), (b, 'b')): ax.text(-0.18, 1.02, l, transform=ax.transAxes, fontweight='bold')
fig.savefig(OUT / 'fig1_floor.png'); plt.close(fig)

fr = [0, 10, 20, 30, 50]
res = {'Derma': [.367, .313, .264, .225, .127], 'Path': [.186, .137, .096, .049, .016],
       'Blood': [.085, .039, .016, .007, .003], 'OrganA': [.054, .012, .001, .000, .000]}
cf = {'Derma': [.766, .804, .825, .850], 'Path': [.742, .792, .811, .840],
      'Blood': [.179, .539, .679, .804], 'OrganA': [.414, .579, .688, .805]}
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={'wspace': 0.4})
for d, c in C.items():
    a.plot(fr, res[d], '-o', color=c, ms=4, lw=1.5); b.plot(fr[1:], cf[d], '-o', color=c, ms=4, lw=1.5)
for d, y in zip(C, [.367, .186, .092, .045]): a.text(-3, y, d, color=C[d], ha='right', va='center', fontsize=8)
a.set_xlim(-24, 53); a.set_xticks(fr); a.set_ylim(-0.01, 0.40)
a.set_xlabel('Most uncertain cases deferred (%)'); a.set_ylabel('Kept cases whose sets differ'); a.set_title('Deferral restores stability', fontsize=9, loc='left')
b.axhline(0.9, color='0.5', ls=':', lw=1); b.text(51, 0.915, 'nominal 0.90', ha='right', fontsize=7, color='0.4')
b.set_xlim(7, 53); b.set_xticks(fr[1:]); b.set_ylim(0.1, 1.0)
b.set_xlabel('Most uncertain cases deferred (%)'); b.set_ylabel('Coverage of deferred cases'); b.set_title('Deferred cases are under-covered', fontsize=9, loc='left')
for ax, l in ((a, 'a'), (b, 'b')): ax.text(-0.18, 1.02, l, transform=ax.transAxes, fontweight='bold')
fig.savefig(OUT / 'fig2_defer.png'); plt.close(fig)

# Manuscript Fig. 2 (fig3_update.png)
# a: 224 px, ImageNet-pretrained ResNet-18, cross-half disagreement of 4-model ensembles at 90/95/98% coverage (v2 E1).
# b: HAM10000 lesion-level update: disagreement with the deployed old ensemble (K = 4, LAC, alpha 0.1; v2 E3/E4);
#    dashed = seed-only retraining on the old data; anchored = 0.5 x updated + 0.5 x old ensemble, recalibrated.
U = {'Derma': '#D55E00', 'Blood': '#009E73', 'upd': '#0072B2', 'anch': '#56B4E9'}
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={'wspace': 0.4})
cov = [90, 95, 98]
for d, y in (('Derma', [.194, .280, .361]), ('Blood', [.049, .032, .015])):
    a.plot(cov, y, '-o', color=U[d], ms=4, lw=1.5); a.text(98.4, y[-1], d + 'MNIST', color=U[d], va='center', fontsize=8)
a.set_xticks(cov); a.set_xticklabels(['90%', '95%', '98%']); a.set_xlim(89, 101.5); a.set_ylim(0, 0.42)
a.set_xlabel('Nominal coverage'); a.set_ylabel('Cases whose sets differ'); a.set_title('Stricter coverage, more disagreement', fontsize=9, loc='left')
x = [25, 50, 100]
b.plot(x, [.191, .195, .214], '-o', color=U['upd'], ms=4, lw=1.5)
b.plot(x, [.106, .116, .135], '-o', color=U['anch'], ms=4, lw=1.5)
b.axhline(.161, color=U['upd'], ls='--', lw=1); b.axhline(.088, color=U['anch'], ls='--', lw=1)
b.text(103, .214, 'update', color=U['upd'], va='center', fontsize=8)
b.text(103, .135, 'anchored\nupdate', color=U['anch'], va='center', fontsize=8)
b.text(24, .167, 'seed-only retrain', color=U['upd'], fontsize=7, va='bottom')
b.text(24, .072, 'seed-only, anchored', color=U['anch'], fontsize=7, va='top')
b.set_xticks(x); b.set_xticklabels(['+25%', '+50%', '+100%']); b.set_xlim(18, 128); b.set_ylim(0, 0.25)
b.set_xlabel('New lesions added at update'); b.set_ylabel('Cases whose sets change'); b.set_title('Routine updates change ~1 in 5 sets', fontsize=9, loc='left')
for ax, l in ((a, 'a'), (b, 'b')): ax.text(-0.18, 1.02, l, transform=ax.transAxes, fontweight='bold')
fig.savefig(OUT / 'fig3_update.png'); plt.close(fig)
