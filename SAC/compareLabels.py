# How do the advantage labels change the picture, especially for type 2 vs type 1?
#
#   python3 SAC/compareLabels.py            # train split
#   python3 SAC/compareLabels.py -split test
#
# Scores every demo three ways, with the same code data/preferenceGen.py uses to label pairs:
#   return γ=1     : -(190 * grey + cumDist)          (original labels)
#   return γ=0.99  : Σ 0.99^t r_t
#   advantage γ=0.99: Σ 0.99^t A_t, mean over the SAC runs in preferenceGen.SAC_RUNS (and each run alone)
# All three are in annotator-reward units, so they share one y-axis.
#
# Key number: the type 2 vs type 1 win rate = fraction of all (type 1, type 2) demo pairs in which the
# type 2 demo scores higher. ~50% means the two strategies are equally good under that labelling.
#
# Outputs to SAC/labelComparison/: <split>.png, <split>_demos.csv (per-demo scores and ranks), <split>.txt

import os
import sys
import argparse

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SAC_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SAC_DIR)
for p in (REPO_ROOT, SAC_DIR):
	if p not in sys.path:
		sys.path.insert(0, p)

from data import preferenceGen as pg

TYPE_COLORS = {1: '#257de0', 2: '#f47230', 6: '#00b894'}   # categorical slots 1-3


def winRate(scores, types, a, b):
	# fraction of (type a, type b) pairs where the type-a demo scores higher
	sa, sb = scores[types == a], scores[types == b]
	return float((sa[:, None] > sb[None, :]).mean())


def main():
	parser = argparse.ArgumentParser()
	parser.add_argument('-split', choices=['train', 'test'], default='train')
	parser.add_argument('-gamma', type=float, default=0.99)
	args = parser.parse_args()
	splitDir = 'trainingData' if args.split == 'train' else 'testingData'
	outDir = os.path.join(SAC_DIR, 'labelComparison')
	os.makedirs(outDir, exist_ok=True)

	items = pg.loadDemos(os.path.join(REPO_ROOT, 'data'), splitDir)
	types = np.array([it['type'] for it in items])
	schemes = {}
	pg.scoreItems(items, 'return', 1.0)
	schemes['return γ=1 (original)'] = np.array([it['score'] for it in items])
	pg.scoreItems(items, 'return', args.gamma)
	schemes[f'return γ={args.gamma:g}'] = np.array([it['score'] for it in items])
	perRun = pg.scoreItems(items, 'advantage', args.gamma)
	schemes[f'advantage γ={args.gamma:g} (SAC mean)'] = np.mean(perRun, axis=0)
	runSchemes = {f'  advantage, {os.path.basename(r)} only': s for r, s in zip(pg.SAC_RUNS, perRun)}

	lines = []
	def log(s=''):
		print(s)
		lines.append(s)

	log(f'{args.split} split: {len(items)} demos ' + ', '.join(f'type {t}: {(types == t).sum()}' for t in (1, 2, 6)))
	log(f'\n{"labelling":<38} {"P(2 beats 1)":>13} {"P(6 beats 1)":>13} {"P(6 beats 2)":>13}   '
		f'{"median gap 2-1":>14} {"median gap 6-1":>14}')
	for name, s in list(schemes.items()) + list(runSchemes.items()):
		med = {t: np.median(s[types == t]) for t in (1, 2, 6)}
		log(f'{name:<38} {100 * winRate(s, types, 2, 1):>12.1f}% {100 * winRate(s, types, 6, 1):>12.1f}% '
			f'{100 * winRate(s, types, 6, 2):>12.1f}%   {med[2] - med[1]:>14.0f} {med[6] - med[1]:>14.0f}')

	# where each type 2 demo ranks among the type 1 + 2 demos (percentile, 100 = best) under each labelling
	log('\ntype 2 demos: percentile rank among type 1+2 demos (100 = best)')
	log(f'  {"demo":<34}' + ''.join(f'{n.split(" (")[0]:>22}' for n in schemes))
	mask12 = (types == 1) | (types == 2)
	for i in np.where(types == 2)[0]:
		row = ''
		for s in schemes.values():
			pct = 100 * (s[mask12] < s[i]).sum() / (mask12.sum() - 1)
			row += f'{pct:>21.0f}%'
		log(f'  {items[i]["fname"]:<34}{row}')

	with open(os.path.join(outDir, f'{args.split}.txt'), 'w') as f:
		f.write('\n'.join(lines) + '\n')

	# per-demo CSV
	names = list(schemes) + [n.strip() for n in runSchemes]
	allScores = list(schemes.values()) + list(runSchemes.values())
	with open(os.path.join(outDir, f'{args.split}_demos.csv'), 'w') as f:
		f.write('fname,type,' + ','.join(f'"{n}","rank: {n}"' for n in names) + '\n')
		ranks = [len(s) - np.argsort(np.argsort(s)) for s in allScores]   # 1 = best
		for i, it in enumerate(items):
			f.write(f'{it["fname"]},{it["type"]},' + ','.join(f'{s[i]:.1f},{r[i]}' for s, r in zip(allScores, ranks)) + '\n')

	# figure: one strip plot per labelling (score minus median type-1 score, shared y), plus scatter
	rng = np.random.default_rng(0)
	fig, axes = plt.subplots(1, 4, figsize=(22, 6.5), gridspec_kw={'width_ratios': [1, 1, 1, 1.3]})
	stripAxes = axes[:3]
	for ax, (name, s) in zip(stripAxes, schemes.items()):
		ref = np.median(s[types == 1])
		for k, t in enumerate((1, 2, 6)):
			y = s[types == t] - ref
			x = k + rng.uniform(-0.18, 0.18, size=len(y))
			ax.scatter(x, y, s=22, color=TYPE_COLORS[t], alpha=0.75, edgecolors='white', linewidths=0.6, zorder=3)
			ax.hlines(np.median(y), k - 0.3, k + 0.3, color='#333333', lw=2, zorder=4)
		ax.axhline(0, color='#999999', lw=0.8, zorder=1)
		ax.set_xticks([0, 1, 2], ['type 1', 'type 2', 'type 6'])
		ax.set_title(f'{name}\nP(type 2 beats type 1) = {100 * winRate(s, types, 2, 1):.0f}%', fontsize=11)
		ax.grid(axis='y', alpha=0.25)
		for side in ('top', 'right'):
			ax.spines[side].set_visible(False)
	lo = min(ax.get_ylim()[0] for ax in stripAxes)
	hi = max(ax.get_ylim()[1] for ax in stripAxes)
	for ax in stripAxes:
		ax.set_ylim(lo, hi)
	stripAxes[0].set_ylabel('demo score − median type 1 score  (annotator reward units, higher = preferred)')

	ax = axes[3]
	adv = list(schemes.values())[2]
	ret = list(schemes.values())[0]
	for t in (1, 2, 6):
		m = types == t
		ax.scatter(ret[m], adv[m], s=26, color=TYPE_COLORS[t], alpha=0.8, edgecolors='white', linewidths=0.6, label=f'type {t}', zorder=3)
	ax.set_xlabel('return γ=1 (original label score)')
	ax.set_ylabel(f'advantage γ={args.gamma:g} (SAC mean)')
	ax.set_title('Per-demo: original vs advantage score', fontsize=11)
	ax.legend(frameon=False)
	ax.grid(alpha=0.25)
	for side in ('top', 'right'):
		ax.spines[side].set_visible(False)

	fig.suptitle(f'{args.split} demos: label scores by strategy type (black bar = type median)', fontsize=13)
	plt.tight_layout()
	out = os.path.join(outDir, f'{args.split}.png')
	plt.savefig(out, dpi=110, bbox_inches='tight')
	print(f'\nsaved -> {out}, {args.split}_demos.csv, {args.split}.txt')


if __name__ == '__main__':
	main()
