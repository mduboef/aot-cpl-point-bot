# Visual + numeric check of a trained SAC agent against the demos, all under the annotator reward.
#
#   python3 SAC/plotSAC.py -run SAC/runs/SAC_0.99_1 [-n 50] [-ckpt sac.pt]
#
# Saves <run>/sac_check.png with three panels: deterministic rollouts (tanh(mean) action),
# stochastic rollouts (sampled actions, what the max-ent policy actually is), and the
# type 1 / 2 / 6 demos for reference. Prints per-step-return stats for each next to the demos'.

import os
import sys
import pickle
import argparse

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SAC_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SAC_DIR)
for p in (REPO_ROOT, SAC_DIR):
	if p not in sys.path:
		sys.path.insert(0, p)

from annotatorEnv import AnnotatorRewardEnv, annotatorReward, greyCount
from sacAgent import SAC
from plotRollouts import drawObstacles
from env.pointbot_const import START_POS, END_POS, OBSTACLE, MODE
from data.preferenceGen import pickTrajectory, extractTrajectory

DEMO_COLORS = {1: 'tab:blue', 2: 'tab:orange', 6: 'tab:green'}


def runRollouts(agent, env, n, deterministic):
	trajs = []
	for _ in range(n):
		obs = env.reset()
		states, ret, terminal, truncated = [env.state.copy()], 0.0, False, False
		while not (terminal or truncated):
			obs, r, terminal, truncated = env.step(agent.act(obs, deterministic=deterministic))
			ret += r
			states.append(env.state.copy())
		S = np.array(states)
		trajs.append({'states': S, 'return': ret, 'len': len(S) - 1,
			'grey': float(greyCount(S[:-1]).sum()), 'goal': float(terminal)})
	return trajs


def loadDemos(split, types):
	demos = []
	for t in types:
		typeDir = os.path.join(REPO_ROOT, 'data', split, str(t))
		for fname in sorted(os.listdir(typeDir)):
			if not fname.endswith('.pkl'):
				continue
			with open(os.path.join(typeDir, fname), 'rb') as f:
				data = pickle.load(f)
			label, prefix = pickTrajectory(data)
			if label is None:
				continue
			S, A, _ = extractTrajectory(data, prefix)
			T = len(A)
			demos.append({'type': t, 'states': S, 'return': float(annotatorReward(S[:T]).sum()), 'len': T,
				'grey': float(greyCount(S[:T]).sum()), 'goal': 1.0})
	return demos


def summary(name, trajs):
	r = np.array([t['return'] for t in trajs])
	print(f'  {name:<22} n={len(trajs):>3}  return {r.mean():>8.0f} ± {r.std():>5.0f}  (best {r.max():>7.0f}, worst {r.min():>7.0f})  '
		f'len {np.mean([t["len"] for t in trajs]):>5.1f}  grey {np.mean([t["grey"] for t in trajs]):>4.1f}  '
		f'goal {np.mean([t["goal"] for t in trajs]):.2f}')


def setupAx(ax, title):
	drawObstacles(ax)
	ax.scatter(*START_POS, c='green', s=100, zorder=6)
	ax.scatter(*END_POS, c='red', s=100, zorder=6)
	xs = [b.boundsx for b in OBSTACLE[MODE].obs]
	ys = [b.boundsy for b in OBSTACLE[MODE].obs]
	ax.set_xlim(min(x[0] for x in xs) - 15, max(max(x[1] for x in xs), END_POS[0]) + 15)
	ax.set_ylim(min(y[0] for y in ys) - 15, max(y[1] for y in ys) + 15)
	ax.set_aspect('equal')
	ax.grid(True, alpha=0.25)
	ax.set_title(title)


def main():
	parser = argparse.ArgumentParser()
	parser.add_argument('-run', required=True)
	parser.add_argument('-ckpt', default='sac.pt')
	parser.add_argument('-n', type=int, default=50)
	parser.add_argument('-seed', type=int, default=123)
	args = parser.parse_args()

	np.random.seed(args.seed)
	torch.manual_seed(args.seed)
	agent, cfg = SAC.load(os.path.join(args.run, args.ckpt))
	env = AnnotatorRewardEnv()
	det = runRollouts(agent, env, args.n, deterministic=True)
	sto = runRollouts(agent, env, args.n, deterministic=False)
	demos = loadDemos('trainingData', (1, 2, 6))

	print(f'{args.run}/{args.ckpt}  (annotator per-step return, undiscounted)')
	summary('SAC deterministic', det)
	summary('SAC stochastic', sto)
	for t in (1, 2, 6):
		summary(f'train demos type {t}', [d for d in demos if d['type'] == t])

	fig, axes = plt.subplots(1, 3, figsize=(21, 8))
	for ax, trajs, title in ((axes[0], det, 'SAC deterministic'), (axes[1], sto, 'SAC stochastic')):
		setupAx(ax, f'{title} ({len(trajs)} rollouts, mean return {np.mean([t["return"] for t in trajs]):.0f})')
		for t in trajs:
			ax.plot(t['states'][:, 0], t['states'][:, 2], color='tab:purple', alpha=0.5, lw=1.2)
	setupAx(axes[2], 'Training demos (types 1 / 2 / 6)')
	for d in demos:
		axes[2].plot(d['states'][:, 0], d['states'][:, 2], color=DEMO_COLORS[d['type']], alpha=0.5, lw=1)
	for t, c in DEMO_COLORS.items():
		axes[2].plot([], [], color=c, label=f'type {t}')
	axes[2].legend(loc='upper right')
	plt.tight_layout()
	out = os.path.join(args.run, 'sac_check.png')
	plt.savefig(out, dpi=110, bbox_inches='tight')
	print(f'saved -> {out}')


if __name__ == '__main__':
	main()
