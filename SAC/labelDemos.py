# Relabels preference pairs by the summed advantage of a trained SAC agent, and compares the new
# labels with the current return-based ones.
#
#   python3 SAC/labelDemos.py -run SAC/runs/SAC_0.99_1              # uses sac.pt, dataset 190
#   python3 SAC/labelDemos.py -run SAC/runs/SAC_0.99_1 -ckpt sac_latest.pt -data 190
#
# Per demo step t (states s_t, demo actions a_t):
#   Q_t   = min(Q1, Q2)(s_t, a_t)                                  critic
#   V_t   = mean_{a'~π}[min Q(s_t, a') - α log π(a'|s_t)]          soft value, Monte Carlo
#   A_t   = reward_scale * (Q_t - V_t)                             annotator-reward units
# Segment score (the preferred demo is the one with the higher score):
#   score = Σ_t γ_label^t A_t,   γ_label = SAC's γ by default (-label_gamma to override)
# With γ_label = γ the sum telescopes to Σ γ^t r_t + γ^T V(s_T) - V(s_0) (up to transition
# noise), i.e. the regret preference model CPL assumes. Undiscounted sums of γ-advantages do not
# telescope cleanly; they're reported alongside for comparison.
#
# Sanity check: under max-entropy RL, A_t ≈ α log π_SAC(a_t|s_t) (scaled units). The script reports
# the per-step correlation between the critic advantage and α log π_SAC.
#
# Outputs (in <run>/labels/): train/testPreferences<data>_adv.pkl (same pair format as
# data/preferenceGen.py, plus pos_adv / neg_adv), demoAdvantages.pkl (per-demo arrays) and
# report.txt (printed comparison).

import os
import sys
import pickle
import argparse
from collections import Counter

import numpy as np
import torch

SAC_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SAC_DIR)
for p in (REPO_ROOT, SAC_DIR):
	if p not in sys.path:
		sys.path.insert(0, p)

from env.pointbot import addGreyFlag
from annotatorEnv import annotatorReward
from sacAgent import SAC


def demoKey(states, actions):
	return (np.asarray(states, dtype=np.float64).tobytes(), np.asarray(actions, dtype=np.float64).tobytes())


# per-step Q, V, advantage and α log π for one demo, all in annotator-reward units except logpi
@torch.no_grad()
def demoAdvantage(agent, states, actions, nSamples):
	T = len(actions)
	obs = torch.as_tensor(addGreyFlag(np.asarray(states)[:T]), dtype=torch.float32)
	act = torch.as_tensor(np.clip(np.asarray(actions, dtype=float), -1, 1), dtype=torch.float32)
	scale = agent.rewardScale
	q = agent.qMin(obs, act)
	v = agent.softValue(obs, nSamples)
	logpi = agent.actor.logProb(obs, act)
	return {
		'q': (q * scale).numpy(), 'v': (v * scale).numpy(), 'adv': ((q - v) * scale).numpy(),
		'alpha_logpi': (agent.alpha * logpi * scale).numpy(),
		'rewards': annotatorReward(np.asarray(states)[:T]),
	}


def rankCorr(x, y):
	rx = np.argsort(np.argsort(x))
	ry = np.argsort(np.argsort(y))
	return float(np.corrcoef(rx, ry)[0, 1])


def relabel(pairs, scores):
	newPairs, flips, ties = [], 0, 0
	oldCounts, newCounts = Counter(), Counter()
	oldPosType, newPosType = Counter(), Counter()
	for pr in pairs:
		sp = scores[demoKey(pr['pos_states'], pr['pos_actions'])]
		sn = scores[demoKey(pr['neg_states'], pr['neg_actions'])]
		oldCounts[(pr['pos_type'], pr['neg_type'])] += 1
		oldPosType[pr['pos_type']] += 1
		if sp == sn:
			ties += 1
			continue
		if sp > sn:
			new = dict(pr)
			new['pos_adv'], new['neg_adv'] = sp, sn
		else:
			flips += 1
			new = {}
			for k in ('states', 'actions', 'feature', 'reward', 'type'):
				new[f'pos_{k}'] = pr[f'neg_{k}']
				new[f'neg_{k}'] = pr[f'pos_{k}']
			new['pos_adv'], new['neg_adv'] = sn, sp
		newPairs.append(new)
		newCounts[(new['pos_type'], new['neg_type'])] += 1
		newPosType[new['pos_type']] += 1
	return newPairs, flips, ties, oldCounts, newCounts, oldPosType, newPosType


def main():
	parser = argparse.ArgumentParser()
	parser.add_argument('-run', required=True, help='SAC run dir, e.g. SAC/runs/SAC_0.99_1')
	parser.add_argument('-ckpt', default='sac.pt')
	parser.add_argument('-data', default='190', help='preference dataset id (trainPreferences<data>.pkl)')
	parser.add_argument('-label_gamma', type=float, default=None, help='default: SAC gamma')
	parser.add_argument('-samples', type=int, default=256, help='actions sampled per state for V')
	parser.add_argument('-seed', type=int, default=0)
	args = parser.parse_args()

	torch.manual_seed(args.seed)
	agent, cfg = SAC.load(os.path.join(args.run, args.ckpt))
	labelGamma = cfg['gamma'] if args.label_gamma is None else args.label_gamma
	outDir = os.path.join(args.run, 'labels')
	os.makedirs(outDir, exist_ok=True)

	lines = []
	def log(s=''):
		print(s)
		lines.append(s)

	splits = {
		'train': os.path.join(REPO_ROOT, 'data', 'trainingData', f'trainPreferences{args.data}.pkl'),
		'test':  os.path.join(REPO_ROOT, 'data', 'testingData', f'testPreferences{args.data}.pkl'),
	}
	log(f'SAC checkpoint: {os.path.join(args.run, args.ckpt)}  (γ_SAC = {cfg["gamma"]}, '
		f'α = {agent.alpha:.4f}, reward_scale = {agent.rewardScale})')
	log(f'label score: Σ_t {labelGamma}^t A_t   (V from {args.samples} sampled actions per state)')

	allDemoInfo = {}
	for split, path in splits.items():
		with open(path, 'rb') as f:
			pairs = pickle.load(f)

		# unique demos in this split
		demos = {}
		for pr in pairs:
			for side in ('pos', 'neg'):
				k = demoKey(pr[f'{side}_states'], pr[f'{side}_actions'])
				if k not in demos:
					demos[k] = {'states': np.asarray(pr[f'{side}_states']), 'actions': np.asarray(pr[f'{side}_actions']),
						'type': pr[f'{side}_type'], 'reward': pr[f'{side}_reward']}

		scores, scoresUndisc = {}, {}
		advAll, logpiAll = [], []
		for k, d in demos.items():
			info = demoAdvantage(agent, d['states'], d['actions'], args.samples)
			disc = labelGamma ** np.arange(len(info['adv']))
			d.update(info)
			d['score'] = float((disc * info['adv']).sum())
			d['score_undiscounted'] = float(info['adv'].sum())
			d['discounted_return'] = float((cfg['gamma'] ** np.arange(len(info['rewards'])) * info['rewards']).sum())
			scores[k] = d['score']
			scoresUndisc[k] = d['score_undiscounted']
			advAll.append(info['adv'])
			logpiAll.append(info['alpha_logpi'])
		allDemoInfo[split] = list(demos.values())

		newPairs, flips, ties, oldC, newC, oldPos, newPos = relabel(pairs, scores)
		_, flipsU, _, _, _, _, _ = relabel(pairs, scoresUndisc)

		log(f'\n=== {split}: {len(demos)} demos, {len(pairs)} pairs ===')
		log(f'  flipped vs return labels: {flips} ({100 * flips / len(pairs):.2f}%)   ties dropped: {ties}')
		log(f'  (undiscounted Σ A would flip {flipsU} ({100 * flipsU / len(pairs):.2f}%))')
		dv = list(demos.values())
		log(f'  rank corr per demo: annotator reward vs score {rankCorr([d["reward"] for d in dv], [d["score"] for d in dv]):.3f}, '
			f'discounted return vs score {rankCorr([d["discounted_return"] for d in dv], [d["score"] for d in dv]):.3f}')
		a, l = np.concatenate(advAll), np.concatenate(logpiAll)
		log(f'  sanity, per step: corr(A_critic, α log π_SAC) = {np.corrcoef(a, l)[0, 1]:.3f}   '
			f'mean A = {a.mean():.1f}, mean α log π = {l.mean():.1f}')

		log(f'  per-type mean score (mean annotator reward):')
		for t in sorted({d['type'] for d in dv}):
			ds = [d for d in dv if d['type'] == t]
			log(f'    type {t}: {np.mean([d["score"] for d in ds]):>10.1f}   ({np.mean([d["reward"] for d in ds]):>10.1f})   n={len(ds)}')

		log(f'  (pos_type, neg_type): return labels -> advantage labels')
		for key in sorted(set(oldC) | set(newC)):
			log(f'    {key}: {oldC[key]:>6} -> {newC[key]:>6}')
		log(f'  preferred-set share by type: ' + ', '.join(
			f'type {t}: {100 * oldPos[t] / len(pairs):.1f}% -> {100 * newPos[t] / max(len(newPairs), 1):.1f}%'
			for t in sorted(set(oldPos) | set(newPos))))

		prefix = 'train' if split == 'train' else 'test'
		outPath = os.path.join(outDir, f'{prefix}Preferences{args.data}_adv.pkl')
		with open(outPath, 'wb') as f:
			pickle.dump(newPairs, f)
		log(f'  saved -> {outPath}')

	with open(os.path.join(outDir, 'demoAdvantages.pkl'), 'wb') as f:
		pickle.dump(allDemoInfo, f)
	with open(os.path.join(outDir, 'report.txt'), 'w') as f:
		f.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
	main()
