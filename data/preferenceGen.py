import os
import sys
import pickle
import argparse
import itertools
import numpy as np

# single-annotator reward on RAW (unnormalized) features (from env/pointbot.py augmentFeature):
#   feature[0] = grey_steps      (timesteps inside an obstacle)
#   feature[1] = white_steps     (timesteps in free space)  -- unused, weight 0
#   feature[2] = cumulative_dist (sum of ||state - GOAL|| over the trajectory)
#
# reward(sigma) = -(GREY_WEIGHT * grey_steps + DIST_WEIGHT * cumulative_dist)
# the ratio GREY_WEIGHT / DIST_WEIGHT ~= 160 lands the around/mid/through corridors
# (demo types 1/2/3) within ~5% of each other while types 4/5 are clearly worse and rejected.

WHITE_WEIGHT = 0.0
GREY_WEIGHT = 190.0
DIST_WEIGHT = 1.0

# pairing modes:
#   NONDOMINANT_TYPES non-empty -> pairs only across the two groups (dominant x non-dominant)
#   NONDOMINANT_TYPES empty     -> every unordered pair of distinct demos among DOMINANT_TYPES,
#                                  including same-type pairs (1&1, 1&2, ..., 6&6)
DOMINANT_TYPES    = {1, 2, 6}
NONDOMINANT_TYPES = set()

# only load the corridor types that participate in pairing
DEMO_TYPES = sorted(set(DOMINANT_TYPES) | set(NONDOMINANT_TYPES))

# preference labels: which demo of a pair is preferred is decided by its segment score
#   'return'    -> score = Σ_t GAMMA^t r_t with the annotator's per-step reward
#                  r_t = -(GREY_WEIGHT * grey(s_t) + DIST_WEIGHT * dist(s_t)).
#                  GAMMA = 1 uses reward(feature) exactly, i.e. the original labels.
#   'advantage' -> score = Σ_t GAMMA^t A(s_t, a_t), A = Q - V from the trained SAC critic(s) in
#                  SAC_RUNS (averaged over runs to reduce critic noise). This is CPL's regret
#                  preference model; GAMMA must equal the γ SAC was trained with.
# Both can be overridden on the command line:
#   python3 data/preferenceGen.py                                  # return labels, γ = 1
#   python3 data/preferenceGen.py -labels advantage -gamma 0.99    # SAC advantage labels
#   python3 data/preferenceGen.py -labels return -gamma 0.99       # discounted return labels
# Outputs: trainPreferences190.pkl for (return, γ = 1); otherwise a suffix names the labels,
# e.g. trainPreferences190_adv0.99.pkl  ->  train with  python3 train.py ... -data 190_adv0.99
LABEL_MODE = 'return'
GAMMA      = 1.0
SAC_RUNS   = ['SAC/runs/SAC_1.0_1', 'SAC/runs/SAC_1.0_2']   # relative to the repo root
SAC_CKPT   = 'sac.pt'
V_SAMPLES  = 256        # actions sampled per state to estimate the soft value V(s)


# single-annotator reward on raw features; white_steps gets no weight
def reward(feature):
	greySteps, whiteSteps, cumDist = feature
	return -(GREY_WEIGHT * greySteps + DIST_WEIGHT * cumDist)


# trims a labeled trajectory so actions has length T and states has length T+1
def extractTrajectory(data, prefix):
	states  = data[f'{prefix}states']
	actions = data[f'{prefix}actions']
	feature = data[f'{prefix}feature']
	T = len(actions)
	trimmedStates  = np.array(states[:T + 1])  # (T+1, 4)
	trimmedActions = np.array(actions)          # (T, 2)
	return trimmedStates, trimmedActions, feature


# returns the label and key prefix to keep for one pkl; Bad demos are dropped
# Optimal demos are single-trajectory (plain keys); Good demos are the Good half of a Good/Bad pair
def pickTrajectory(data):
	if 'feature' in data:
		return 'Optimal', ''
	if 'Good_feature' in data:
		return 'Good', 'Good_'
	return None, None


# loads every Good and Optimal demo across all corridor folders for one split
# split dir is 'trainingData' or 'testingData'; Bad demos are ignored
# returns one flat pool of items, each tagged with its source corridor type, label and reward
def loadDemos(dataDir, splitDir):
	items = []
	for typeIdx in DEMO_TYPES:
		typeDir = os.path.join(dataDir, splitDir, str(typeIdx))
		if not os.path.isdir(typeDir):
			continue
		for fname in sorted(os.listdir(typeDir)):
			if not fname.endswith('.pkl'):
				continue
			with open(os.path.join(typeDir, fname), 'rb') as f:
				data = pickle.load(f)
			label, prefix = pickTrajectory(data)
			if label is None:
				continue
			states, actions, feature = extractTrajectory(data, prefix)
			items.append({
				'fname':   fname,
				'type':    typeIdx,
				'label':   label,
				'states':  states,
				'actions': actions,
				'feature': feature,
				'reward':  reward(feature),
			})
	return items


# puts each item's label score in item['score'] (see LABEL_MODE above). returns, for advantage
# labels with more than one SAC run, each run's scores so the caller can report their agreement.
def scoreItems(items, labelMode, gamma, sacRuns=SAC_RUNS):
	repoRoot = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
	sacDir = os.path.join(repoRoot, 'SAC')
	for p in (repoRoot, sacDir):
		if p not in sys.path:
			sys.path.insert(0, p)

	if labelMode == 'return':
		for it in items:
			if gamma == 1.0:
				it['score'] = it['reward']  # exactly the original labels
			else:
				from annotatorEnv import annotatorReward
				T = len(it['actions'])
				it['score'] = float((gamma ** np.arange(T) * annotatorReward(it['states'][:T])).sum())
		return None

	if labelMode != 'advantage':
		raise ValueError(f"unknown label mode {labelMode!r}; use 'return' or 'advantage'")

	import torch
	from sacAgent import SAC
	from labelDemos import demoAdvantage
	perRun = []
	for run in sacRuns:
		agent, cfg = SAC.load(os.path.join(repoRoot, run, SAC_CKPT))
		if abs(cfg['gamma'] - gamma) > 1e-12:
			raise ValueError(f'advantage labels need GAMMA = the SAC discount: {run} was trained with '
				f'γ = {cfg["gamma"]}, got GAMMA = {gamma}')
		torch.manual_seed(0)
		scores = []
		for it in items:
			adv = demoAdvantage(agent, it['states'], it['actions'], V_SAMPLES)['adv']
			scores.append(float((gamma ** np.arange(len(adv)) * adv).sum()))
		perRun.append(np.array(scores))
		print(f'  scored {len(items)} demos with {run}')
	mean = np.mean(perRun, axis=0)
	for it, s in zip(items, mean):
		it['score'] = float(s)
	return perRun


# builds hard-labeled preference pairs; the demo with the higher label score (item['score'], see
# scoreItems) is the preferred (pos) one, so a non-dominant demo can win. exact ties are skipped.
#   NONDOMINANT_TYPES non-empty -> every dominant demo x every non-dominant demo
#   NONDOMINANT_TYPES empty     -> every unordered pair of distinct dominant demos (each once)
def generatePairs(items):
	dominant    = [it for it in items if it['type'] in DOMINANT_TYPES]
	nonDominant = [it for it in items if it['type'] in NONDOMINANT_TYPES]
	if NONDOMINANT_TYPES:
		candidates = itertools.product(dominant, nonDominant)
	else:
		candidates = itertools.combinations(dominant, 2)

	pairs = []
	for a, b in candidates:
		if a is b:
			continue  # never pair a demo with itself (possible if the groups overlap)
		if a['score'] > b['score']:
			posItem, negItem = a, b
		elif b['score'] > a['score']:
			posItem, negItem = b, a
		else:
			continue  # skip exact ties

		pairs.append({
			'pos_states':  posItem['states'],
			'pos_actions': posItem['actions'],
			'pos_feature': posItem['feature'],
			'pos_reward':  posItem['reward'],
			'pos_type':    posItem['type'],
			'neg_states':  negItem['states'],
			'neg_actions': negItem['actions'],
			'neg_feature': negItem['feature'],
			'neg_reward':  negItem['reward'],
			'neg_type':    negItem['type'],
		})
		# the label score is stored only when it differs from the annotator reward
		if posItem['score'] is not posItem['reward']:
			pairs[-1]['pos_score'] = posItem['score']
			pairs[-1]['neg_score'] = negItem['score']
	return pairs


# prints the per-corridor reward structure so the near-optimal trio (types 1/2/3) and the
# always-rejected tail (types 4/5) are visible before any training consumes the data
def reportCorridors(items, split):
	byType = {}
	for it in items:
		byType.setdefault(it['type'], []).append(-it['reward'])  # cost = -reward, lower is better

	globalMin = min(min(costs) for costs in byType.values())
	print(f'\n=== {split} corridor structure (best cost = {globalMin:.0f}) ===')
	print(f'  {"type":>4} {"demos":>6} {"bestCost":>10} {"%aboveBest":>11}')
	for t in sorted(byType):
		best = min(byType[t])
		pct  = 100 * (best / globalMin - 1)
		print(f'  {t:>4} {len(byType[t]):>6} {best:>10.0f} {pct:>10.1f}%')


# file-name suffix for a label setting: '' for the original (return, γ = 1) labels
def labelSuffix(labelMode, gamma):
	if labelMode == 'return' and gamma == 1.0:
		return ''
	return f'_{"adv" if labelMode == "advantage" else "ret"}{gamma:g}'


# how the labels split up: (pos_type, neg_type) counts and each type's share of the preferred set
def reportLabels(pairs):
	from collections import Counter
	byPair = Counter((p['pos_type'], p['neg_type']) for p in pairs)
	byPos = Counter(p['pos_type'] for p in pairs)
	print('  (pos_type, neg_type) counts: ' + ', '.join(f'{k}: {v}' for k, v in sorted(byPair.items())))
	print('  preferred-set share: ' + ', '.join(
		f'type {t}: {100 * v / len(pairs):.1f}%' for t, v in sorted(byPos.items())))


def main():
	parser = argparse.ArgumentParser()
	parser.add_argument('-labels', choices=['return', 'advantage'], default=LABEL_MODE)
	parser.add_argument('-gamma', type=float, default=GAMMA)
	args = parser.parse_args()

	dataDir = os.path.dirname(os.path.abspath(__file__))
	suffix = labelSuffix(args.labels, args.gamma)
	print(f'labels: {args.labels}, γ = {args.gamma}'
		+ (f', SAC runs: {SAC_RUNS}' if args.labels == 'advantage' else ''))

	# (split label, source dir under dataDir, output preference filename)
	splits = [
		('train', 'trainingData', f'trainPreferences{int(GREY_WEIGHT)}{suffix}.pkl'),
		('test',  'testingData',  f'testPreferences{int(GREY_WEIGHT)}{suffix}.pkl'),
	]

	for split, splitDir, outName in splits:
		items = loadDemos(dataDir, splitDir)
		perRun = scoreItems(items, args.labels, args.gamma)
		pairs = generatePairs(items)

		reportCorridors(items, split)
		print(f'{split}: {len(items)} demos -> {len(pairs)} pairs')
		reportLabels(pairs)

		# labels that disagree with the original return labels, and (with several SAC runs)
		# pairs on which the runs' critics disagree: a gauge of how much is critic noise
		if suffix:
			flips = sum((p['pos_reward'] < p['neg_reward']) for p in pairs)
			print(f'  differs from return (γ = 1) labels on {flips} pairs ({100 * flips / len(pairs):.1f}%)')
		if perRun is not None and len(perRun) > 1:
			idx = {id(it): i for i, it in enumerate(items)}
			dominant = [it for it in items if it['type'] in DOMINANT_TYPES]
			cands = (itertools.product(dominant, [it for it in items if it['type'] in NONDOMINANT_TYPES])
				if NONDOMINANT_TYPES else itertools.combinations(dominant, 2))
			nDis = sum(len({bool(s[idx[id(a)]] > s[idx[id(b)]]) for s in perRun}) > 1 for a, b in cands)
			print(f'  SAC runs disagree with each other on {nDis} pairs ({100 * nDis / len(pairs):.1f}%)')

		savePath = os.path.join(dataDir, splitDir, outName)
		with open(savePath, 'wb') as f:
			pickle.dump(pairs, f)
		print(f'saved -> {savePath}')


if __name__ == '__main__':
	main()
