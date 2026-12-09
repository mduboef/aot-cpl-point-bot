# Trains SAC on PointBot with the annotator reward, to get Q / V for advantage-based labels.
#
#   python3 SAC/trainSAC.py                      # config SAC/sac.yaml
#   python3 SAC/trainSAC.py -gamma 0.999 -steps 500000 -seed 1
#
# Outputs go to SAC/runs/SAC_<gamma>_<N>/: sac.pt (final), sac_latest.pt (last eval), the config
# used, eval_log.json, rollouts.png and TensorBoard events. Label demos with SAC/labelDemos.py.

import os
import sys
import json
import time
import pickle
import argparse

import numpy as np
import torch
import yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from torch.utils.tensorboard import SummaryWriter

SAC_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SAC_DIR)
for p in (REPO_ROOT, SAC_DIR):
	if p not in sys.path:
		sys.path.insert(0, p)

from annotatorEnv import AnnotatorRewardEnv, demoTransitions, greyCount
from sacAgent import SAC, ReplayBuffer
from data.preferenceGen import pickTrajectory, extractTrajectory
from plotRollouts import plotDemos


def getRunDir(gamma):
	n = 1
	while True:
		runDir = os.path.join(SAC_DIR, 'runs', f'SAC_{gamma}_{n}')
		try:
			os.makedirs(runDir)
			return runDir
		except FileExistsError:
			n += 1


# loads every Good/Optimal demo of the given types from both splits as (states, actions)
def loadAllDemos(types):
	demos = []
	for split in ('trainingData', 'testingData'):
		for t in types:
			typeDir = os.path.join(REPO_ROOT, 'data', split, str(t))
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
				states, actions, _ = extractTrajectory(data, prefix)
				demos.append((states, actions))
	return demos


# deterministic rollouts; returns stats and raw trajectories (for plotting)
def evaluate(agent, env, nRollouts):
	returns, lengths, greys, goals, trajs = [], [], [], [], []
	for _ in range(nRollouts):
		obs = env.reset()
		states, actions, ret, terminal, truncated = [env.state.copy()], [], 0.0, False, False
		while not (terminal or truncated):
			a = agent.act(obs, deterministic=True)
			obs, r, terminal, truncated = env.step(a)
			ret += r
			states.append(env.state.copy())
			actions.append(a)
		S = np.array(states)
		returns.append(ret)
		lengths.append(len(actions))
		greys.append(float(greyCount(S[:-1]).sum()))
		goals.append(float(terminal))
		trajs.append({'Good_states': S, 'Good_actions': np.array(actions)})
	stats = {
		'return': float(np.mean(returns)), 'return_std': float(np.std(returns)),
		'length': float(np.mean(lengths)), 'grey_steps': float(np.mean(greys)),
		'goal_rate': float(np.mean(goals)),
	}
	return stats, trajs


def main():
	parser = argparse.ArgumentParser()
	parser.add_argument('-config', default=os.path.join(SAC_DIR, 'sac.yaml'))
	parser.add_argument('-gamma', type=float, default=None)
	parser.add_argument('-steps', type=int, default=None)
	parser.add_argument('-seed', type=int, default=None)
	args = parser.parse_args()

	with open(args.config) as f:
		cfg = yaml.safe_load(f)
	if args.gamma is not None:
		cfg['gamma'] = args.gamma
	if args.steps is not None:
		cfg['total_steps'] = args.steps
	if args.seed is not None:
		cfg['seed'] = args.seed

	np.random.seed(cfg['seed'])
	torch.manual_seed(cfg['seed'])
	torch.set_num_threads(cfg.get('torch_threads', 4))

	env = AnnotatorRewardEnv()
	evalEnv = AnnotatorRewardEnv()
	obsDim = env.observation_space.shape[0]
	actDim = env.action_space.shape[0]
	agent = SAC(obsDim, actDim, cfg)
	buffer = ReplayBuffer(obsDim, actDim, cfg['buffer_size'])
	scale = cfg['reward_scale']

	runDir = getRunDir(cfg['gamma'])
	with open(os.path.join(runDir, 'sac.yaml'), 'w') as f:
		yaml.safe_dump(cfg, f, sort_keys=False)
	writer = SummaryWriter(log_dir=runDir)
	print(f'run dir: {runDir}')

	# demo transitions either go into the main buffer (demo_batch_fraction = 0) or into their own
	# buffer that supplies a fixed share of every batch, so the critic keeps fitting the demo routes
	# (types 2 / 6) instead of having them diluted by SAC's own type 1 experience
	demoBuffer = None
	demoFrac = cfg.get('demo_batch_fraction', 0.0)
	if cfg.get('seed_with_demos', False):
		demos = loadAllDemos(cfg['demo_types'])
		nTrans = sum(len(a) for _, a in demos)
		target = buffer
		if demoFrac > 0:
			demoBuffer = ReplayBuffer(obsDim, actDim, nTrans)
			target = demoBuffer
		for states, actions in demos:
			O, A, R, O2, D = demoTransitions(states, actions)
			target.addBatch(O, A, R / scale, O2, D)
		where = f'own buffer, {100 * demoFrac:.0f}% of every batch' if demoBuffer else 'main replay buffer'
		print(f'loaded {len(demos)} demos ({nTrans} transitions) into the {where}')
	nDemo = int(round(cfg['batch_size'] * demoFrac)) if demoBuffer else 0

	def sampleBatch():
		if not nDemo:
			return buffer.sample(cfg['batch_size'])
		a, b = buffer.sample(cfg['batch_size'] - nDemo), demoBuffer.sample(nDemo)
		return tuple(torch.cat([x, y]) for x, y in zip(a, b))

	evalLog = []
	obs = env.reset()
	epRet, epLen = 0.0, 0
	recentReturns = []
	t0 = time.time()
	info = {}
	for step in range(1, cfg['total_steps'] + 1):
		if step <= cfg['random_steps']:
			a = np.random.uniform(-1, 1, size=actDim)
		else:
			a = agent.act(obs)
		obs2, r, terminal, truncated = env.step(a)
		buffer.add(obs, a, r / scale, obs2, float(terminal))
		obs = obs2
		epRet += r
		epLen += 1
		if terminal or truncated:
			recentReturns.append(epRet)
			writer.add_scalar('train/episode_return', epRet, step)
			writer.add_scalar('train/episode_length', epLen, step)
			obs = env.reset()
			epRet, epLen = 0.0, 0

		if step >= cfg['update_after'] and step % cfg['update_every'] == 0:
			for _ in range(cfg['update_every']):
				info = agent.update(sampleBatch())

		if step % cfg['log_interval'] == 0 and info:
			for k, v in info.items():
				writer.add_scalar(k, v, step)
			avgRet = np.mean(recentReturns[-20:]) if recentReturns else float('nan')
			print(f'step {step:>7}  ep_return(last 20) {avgRet:>9.0f}  q {info["q/mean"]:>8.2f}  '
				f'alpha {info["alpha"]:.4f}  entropy {info["entropy"]:>6.2f}  ({time.time() - t0:.0f}s)')

		if step % cfg['eval_interval'] == 0:
			stats, _ = evaluate(agent, evalEnv, cfg['n_eval_rollouts'])
			stats['step'] = step
			evalLog.append(stats)
			for k, v in stats.items():
				if k != 'step':
					writer.add_scalar(f'eval/{k}', v, step)
			print(f'  eval @ {step}: return {stats["return"]:.0f}  goal {stats["goal_rate"]:.2f}  '
				f'len {stats["length"]:.1f}  grey {stats["grey_steps"]:.1f}')
			agent.save(os.path.join(runDir, 'sac_latest.pt'), cfg, obsDim, actDim)
			with open(os.path.join(runDir, 'eval_log.json'), 'w') as f:
				json.dump(evalLog, f, indent=2)

	agent.save(os.path.join(runDir, 'sac.pt'), cfg, obsDim, actDim)
	stats, trajs = evaluate(agent, evalEnv, 25)
	print(f'final eval (25 deterministic rollouts): {stats}')
	with open(os.path.join(runDir, 'final_eval.json'), 'w') as f:
		json.dump(stats, f, indent=2)
	fig, ax = plt.subplots(figsize=(9, 9))
	plotDemos(ax, [(str(i + 1), tr) for i, tr in enumerate(trajs)], 'SAC Rollouts (deterministic)')
	plt.tight_layout()
	plt.savefig(os.path.join(runDir, 'rollouts.png'), dpi=150, bbox_inches='tight')
	plt.close(fig)
	writer.close()
	print(f'saved -> {runDir}')


if __name__ == '__main__':
	main()
