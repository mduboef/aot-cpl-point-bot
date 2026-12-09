# Soft Actor-Critic (Haarnoja et al. 2018, with automatic temperature tuning) for PointBot.
#
# Actor: tanh-squashed Gaussian, so actions land in [-1, 1] = [-MAX_FORCE, MAX_FORCE] exactly and
# log π includes the tanh change-of-variables correction.
# Critic: twin Q networks with Polyak-averaged targets. There is no separate V network; the soft
# value is V(s) = E_{a~π}[min(Q1, Q2)(s, a) - α log π(a|s)] (see softValue).
#
# Rewards are divided by reward_scale before training, so Q, V and α live in scaled units;
# multiply Q - V by reward_scale to get advantages in annotator-reward units.

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LOG_STD_MIN, LOG_STD_MAX = -20.0, 2.0
ACTION_EPS = 1e-6

# fixed input scaling for (x, vx, y, vy, in_grey): positions span ~[-250, 20], velocities ~[-5, 5]
OBS_SCALE = [100.0, 5.0, 100.0, 5.0, 1.0]


def mlp(sizes, activation=nn.ReLU, outputActivation=nn.Identity):
	layers = []
	for j in range(len(sizes) - 1):
		act = activation if j < len(sizes) - 2 else outputActivation
		layers += [nn.Linear(sizes[j], sizes[j + 1]), act()]
	return nn.Sequential(*layers)


class ObsNorm(nn.Module):
	def __init__(self, obsDim):
		super().__init__()
		self.register_buffer('scale', torch.as_tensor(OBS_SCALE[:obsDim], dtype=torch.float32))

	def forward(self, obs):
		return obs / self.scale


class SquashedGaussianActor(nn.Module):
	def __init__(self, obsDim, actDim, hiddenSizes):
		super().__init__()
		self.norm = ObsNorm(obsDim)
		self.net = mlp([obsDim] + list(hiddenSizes), outputActivation=nn.ReLU)
		self.muLayer = nn.Linear(hiddenSizes[-1], actDim)
		self.logStdLayer = nn.Linear(hiddenSizes[-1], actDim)

	def _dist(self, obs):
		h = self.net(self.norm(obs))
		mu = self.muLayer(h)
		logStd = torch.clamp(self.logStdLayer(h), LOG_STD_MIN, LOG_STD_MAX)
		return mu, logStd.exp()

	@staticmethod
	def _squashCorrection(u):
		# log |d tanh(u)/du| summed over action dims, in the numerically stable form
		return (2 * (math.log(2) - u - F.softplus(-2 * u))).sum(-1)

	# sample (reparameterized) actions and their log-probs; deterministic=True returns tanh(mu)
	def forward(self, obs, deterministic=False, withLogProb=True):
		mu, std = self._dist(obs)
		base = torch.distributions.Normal(mu, std)
		u = mu if deterministic else base.rsample()
		a = torch.tanh(u)
		logp = None
		if withLogProb:
			logp = base.log_prob(u).sum(-1) - self._squashCorrection(u)
		return a, logp

	# log π(a|s) for given actions in [-1, 1] (e.g. demo actions); clipped just inside the bounds
	def logProb(self, obs, act):
		mu, std = self._dist(obs)
		a = torch.clamp(act, -1 + ACTION_EPS, 1 - ACTION_EPS)
		u = torch.atanh(a)
		base = torch.distributions.Normal(mu, std)
		return base.log_prob(u).sum(-1) - self._squashCorrection(u)


class QFunction(nn.Module):
	def __init__(self, obsDim, actDim, hiddenSizes):
		super().__init__()
		self.norm = ObsNorm(obsDim)
		self.q = mlp([obsDim + actDim] + list(hiddenSizes) + [1])

	def forward(self, obs, act):
		return self.q(torch.cat([self.norm(obs), act], dim=-1)).squeeze(-1)


class ReplayBuffer:
	def __init__(self, obsDim, actDim, size):
		self.obs = np.zeros((size, obsDim), dtype=np.float32)
		self.obs2 = np.zeros((size, obsDim), dtype=np.float32)
		self.act = np.zeros((size, actDim), dtype=np.float32)
		self.rew = np.zeros(size, dtype=np.float32)
		self.done = np.zeros(size, dtype=np.float32)
		self.ptr, self.size, self.maxSize = 0, 0, size

	def add(self, o, a, r, o2, d):
		self.obs[self.ptr], self.act[self.ptr], self.rew[self.ptr] = o, a, r
		self.obs2[self.ptr], self.done[self.ptr] = o2, d
		self.ptr = (self.ptr + 1) % self.maxSize
		self.size = min(self.size + 1, self.maxSize)

	def addBatch(self, O, A, R, O2, D):
		for i in range(len(O)):
			self.add(O[i], A[i], R[i], O2[i], D[i])

	def sample(self, batchSize):
		idx = np.random.randint(0, self.size, size=batchSize)
		t = lambda x: torch.as_tensor(x[idx])
		return t(self.obs), t(self.act), t(self.rew), t(self.obs2), t(self.done)


class SAC:
	def __init__(self, obsDim, actDim, cfg):
		hidden = tuple(cfg['hidden_sizes'])
		self.gamma = cfg['gamma']
		self.tau = cfg['tau']
		self.rewardScale = cfg['reward_scale']
		self.targetEntropy = cfg.get('target_entropy', -float(actDim))

		self.actor = SquashedGaussianActor(obsDim, actDim, hidden)
		self.q1 = QFunction(obsDim, actDim, hidden)
		self.q2 = QFunction(obsDim, actDim, hidden)
		self.q1Targ = QFunction(obsDim, actDim, hidden)
		self.q2Targ = QFunction(obsDim, actDim, hidden)
		self.q1Targ.load_state_dict(self.q1.state_dict())
		self.q2Targ.load_state_dict(self.q2.state_dict())
		for p in list(self.q1Targ.parameters()) + list(self.q2Targ.parameters()):
			p.requires_grad_(False)

		self.logAlpha = torch.tensor(math.log(cfg['init_alpha']), requires_grad=True)
		lr = cfg['lr']
		self.actorOpt = torch.optim.Adam(self.actor.parameters(), lr=lr)
		self.qOpt = torch.optim.Adam(list(self.q1.parameters()) + list(self.q2.parameters()), lr=lr)
		self.alphaOpt = torch.optim.Adam([self.logAlpha], lr=lr)

	@property
	def alpha(self):
		return self.logAlpha.exp().item()

	def act(self, obs, deterministic=False):
		with torch.no_grad():
			a, _ = self.actor(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0),
				deterministic=deterministic, withLogProb=False)
		return a.squeeze(0).numpy()

	def qMin(self, obs, act):
		return torch.min(self.q1(obs, act), self.q2(obs, act))

	def update(self, batch):
		o, a, r, o2, d = batch
		alpha = self.logAlpha.exp().detach()

		# critic: soft Bellman backup from the target networks
		with torch.no_grad():
			a2, logp2 = self.actor(o2)
			qTarg = torch.min(self.q1Targ(o2, a2), self.q2Targ(o2, a2)) - alpha * logp2
			y = r + self.gamma * (1 - d) * qTarg
		q1, q2 = self.q1(o, a), self.q2(o, a)
		qLoss = F.mse_loss(q1, y) + F.mse_loss(q2, y)
		self.qOpt.zero_grad()
		qLoss.backward()
		self.qOpt.step()

		# actor: maximize E[min Q - α log π]
		for p in list(self.q1.parameters()) + list(self.q2.parameters()):
			p.requires_grad_(False)
		aPi, logpPi = self.actor(o)
		actorLoss = (alpha * logpPi - self.qMin(o, aPi)).mean()
		self.actorOpt.zero_grad()
		actorLoss.backward()
		self.actorOpt.step()
		for p in list(self.q1.parameters()) + list(self.q2.parameters()):
			p.requires_grad_(True)

		# temperature: keep policy entropy near targetEntropy
		alphaLoss = -(self.logAlpha * (logpPi.detach() + self.targetEntropy)).mean()
		self.alphaOpt.zero_grad()
		alphaLoss.backward()
		self.alphaOpt.step()

		# Polyak-average target critics
		with torch.no_grad():
			for net, targ in ((self.q1, self.q1Targ), (self.q2, self.q2Targ)):
				for p, pt in zip(net.parameters(), targ.parameters()):
					pt.mul_(1 - self.tau).add_(self.tau * p)

		return {
			'loss/q': qLoss.item(), 'loss/actor': actorLoss.item(), 'loss/alpha': alphaLoss.item(),
			'alpha': alpha.item(), 'q/mean': q1.mean().item(), 'entropy': -logpPi.mean().item(),
		}

	# soft value V(s) = E_{a~π}[min Q(s, a) - α log π(a|s)], Monte Carlo over nSamples actions.
	# obs: (N, obsDim) tensor. Returns (N,) in scaled units.
	@torch.no_grad()
	def softValue(self, obs, nSamples=256):
		N = obs.shape[0]
		obsRep = obs.repeat_interleave(nSamples, dim=0)
		a, logp = self.actor(obsRep)
		v = self.qMin(obsRep, a) - self.alpha * logp
		return v.view(N, nSamples).mean(dim=1)

	def save(self, path, cfg, obsDim, actDim):
		torch.save({
			'actor': self.actor.state_dict(),
			'q1': self.q1.state_dict(), 'q2': self.q2.state_dict(),
			'q1Targ': self.q1Targ.state_dict(), 'q2Targ': self.q2Targ.state_dict(),
			'logAlpha': self.logAlpha.detach(),
			'cfg': cfg, 'obsDim': obsDim, 'actDim': actDim,
		}, path)

	@staticmethod
	def load(path):
		ckpt = torch.load(path, map_location='cpu', weights_only=False)
		agent = SAC(ckpt['obsDim'], ckpt['actDim'], ckpt['cfg'])
		for name in ('actor', 'q1', 'q2', 'q1Targ', 'q2Targ'):
			getattr(agent, name).load_state_dict(ckpt[name])
		with torch.no_grad():
			agent.logAlpha.copy_(ckpt['logAlpha'])
		return agent, ckpt['cfg']
