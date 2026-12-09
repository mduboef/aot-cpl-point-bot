# PointBot with the annotator's reward, so SAC learns the same task the preference labels encode.
#
# The env's built-in reward is -||s - GOAL_STATE|| with COLLISION_COST = 0 (no grey penalty), which
# is not what data/preferenceGen.py scores demos with. The annotator scores a trajectory by its
# raw features (env/pointbot.py augmentFeature):
#   reward(sigma) = -(GREY_WEIGHT * grey_steps + DIST_WEIGHT * cumulative_dist)
# and those features are sums over the pre-step states s_0 .. s_{T-1}, so the matching per-step
# reward is
#   r_t = -(GREY_WEIGHT * greyCount(s_t) + DIST_WEIGHT * ||(x_t, y_t) - END_POS||)
# (augmentFeature also adds dist(s_0) once at reset, so a demo's annotator reward equals its
# per-step return minus dist(s_0): a near-constant offset since every demo starts at START_POS.)

import os
import sys

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
	sys.path.insert(0, REPO_ROOT)

from env.pointbot import PointBot, addGreyFlag
from env.pointbot_const import OBSTACLE, MODE, END_POS, GOAL_THRESH
from data.preferenceGen import GREY_WEIGHT, DIST_WEIGHT


# greyCount
# Number of obstacle blocks containing (x, y), counted the same way as augmentFeature (a point on
# a shared edge of two blocks counts twice). states: raw (..., 4) or flagged (..., 5) array.
def greyCount(states):
	states = np.asarray(states, dtype=float)
	flat = states.reshape(-1, states.shape[-1])
	blocks = OBSTACLE[MODE].obs
	counts = np.zeros(len(flat))
	for b in blocks:
		counts += ((b.boundsx[0] <= flat[:, 0]) & (flat[:, 0] <= b.boundsx[1]) &
			(b.boundsy[0] <= flat[:, 2]) & (flat[:, 2] <= b.boundsy[1]))
	return counts.reshape(states.shape[:-1])


# annotatorReward
# Per-step annotator reward for the state the agent is in before acting. Works on (4,) or (T, 4).
def annotatorReward(states):
	states = np.asarray(states, dtype=float)
	pos = np.stack([states[..., 0], states[..., 2]], axis=-1)
	dist = np.linalg.norm(pos - np.asarray(END_POS, dtype=float), axis=-1)
	return -(GREY_WEIGHT * greyCount(states) + DIST_WEIGHT * dist)


# AnnotatorRewardEnv
# Same dynamics, start, horizon and observations (with in_grey flag) as PointBot. step() returns
# (obs, annotator reward, terminal, truncated): terminal means the goal was reached (no bootstrap),
# truncated means the HORIZON ran out (bootstrap from the next state).
class AnnotatorRewardEnv:
	def __init__(self):
		self.env = PointBot()
		self.observation_space = self.env.observation_space
		self.action_space = self.env.action_space

	def reset(self):
		return self.env.reset()

	def step(self, action):
		r = float(annotatorReward(self.env.state))
		obs, _, done, info = self.env.step(action)
		terminal = bool(self.env.isStable(self.env.state))
		truncated = bool(done and not terminal)
		return obs, r, terminal, truncated

	@property
	def state(self):
		return self.env.state

	@property
	def time(self):
		return self.env.time


# demoTransitions
# Turns one demo (raw states (T+1, 4), actions (T, 2)) into SAC transitions with annotator rewards.
# The last transition is terminal if the final state is at the goal.
def demoTransitions(states, actions):
	states = np.asarray(states, dtype=float)
	actions = np.clip(np.asarray(actions, dtype=float), -1.0, 1.0)
	T = len(actions)
	obs = addGreyFlag(states[:T + 1])
	rewards = annotatorReward(states[:T])
	terminals = np.zeros(T)
	endPos = np.array([states[T, 0], states[T, 2]])
	if np.linalg.norm(endPos - np.asarray(END_POS)) <= GOAL_THRESH:
		terminals[-1] = 1.0
	return obs[:T], actions, rewards, obs[1:T + 1], terminals
