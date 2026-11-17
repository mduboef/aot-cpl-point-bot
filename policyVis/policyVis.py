# interactive visualization of a trained point bot policy
#
# usage:  python3 policyVis.py CPL_PAOT_0.1_190_1
#
# drag the black point anywhere on the map to set the bot's position s_i. the square around it is
# the full space of APPLIED actions: the point is the zero action, and a spot at offset (dx, dy)
# from the center is the force vector a = (dx, dy) / SQ_HALF. the square's edges are a = ±MAX_FORCE.
# each cell is colored by the probability that the policy's applied action lands in it:
# white = ~0 probability, strong blue = most likely.
#
# the policy is a diagonal Gaussian over a = (ax, ay), but the env clips each component to
# [-MAX_FORCE, MAX_FORCE] before applying it. so a sampled action like (2.5, 4.1) is applied as
# (1, 1). this script gives that probability mass to the clipped action that is actually applied:
# all mass with ax > 1 goes to the right column of cells, ay > 1 to the top row, and both to the
# top-right corner cell. because the two dims are independent and clipping is per component, the
# cell probabilities are exact: P(cell) = Px(column) * Py(row), with the outer bins extended to ±inf.
#
# the state is (x, vx, y, vy) (+ an in_grey flag computed from (x, y) when USE_GREY_FLAG is on),
# so velocity also changes the policy: use the vx / vy sliders.
#
# keys:  n = toggle color normalization (per-state max  <->  fixed absolute log scale)
#        r = reset velocity to 0

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from matplotlib.colors import Normalize, LogNorm
from scipy.special import ndtr

# make the repo root importable so we can reuse the env constants, policy net and map drawing
scriptDir = os.path.dirname(os.path.abspath(__file__))
repoRoot  = os.path.dirname(scriptDir)
sys.path.insert(0, repoRoot)

from env.pointbot_const import OBSTACLE, MODE, START_POS, END_POS, GOAL_THRESH, MAX_FORCE, AIR_RESIST, OBS_DIM
from env.pointbot import addGreyFlag
from mlp import MLPGaussianActor
from plotRollouts import drawObstacles


N_CELLS   = 40       # cells per side of the action square (each cell = 2*MAX_FORCE/N_CELLS wide)
SQ_HALF   = 20.0     # half-width of the square in map units (== an action component of MAX_FORCE)
LOG_MIN   = 1e-4     # fixed-scale mode: cell probabilities below this are white
V_MAX     = MAX_FORCE / AIR_RESIST   # terminal speed per axis (v = (1-AIR)v + a  →  a / AIR)
CMAP      = plt.cm.Blues
# bin edges over one action component; the outer edges are ±inf so clipped mass lands in the edge bins
EDGES     = np.linspace(-MAX_FORCE, MAX_FORCE, N_CELLS + 1)
EDGES[0], EDGES[-1] = -np.inf, np.inf


def loadPolicy(modelName):
	policyPath = os.path.join(scriptDir, 'models', modelName, 'policy.pt')
	if not os.path.isfile(policyPath):
		available = sorted(os.listdir(os.path.join(scriptDir, 'models')))
		sys.exit(f'no policy found at {policyPath}\navailable models:\n  ' + '\n  '.join(available))
	# same architecture used in train.py
	policy = MLPGaussianActor(obs_dim=OBS_DIM, act_dim=2, hidden_sizes=(256, 256), activation=nn.Tanh)
	policy.load_state_dict(torch.load(policyPath, map_location='cpu'))
	policy.eval()
	return policy


def policyParams(policy, state):
	# returns (mu, std) of the Gaussian action distribution at state = (x, vx, y, vy);
	# the in_grey flag is appended from (x, y) when the env uses it (USE_GREY_FLAG)
	with torch.no_grad():
		pi = policy._distribution(torch.as_tensor(addGreyFlag(state), dtype=torch.float32))
	return pi.mean.numpy().astype(float), pi.stddev.numpy().astype(float)


def actionGrid(mu, std):
	# probability that the APPLIED (clipped) action falls in each cell of the action square.
	# returns an (N_CELLS, N_CELLS) array indexed [row = ay bin, col = ax bin], summing to 1.
	px = np.diff(ndtr((EDGES - mu[0]) / std[0]))
	py = np.diff(ndtr((EDGES - mu[1]) / std[1]))
	return np.outer(py, px)


def clippedFraction(mu, std):
	# probability that at least one component gets clipped (i.e. the sampled action is outside the square)
	inX = ndtr((MAX_FORCE - mu[0]) / std[0]) - ndtr((-MAX_FORCE - mu[0]) / std[0])
	inY = ndtr((MAX_FORCE - mu[1]) / std[1]) - ndtr((-MAX_FORCE - mu[1]) / std[1])
	return 1.0 - inX * inY


def mapLimits():
	# same framing as plotRollouts.plotDemos: 15 units beyond the furthest obstacle
	minX, maxX = START_POS[0], END_POS[0]
	minY, maxY = START_POS[1], END_POS[1]
	for obs in OBSTACLE[MODE].obs:
		minX = min(minX, obs.boundsx[0]); maxX = max(maxX, obs.boundsx[1])
		minY = min(minY, obs.boundsy[0]); maxY = max(maxY, obs.boundsy[1])
	pad = 15
	return (minX - pad, maxX + pad), (minY - pad, maxY + pad)


class PolicyVisualizer:
	def __init__(self, policy, modelName):
		self.policy = policy
		self.pos = np.array(START_POS, dtype=float)
		self.vel = np.zeros(2)
		self.dragging = False
		self.fixedScale = False
		self.normMax = Normalize(0, 1)
		self.normLog = LogNorm(LOG_MIN, 1, clip=True)

		self.fig = plt.figure(figsize=(10, 10.5))
		self.ax = self.fig.add_axes([0.08, 0.17, 0.78, 0.78])
		cax = self.fig.add_axes([0.88, 0.17, 0.025, 0.78])
		axVx = self.fig.add_axes([0.15, 0.08, 0.65, 0.025])
		axVy = self.fig.add_axes([0.15, 0.04, 0.65, 0.025])

		# --- map, styled like demoPlots ---
		ax = self.ax
		drawObstacles(ax)
		ax.add_patch(plt.Circle(END_POS, GOAL_THRESH, color='red', alpha=0.12, zorder=1))
		ax.scatter(START_POS[0], START_POS[1], c='green', s=120, zorder=3, marker='o', label='Start')
		ax.scatter(END_POS[0], END_POS[1], c='red', s=120, zorder=3, marker='o', label='Goal')
		ax.set_xlabel('x position'); ax.set_ylabel('y position')
		ax.set_title(f'{modelName}  —  π(a | s) over applied (clipped) actions  (drag the point)')
		ax.set_aspect('equal')
		ax.grid(True, alpha=0.25)

		# --- action-square heatmap, square outline, zero-action crosshair ---
		self.img = ax.imshow(np.zeros((N_CELLS, N_CELLS)), extent=self.squareExtent(), origin='lower',
			cmap=CMAP, norm=self.normMax, interpolation='nearest', zorder=5)
		self.border = plt.Rectangle(self.pos - SQ_HALF, 2 * SQ_HALF, 2 * SQ_HALF,
			fill=False, lw=0.8, edgecolor='#333333', zorder=6)
		ax.add_patch(self.border)
		self.cross, = ax.plot([], [], color='#888888', lw=0.5, zorder=6)
		# imshow resets the view, so set the map framing afterwards
		xlim, ylim = mapLimits()
		ax.set_xlim(*xlim); ax.set_ylim(*ylim)
		ax.set_autoscale_on(False)

		# --- mean-action arrow, velocity line, draggable point, info box ---
		self.arrow = ax.annotate('', xy=self.pos, xytext=self.pos, zorder=7,
			arrowprops=dict(arrowstyle='-|>', color='#d62728', lw=1.2, mutation_scale=9))
		self.velLine, = ax.plot([], [], color='orange', lw=1.2, zorder=6, label='velocity')
		self.point, = ax.plot(*self.pos, 'o', color='black', markersize=5, zorder=8)
		ax.plot([], [], color='#d62728', lw=1.2, label='clipped mean action')  # legend entry only
		ax.legend(fontsize=8, loc='upper right')
		# moving artists are blitted on top of a cached map background for smooth dragging
		self.animated = [self.img, self.border, self.cross, self.velLine, self.arrow, self.point]
		for a in self.animated:
			a.set_animated(True)
		self.background = None
		# text rendering is slow (~15 ms / line), so the info box is part of the static
		# background and only refreshed when the mouse is released
		self.info = ax.text(0.01, 0.01, '', transform=ax.transAxes, fontsize=8, family='monospace',
			va='bottom', ha='left', zorder=9,
			bbox=dict(boxstyle='round', facecolor='white', alpha=0.85, edgecolor='#999999'))

		# --- colorbar (follows the image's norm) ---
		self.cbar = self.fig.colorbar(self.img, cax=cax)

		# --- velocity sliders (state is (x, vx, y, vy)) ---
		self.sVx = Slider(axVx, 'vx', -V_MAX, V_MAX, valinit=0.0)
		self.sVy = Slider(axVy, 'vy', -V_MAX, V_MAX, valinit=0.0)
		self.sVx.on_changed(self.onVel)
		self.sVy.on_changed(self.onVel)
		self.fig.text(0.5, 0.005, 'drag point to move  |  n: toggle color scale  |  r: zero velocity',
			ha='center', fontsize=8, color='#555555')

		self.fig.canvas.mpl_connect('button_press_event', self.onPress)
		self.fig.canvas.mpl_connect('motion_notify_event', self.onMotion)
		self.fig.canvas.mpl_connect('button_release_event', self.onRelease)
		self.fig.canvas.mpl_connect('key_press_event', self.onKey)
		self.fig.canvas.mpl_connect('draw_event', self.onDraw)

		self.update(full=True)

	def squareExtent(self):
		x, y = self.pos
		return (x - SQ_HALF, x + SQ_HALF, y - SQ_HALF, y + SQ_HALF)

	# ---------- interaction ----------
	def onPress(self, event):
		# clicking anywhere on the map jumps the point there and starts a drag
		if event.inaxes is not self.ax or event.button != 1:
			return
		if self.fig.canvas.toolbar is not None and self.fig.canvas.toolbar.mode:
			return  # don't fight the zoom / pan tools
		self.dragging = True
		self.moveTo(event.xdata, event.ydata)

	def onMotion(self, event):
		if self.dragging and event.inaxes is self.ax:
			self.moveTo(event.xdata, event.ydata)

	def onRelease(self, event):
		# fires for releases on the map and on the sliders: refresh the info box
		self.dragging = False
		self.update(full=True)

	def onVel(self, _):
		self.vel = np.array([self.sVx.val, self.sVy.val])
		self.update()

	def onKey(self, event):
		if event.key == 'n':
			self.fixedScale = not self.fixedScale
			self.update(full=True)
		elif event.key == 'r':
			self.sVx.set_val(0.0)
			self.sVy.set_val(0.0)
			self.update(full=True)

	def moveTo(self, x, y):
		self.pos = np.array([x, y], dtype=float)
		self.update()

	def onDraw(self, _):
		# after any full redraw (startup, resize, zoom, info refresh) re-cache the static
		# background and paint the moving artists on top
		self.background = self.fig.canvas.copy_from_bbox(self.ax.bbox)
		for a in self.animated:
			self.ax.draw_artist(a)

	def blit(self):
		canvas = self.fig.canvas
		if self.background is None:
			canvas.draw_idle()
			return
		canvas.restore_region(self.background)
		for a in self.animated:
			self.ax.draw_artist(a)
		canvas.blit(self.ax.bbox)
		canvas.flush_events()

	# ---------- drawing ----------
	def update(self, full=False):
		# full=True also refreshes the info box / colorbar (needs a full, slower redraw)
		x, y = self.pos
		state = np.array([x, self.vel[0], y, self.vel[1]])
		mu, std = policyParams(self.policy, state)
		P = actionGrid(mu, std)

		# per-state max: linear, darkest blue = most likely cell at THIS state
		# fixed: absolute cell probability on a log scale, same meaning at every state
		self.img.set_data(P if self.fixedScale else P / P.max())
		self.img.set_extent(self.squareExtent())
		self.border.set_xy((x - SQ_HALF, y - SQ_HALF))
		self.cross.set_data([x - SQ_HALF, x + SQ_HALF, np.nan, x, x],
							[y, y, np.nan, y - SQ_HALF, y + SQ_HALF])

		# arrow: clipped mean action, drawn to the spot in the square that represents it
		muC = np.clip(mu, -MAX_FORCE, MAX_FORCE)
		self.arrow.xy = (x + SQ_HALF * muC[0] / MAX_FORCE, y + SQ_HALF * muC[1] / MAX_FORCE)
		self.arrow.set_position((x, y))
		# velocity indicator (orange), scaled so terminal speed reaches 1.6x the square half-width
		self.velLine.set_data([x, x + SQ_HALF * 1.6 * self.vel[0] / V_MAX],
							  [y, y + SQ_HALF * 1.6 * self.vel[1] / V_MAX])
		self.point.set_data([x], [y])

		if not full:
			self.blit()
			return

		if self.fixedScale:
			self.img.set_norm(self.normLog)
			self.cbar.set_label(f'P(applied action in cell)   (log scale, < {LOG_MIN:g} = white)')
		else:
			self.img.set_norm(self.normMax)
			self.cbar.set_label('P(cell) / max P(cell) at this state')
		r, c = np.unravel_index(int(np.argmax(P)), P.shape)
		cellW = 2 * MAX_FORCE / N_CELLS
		peakA = (-MAX_FORCE + (c + 0.5) * cellW, -MAX_FORCE + (r + 0.5) * cellW)
		edgeMass = P.sum() - P[1:-1, 1:-1].sum()
		inObs = OBSTACLE[MODE].in_obs((x, y), 0)
		self.info.set_text(
			f's       = (x={x:7.1f}, vx={self.vel[0]:+.2f}, y={y:7.1f}, vy={self.vel[1]:+.2f})'
			f'{"  [in obstacle]" if inObs else ""}\n'
			f'mu      = ({mu[0]:+.3f}, {mu[1]:+.3f})   clipped mu = ({muC[0]:+.3f}, {muC[1]:+.3f})\n'
			f'std     = ({std[0]:.3f}, {std[1]:.3f})\n'
			f'peak    = cell at a≈({peakA[0]:+.3f}, {peakA[1]:+.3f}),  P = {P.max():.4f}'
			f'  ({P.max() * N_CELLS ** 2:.0f}× uniform)\n'
			f'clipped = {clippedFraction(mu, std):.3f} of mass   (edge cells hold {edgeMass:.3f})\n'
			f'color   = {"fixed log scale" if self.fixedScale else "per-state max"}  (press n)'
		)
		self.fig.canvas.draw_idle()


def main():
	parser = argparse.ArgumentParser(description='interactively visualize a point bot policy')
	parser.add_argument('model', help='folder name inside policyVis/models, e.g. CPL_PAOT_0.1_190_1')
	args = parser.parse_args()

	policy = loadPolicy(args.model)
	vis = PolicyVisualizer(policy, args.model)  # noqa: F841  (keep a reference so widgets stay alive)
	plt.show()


if __name__ == '__main__':
	main()
