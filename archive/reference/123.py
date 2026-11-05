from pathlib import Path
import numpy as np
import cv2
from sim_env import make_sim_env, BOX_POSE
from utils import sample_box_pose

out = Path('outputs/day01_part1')
out.mkdir(parents=True, exist_ok=False)

np.random.seed(0)
BOX_POSE[0] = sample_box_pose()
env = make_sim_env('sim_transfer_cube_scripted')
ts = env.reset()

obs = ts.observation
image = obs['images']['top']
print('observation keys:', list(obs))
print('qpos shape:', obs['qpos'].shape)
print('qpos:', np.round(obs['qpos'], 3))
print('image shape / dtype:', image.shape, image.dtype)
assert cv2.imwrite(str(out / 'before.png'), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))

action = obs['qpos'].copy()
action[0] += 0.05
print('left joint 0 current / target:', obs['qpos'][0], action[0])

for step in range(50):
    ts = env.step(action)
    if step in (0, 4, 9, 19):
        print('step:', step + 1, 'reward:', ts.reward,
              'left joint 0:', round(float(ts.observation['qpos'][0]), 4))

image = ts.observation['images']['top']
assert cv2.imwrite(str(out / 'after.png'), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
print('saved to:', out.resolve())
del env