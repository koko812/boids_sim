import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# 1) パラメータ
W, H = 800, 600
N = 100
dt = 0.05
v0 = 50.0  # px/s 相当（見た目用）

# 2) 初期化
rng = np.random.default_rng(0)
pos = np.column_stack([rng.uniform(0, W, N), rng.uniform(0, H, N)])
theta = rng.uniform(0, 2*np.pi, N)
vel = np.column_stack([np.cos(theta), np.sin(theta)]) * v0 * dt  # 1フレーム分

# 3) 描画セットアップ
fig, ax = plt.subplots()
ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect('equal')
scat = ax.scatter(pos[:,0], pos[:,1], s=10)

def get_neighbors(i, pos, radius):
    """Boid i の近傍インデックスを返す"""
    diff = pos - pos[i]
    dist2 = np.sum(diff**2, axis=1)
    neighbors = np.where((dist2 < radius**2) & (dist2 > 0))[0]
    return neighbors

def alignment_dir(i, pos, vel, radius):
    neighbors = get_neighbors(i, pos, radius)
    if len(neighbors) == 0:
        return np.zeros(2)

    # 近傍の方向ベクトルを平均
    dirs = vel[neighbors] / (np.linalg.norm(vel[neighbors], axis=1, keepdims=True) + 1e-6)
    mean_dir = np.mean(dirs, axis=0)

    # 正規化して単位ベクトルに
    mean_dir /= np.linalg.norm(mean_dir) + 1e-6

    # 「方向の差分ベクトル」を返す
    my_dir = vel[i] / (np.linalg.norm(vel[i]) + 1e-6)
    return mean_dir - my_dir


v0 = 5.0   # 一定速度（px/frame 相当）
w_align = 0.1
r_align = 50

def update(_):
    global pos, vel
    acc = np.zeros_like(vel)

    for i in range(len(pos)):
        acc[i] = alignment_dir(i, pos, vel, r_align)

    # 向きを更新して速度は一定に保つ
    new_dir = vel + w_align * acc
    new_dir /= np.linalg.norm(new_dir, axis=1, keepdims=True) + 1e-6
    vel[:] = new_dir * v0

    # 位置更新
    pos[:] += vel
    pos[:,0] %= W
    pos[:,1] %= H

    scat.set_offsets(pos)
    return scat,


ani = FuncAnimation(fig, update, interval=16, blit=True)
plt.show()

