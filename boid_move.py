import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Button


# 1) パラメータ
W, H = 800, 600
N = 150
dt = 0.03
v0 = 5.0  # px/s 相当（見た目用）

# 2) 初期化
rng = np.random.default_rng(0)
pos = np.column_stack([rng.uniform(0, W, N), rng.uniform(0, H, N)])
theta = rng.uniform(0, 2*np.pi, N)
vel = np.column_stack([np.cos(theta), np.sin(theta)]) * v0 * dt  # 1フレーム分

# 3) 描画セットアップ
fig, ax = plt.subplots(figsize=(12, 8))  # (横インチ, 縦インチ)

ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect('equal')
scat = ax.scatter(pos[:,0], pos[:,1], s=10)

obstacles = [(500, 300, 50), (200, 150, 30)]
# (x座標, y座標, 半径)


def init_boids():
    pos = np.column_stack([rng.uniform(0, W, N), rng.uniform(0, H, N)])
    theta = rng.uniform(0, 2*np.pi, N)
    vel = np.column_stack([np.cos(theta), np.sin(theta)]) * v0
    return pos, vel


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

def separation(i, pos, radius):
    neighbors = get_neighbors(i, pos, radius)
    if len(neighbors) == 0:
        return np.zeros(2)

    diff = pos[i] - pos[neighbors]
    dist2 = np.sum(diff**2, axis=1, keepdims=True)
    force = np.sum(diff / (dist2 + 1e-6), axis=0)
    return force

def avoid_obstacles(i, pos, obstacles, margin=30, k=1.0):
    steer = np.zeros(2)
    p = pos[i]
    eps = 1e-6
    for (ox, oy, r) in obstacles:
        diff = p - np.array([ox, oy])
        dist = np.linalg.norm(diff) + eps
        thr = r + (r/10) * margin# 円の外側で効き始める
        if dist < thr:
            # 外向き単位ベクトル × なめらかな強さ（0..k）
            strength =  0.1 + k * (thr - dist) / thr
            steer += strength * (diff / dist)
    return steer



# Restart ボタンを配置する領域
ax_button = plt.axes([0.8, 0.02, 0.1, 0.05])  # [x, y, w, h]（figure座標）
button = Button(ax_button, 'Restart')

# ボタンが押されたときの処理
def restart(event):
    global pos, vel
    pos, vel = init_boids()   # 初期化し直す

button.on_clicked(restart)



v0 = 3.0   # 一定速度（px/frame 相当）
w_align = 0.1
r_align = 50

w_align = 0.1   # 整列の重み
w_sep   = 0.2   # 分離の重み
r_align = 50
r_sep   = 20

w_obs = 0.1  # 障害物回避の強さ

def update(_):
    global pos, vel
    acc = np.zeros_like(vel)

    for (ox, oy, r) in obstacles:
        circle = plt.Circle((ox, oy), r, color='gray', alpha=0.3)
        ax.add_patch(circle)


    for i in range(len(pos)):
        acc[i] += w_align * alignment_dir(i, pos, vel, r_align)
        acc[i] += w_sep   * separation(i, pos, r_sep)
        acc[i] += w_obs   * avoid_obstacles(i, pos, obstacles)

    # 向きを更新して速度一定に保つ
    new_dir = vel + acc
    new_dir /= np.linalg.norm(new_dir, axis=1, keepdims=True) + 1e-6
    vel[:] = new_dir * v0

    pos[:] += vel
    pos[:,0] %= W
    pos[:,1] %= H

    scat.set_offsets(pos)
    return scat,


ani = FuncAnimation(fig, update, interval=10, blit=True)
ax.set_aspect('equal', adjustable='box')
plt.show()

