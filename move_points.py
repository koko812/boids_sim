import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# 1) パラメータ
W, H = 800, 600
N = 150
dt = 0.05
v0 = 80.0  # px/s 相当（見た目用）

# 2) 初期化
rng = np.random.default_rng(0)
pos = np.column_stack([rng.uniform(0, W, N), rng.uniform(0, H, N)])
theta = rng.uniform(0, 2*np.pi, N)
vel = np.column_stack([np.cos(theta), np.sin(theta)]) * v0 * dt  # 1フレーム分

# 3) 描画セットアップ
fig, ax = plt.subplots()
ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect('equal')
scat = ax.scatter(pos[:,0], pos[:,1], s=10)

def update(_):
    global pos
    pos += vel                      # 位置更新
    pos[:,0] %= W; pos[:,1] %= H    # 4) ループ境界
    scat.set_offsets(pos)           # 再描画
    return scat,

ani = FuncAnimation(fig, update, interval=16, blit=True)
plt.show()

