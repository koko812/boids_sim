import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
import time

# パラメータ
W, H = 800, 600
N = 150
dt = 0.05
v0 = 80.0

# 初期化
rng = np.random.default_rng(0)
pos = np.column_stack([rng.uniform(0, W, N), rng.uniform(0, H, N)])
theta = rng.uniform(0, 2*np.pi, N)
vel = np.column_stack([np.cos(theta), np.sin(theta)]) * v0 * dt

# Streamlit のレイアウト
st.title("Boids Simulation (点が動くだけバージョン)")
placeholder = st.empty()

# 無限ループでアニメーション
while True:
    pos += vel
    pos[:, 0] %= W
    pos[:, 1] %= H

    # matplotlib で描画
    fig, ax = plt.subplots()
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect('equal')
    ax.scatter(pos[:, 0], pos[:, 1], s=10)
    placeholder.pyplot(fig)   # Streamlit に表示

    plt.close(fig)            # メモリリーク防止
    time.sleep(0.03)          # 更新間隔（秒）

