import numpy as np
import cv2
import matplotlib.pyplot as plt

#---------------------------------------------------------
# 関数       : dft2_G
# 概要       : 式 (4.5.4) に従い、入力画像 g(x, y) の
#              2次元DFT G(k, l) を直接計算する（直接計算式による DFT）
#
# 入力値     : g - 入力画像（2次元 NumPy 配列）
#
# 戻り値     : G - 2次元DFT の結果（複素数 NumPy 配列）
#---------------------------------------------------------
def dft2_G(g):
    # 画像 g のサイズ（縦M, 横N）を取得
    M, N = g.shape
    # 複素数型の出力配列 G をゼロ初期化
    G = np.zeros((M, N), dtype=complex)

    # W1 = exp(-j*2π/M), W2 = exp(-j*2π/N) を事前に計算
    W1 = np.exp(-2j * np.pi / M)
    W2 = np.exp(-2j * np.pi / N)

    # 周波数インデックス k, l についてループ
    for k in range(M):
        for l in range(N):
            # g(m,n) に対する和を入れる一時変数 s（複素数）
            s = 0j
            # 元画像の座標 m, n について二重ループ
            for m in range(M):
                for n in range(N):
                    # 式 G(k,l) = Σ Σ g(m,n) W1^(mk) W2^(nl)
                    s += g[m, n] * (W1 ** (m * k)) * (W2 ** (n * l))
            # 計算した値を G(k,l) に代入
            G[k, l] = s

    # 2次元DFT結果を返す
    return G

#---------------------------------------------------------
# 関数       : p_from_P
# 概要       : 式 (4.5.7) に従い、方向依存の分布 P(r, θ) から
#              半径方向の周辺分布 p(r) を計算する。
# 入力値     : P(r,θ)
# 戻り値     : p(r)
#---------------------------------------------------------
def p_from_P(P):
    # p(r) = 2 * Σ_θ P(r,θ)
    # P は [r, θ] の2次元配列を想定 → axis=1 で θ（列方向）に沿って和をとる
    return 2.0 * np.sum(P, axis=1)   # θ方向に総和

#---------------------------------------------------------
# 関数       : q_from_P
# 概要       : (4.5.8) q(theta) を計算する
# 入力値     : P(r,θ)
# 戻り値     : p(theta)
#---------------------------------------------------------
def q_from_P(P):
    # q(θ) = Σ_r P(r,θ)
    # axis=0 で r（行方向）に沿って和をとる
    return np.sum(P, axis=0)         # r方向に総和

#---------------------------------------------------------
# 関数       : power_to_polar
# 概要       : 直交座標 (u, v) 上のパワースペクトル F(u, v) を、
#              極座標 (r, θ) の領域に再集計し、
#              極座標パワースペクトル P(r, θ) を生成する。
#              各画素 (u, v) のパワー値を、その位置に対応する
#              半径 r と角度 θ のビンへと加算して作成する。
#
# 入力値     : F         - 直交座標上のパワースペクトル F(u, v)
#              num_r     - 半径方向のビン数
#              num_theta - 角度方向のビン数（0°〜180°）
#
# 戻り値     : P         - 極座標パワースペクトル P(r, θ)
#                          （形状： num_r × num_theta の 2次元 NumPy 配列）
#---------------------------------------------------------
def power_to_polar(F, num_r=100, num_theta=180):
    # F のサイズ（高さM, 幅N）を取得
    M, N = F.shape
    # 画像中心の座標（cy, cx）を計算
    cy, cx = M // 2, N // 2

    # Y, X それぞれに画素位置インデックスを格納（Yは行番号, Xは列番号）
    Y, X = np.indices(F.shape)
    # 中心を原点(0,0)とみなすために、X, Y をシフト
    X = X - cx
    Y = Y - cy

    # 各画素の半径 r = sqrt(X^2 + Y^2) を計算
    R = np.sqrt(X**2 + Y**2)
    # 各画素の角度 θ = atan2(Y, X) を計算（-π 〜 π）
    Theta = np.arctan2(Y, X)

    # 半径方向のビン境界を 0 〜 Rの最大値 の範囲で num_r 個作成
    r_bins = np.linspace(0, R.max(), num_r)
    # 角度方向のビン境界を -π 〜 π の範囲で num_theta 個作成
    t_bins = np.linspace(-np.pi, np.pi, num_theta)

    # 出力の極座標パワースペクトル配列 P(r,θ) をゼロ初期化
    # ビンの数は「境界の数 - 1」
    P = np.zeros((num_r-1, num_theta-1))

    # 各 (rビン, θビン) ごとに、その範囲に入る F(u,v) の値を集計
    for i in range(num_r-1):
        for j in range(num_theta-1):
            # ビン [r_i, r_{i+1}), [θ_j, θ_{j+1}) に入る画素だけ True になるマスク
            mask = (R >= r_bins[i]) & (R < r_bins[i+1]) & \
                   (Theta >= t_bins[j]) & (Theta < t_bins[j+1])
            # そのビンに属する F の値を足し合わせて P[i, j] に格納
            P[i, j] = np.sum(F[mask])

    # 極座標上に集計し直したパワースペクトル P(r,θ) を返す
    return P

#---------------------------------------------------------
# メイン処理部分
#---------------------------------------------------------
if __name__ == "__main__":
    #画像の読み込み or テスト画像生成
    g = cv2.imread("images/test3.png", cv2.IMREAD_GRAYSCALE)
    if g is None:
        print("Image not found. Using random test image.")
        g = (255 * np.random.rand(64, 64)).astype(np.uint8)

    # 計算のために float 型に変換
    g = g.astype(float)

    print("Image size:", g.shape)

    # 自作の 2次元DFT を用いて G(k,l) を計算
    G = dft2_G(g)
    print("DFT complete.")

    # パワースペクトル F = |G|^2 を計算
    F = np.abs(G) ** 2

    # 直交座標 F(u,v) を極座標 P(r,θ) に変換
    P = power_to_polar(F)
    print("Polar conversion complete.")

    # 直交座標 F(u,v) を極座標 P(r,θ) に変換
    p = p_from_P(P)
    q = q_from_P(P)

    print("p(r) length:", len(p))
    print("q(theta) length:", len(q))

    # 結果をプロット
    plt.figure(figsize=(12, 5))
    #左: p(r) のグラフ（半径方向のエネルギー分布）
    plt.subplot(1, 2, 1)
    plt.plot(p)
    plt.title("p(r)")

    #右: q(θ) のグラフ（角度方向のエネルギー分布）
    plt.subplot(1, 2, 2)
    plt.plot(q)
    plt.title("q(theta)")

    plt.show()
