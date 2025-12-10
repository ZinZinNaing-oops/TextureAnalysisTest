import numpy as np
import math

#---------------------------------------------------------
# 関数       : count_blocks
# 概要       : 画像を m × n 個のブロックに分割し，
#              各ブロック内に 0 以外の画素が一つでも
#              含まれるブロックの個数 N_f(m, n) を数える
# 入力値     : image - 2 次元 NumPy 配列
#              m     - 縦方向（高さ方向）の分割数
#              n     - 横方向（幅方向）の分割数
# 戻り値     : N_f(m, n) - 図形を含むブロックの数（float）
#---------------------------------------------------------
def count_blocks(image, m, n):
    # 画像サイズ（高さ H, 幅 W）を取得
    H, W = image.shape

    # 各ブロックの高さと幅（整数分割）
    block_h = H // m
    block_w = W // n

    count = 0
    # 全ブロックを走査
    for i in range(m):
        for j in range(n):
            # ブロック領域を切り出し
            block = image[i * block_h:(i + 1) * block_h,
                          j * block_w:(j + 1) * block_w]
            # ブロック内に 0 以外の画素があればカウント
            if block.max() > 0:
                count += 1
    return count

#---------------------------------------------------------
# メイン処理部分
#---------------------------------------------------------
if __name__ == "__main__":
    # 非常にシンプルな「面」 f(x, y) を作成
    # ここでは：1 で埋められた正方形の画像
    size = 64                     # 画像サイズ: 64 x 64
    img = np.ones((size, size))   # すべての画素値を 1 にする

    # N_f(m, n) を計算
    # N_f(m, n) : 図形を含むブロック（分割）の数
    m_list = [2, 4, 8, 16]  # 縦方向の分割数の候補
    n_list = [2, 4, 8, 16]  # 横方向の分割数の候補

    # N_f(m, n) と A_f(m, n) を格納するテーブル
    Nf = np.zeros((len(m_list), len(n_list)), dtype=float)
    Af = np.zeros_like(Nf)

    for i, m in enumerate(m_list):
        for j, n in enumerate(n_list):
            # N_f(m, n) を計算
            Nf[i, j] = count_blocks(img, m, n)
            # A_f(m, n) = m * n * N_f(m, n)
            Af[i, j] = m * n * Nf[i, j]

    # (4.9.18) に従って D_f(m, n) を計算
    # D_f = (D_m, D_n)
    # D_m = - d log A_f / d log m
    # D_n = - d log A_f / d log n
    # （ここでは有限差分で近似）
    # log(m), log(n), log(A_f) を計算
    log_m = [math.log(m) for m in m_list]
    log_n = [math.log(n) for n in n_list]
    log_A = np.log(Af)

    # D_m, D_n は「内点」のみで定義
    # （前後の m, n が存在する点のみ）
    Dm = np.zeros_like(Af)
    Dn = np.zeros_like(Af)

    for i in range(1, len(m_list) - 1):
        for j in range(1, len(n_list) - 1):
            # log m 方向の中心差分
            d_logA_d_logm = (log_A[i + 1, j] - log_A[i - 1, j]) / (log_m[i + 1] - log_m[i - 1])
            # log n 方向の中心差分
            d_logA_d_logn = (log_A[i, j + 1] - log_A[i, j - 1]) / (log_n[j + 1] - log_n[j - 1])

            # D_m, D_n を計算
            Dm[i, j] = -d_logA_d_logm
            Dn[i, j] = -d_logA_d_logn

    # 結果を表示（内点のみ）
    print(" m   n   D_m (≈ -∂logA/∂logm)   D_n (≈ -∂logA/∂logn)")
    for i in range(1, len(m_list) - 1):
        for j in range(1, len(n_list) - 1):
            print(f"{m_list[i]:2d}  {n_list[j]:2d}      {Dm[i, j]:.4f}                 {Dn[i, j]:.4f}")

