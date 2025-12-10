import numpy as np

#---------------------------------------------------------
# 関数     : galloway_features
# 概要     : ガロウェイ(Galloway)のランレングス特徴量 f1～f5 を計算する
# 入力値   : P           - ランレングス行列 (2次元配列, 画素値×ランの長さ)
#         : num_pixels  - 元画像の総画素数 (N×N画像なら N*N)
# 戻り値   : f1, f2, f3, f4, f5
#---------------------------------------------------------
def galloway_features(P, num_pixels):
    P = np.asarray(P, dtype=float)
    
    # g is number of gray levels represented in P
    # R is the maximum run length represented in P
    g, R = P.shape

    # Total number of runs T
    T = P.sum()
    if T == 0 or num_pixels == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    # Run lengths j = 1..R
    j = np.arange(1, R + 1, dtype=float)

    # f1: short runs emphasis
    # f1 = (1/T) * sum_i sum_j P(i,j) / j^2
    f1 = (P / (j ** 2)).sum() / T

    # f2: long runs emphasis
    # f2 = (1/T) * sum_i sum_j j^2 * P(i,j)
    f2 = (P * (j ** 2)).sum() / T

    # f3: gray level nonuniformity
    # f3 = (1/T) * sum_i [ sum_j P(i,j) ]^2
    row_sums = P.sum(axis=1)       # sum over j
    f3 = (row_sums ** 2).sum() / T

    # f4: run length nonuniformity
    # f4 = (1/T) * sum_j [ sum_i P(i,j) ]^2
    col_sums = P.sum(axis=0)       # sum over i
    f4 = (col_sums ** 2).sum() / T

    # f5: run percentage
    # f5 = (1 / N^2) * sum_i sum_j P(i,j) = T / N^2
    f5 = T / float(num_pixels)

    return {
        "f1": f1, "f2": f2, "f3": f3, "f4": f4,
        "f5": f5
    }

#---------------------------------------------------------
# メイン処理部分
#---------------------------------------------------------
if __name__ == "__main__":
    P = [[4, 0, 0, 0],
         [1, 0, 1, 0],
         [3, 0, 0, 0],
         [3, 1, 0, 0]]   # example matrix

num_pixels = 4 * 4   # for a 4x4 image
results = galloway_features(P, num_pixels)
for k, v in results.items():
        print(k, "=", v)
