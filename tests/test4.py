import numpy as np

#---------------------------------------------------------
# 関数     : glcm_for_angle
# 概要     : 指定方向 θ と距離 d における濃度共起行列 R(i,j; d, θ) を作成し，
#            その2次元離散フーリエ変換（2D-DFT）を返す
# 入力値   : img        - グレースケール画像 (2次元配列)
#            d          - 距離 (正の整数)
#            angle_deg  - 角度（0, 45, 90, 135 のいずれか）
#            levels     - 濃度階調数（None の場合は画像最大値＋1）
# 戻り値   : 2次元DFT結果（complex 2次元配列）
#---------------------------------------------------------
def glcm_for_angle(img, d=1, angle_deg=0, levels=None):
    if levels is None:
        levels = img.max() + 1  # 階調数 g を決める

    h, w = img.shape
    P = np.zeros((levels, levels), dtype=np.float64) # R(i,j;d,θ) の入れ物（g×g 行列）

    # θ に応じて参照画素の相対座標 (dx, dy) を決定
    # テキストの図 4.7.2 で定義された方向
    if angle_deg == 0:       # 水平方向（0°）
        dx, dy = d, 0
    elif angle_deg == 45:    # 45°
        dx, dy = d, -d
    elif angle_deg == 90:    # 90°
        dx, dy = 0, -d
    elif angle_deg == 135:   # 135°
        dx, dy = -d, -d
    else:
        raise ValueError("angle_deg must be one of 0,45,90,135")

    # 画素対 (i,j) をカウントして行列 P(i,j) に登録
    # テキストの「f(x1,y1)=i, f(x2,y2)=j となる頻度を表す」
    for y in range(h):
        for x in range(w):
            x2 = x + dx
            y2 = y + dy
            if 0 <= x2 < w and 0 <= y2 < h:
                i = img[y, x]      # 一方の画素値 i
                j = img[y2, x2]    # もう一方の画素値 j
                P[i, j] += 1       # R(i,j;d,θ) に頻度を加算
                P[j, i] += 1       # 対称行列にする（テキストの説明通り）

    return P

#---------------------------------------------------------
# 関数    : glcm_p
# 概要    : 指定した4方向（0°, 45°, 90°, 135° など）の濃度共起行列
#           R(i,j; d, θ) を合算し，全要素で正規化して
#           共起確率 p(i,j) を求める（式 4.7.2, 4.7.3）
# 入力値  : img     - グレースケール画像 (2次元配列)
#           d       - 距離 (正の整数)
#           levels  - 濃度階調数（None の場合は img の最大値＋1）
#           angles  - 角度のタプル（例：(0, 45, 90, 135)）
# 戻り値  : p       - 正規化された共起確率 p(i,j)（levels×levels 配列）
#---------------------------------------------------------
def glcm_p(img, d=1, levels=None, angles=(0, 45, 90, 135)):
    if levels is None:
        levels = img.max() + 1

    P = np.zeros((levels, levels), dtype=np.float64)

    # R(i,j;d,θ) を θ=0°,45°,90°,135° で加算する
    # 式 (4.7.2): P(i,j) = Σθ R(i,j;d,θ)
    for a in angles:
        P += glcm_for_angle(img, d=d, angle_deg=a, levels=levels)

    # 正規化して p(i,j) に変換
    # 式 (4.7.3): p(i,j) = P(i,j) / ΣP(i,j)
    if P.sum() > 0:
        p = P / P.sum()
    else:
        p = P
    return p

#---------------------------------------------------------
# 関数    : haralick_features
# 概要    : 正規化共起行列 p(i,j) から Haralick が定義した
#           14 種類のテクスチャ特徴量を求める
# 入力値  : p(i,j) - 正規化濃度共起行列（確率行列）
# 戻り値  : f1 ～ f14
#---------------------------------------------------------
def haralick_features(p):
    g = p.shape[0]    # 濃度階調数 g
    eps = 1e-12       # log(0) 回避用

    # i, j インデックスのメッシュ（式の「i」「j」）
    i_idx = np.arange(g)
    j_idx = np.arange(g)
    I, J = np.meshgrid(i_idx, j_idx, indexing="ij")

    # 周辺確率 p(i), p(j)
    px = p.sum(axis=1)  # p(i) = Σ_j p(i,j)
    py = p.sum(axis=0)  # p(j) = Σ_i p(i,j)

    # 平均 μ, 分散 σ （式 4.7.6 等で使用）
    mu_x = (i_idx * px).sum()
    mu_y = (j_idx * py).sum()
    sigma_x = np.sqrt(((i_idx - mu_x) ** 2 * px).sum())
    sigma_y = np.sqrt(((j_idx - mu_y) ** 2 * py).sum())
    mu = mu_x  # 対称行列なら μx=μy

    # 式 (4.7.4)   f1 = ΣΣ p(i,j)^2
    f1 = (p ** 2).sum()

    # 式 (4.7.5) を簡略化した形: ΣΣ (i-j)^2 p(i,j)
    f2 = (((I - J) ** 2) * p).sum()

    # 式 (4.7.6) f3 = ΣΣ (i-μ)(j-μ)p(i,j) / (σx σy)
    if sigma_x * sigma_y > eps:
        f3 = (((I - mu_x) * (J - mu_y) * p).sum()) / (sigma_x * sigma_y)
    else:
        f3 = 0.0

    # 式 (4.7.7): f4 = ΣΣ (i-μ)^2 p(i,j)
    f4 = (((I - mu) ** 2) * p).sum()

    # 式 (4.7.8): f5 = ΣΣ p(i,j) / (1 + (i-j)^2)
    f5 = (p / (1.0 + (I - J) ** 2)).sum()

    #---------------------------------------------------------
    # p_{x+y}(k), p_{x-y}(k)
    # テキスト定義:
    # p_{x+y}(k) = Σ_{i+j=k} p(i,j)
    # p_{x-y}(k) = Σ_{|i-j|=k} p(i,j)
    #---------------------------------------------------------
    p_xplusy = np.zeros(2 * g - 1)
    for k in range(2 * g - 1):
        mask = (I + J) == k
        p_xplusy[k] = p[mask].sum()

    p_xminusy = np.zeros(g)
    for k in range(g):
        mask = np.abs(I - J) == k
        p_xminusy[k] = p[mask].sum()

    # 式 (4.7.9): f6 = Σ k * p_{x+y}(k)
    k_vals_plus = np.arange(2 * g - 1)
    f6 = (k_vals_plus * p_xplusy).sum()

    # 式 (4.7.11): f8 = -Σ p_{x+y}(k) log p_{x+y}(k)
    p_tmp = p_xplusy + eps
    f8 = -(p_tmp * np.log(p_tmp)).sum()

    # 一般的定義: f7 = Σ (k - f6)^2 p_{x+y}(k)
    f7 = (((k_vals_plus - f6) ** 2) * p_xplusy).sum()

    # 式 (4.7.12): f9 = -ΣΣ p(i,j) log p(i,j)
    p_flat = p + eps
    f9 = -(p_flat * np.log(p_flat)).sum()

    # 定義: p_{x-y}(k) の分散
    k_vals_minus = np.arange(g)
    mean_diff = (k_vals_minus * p_xminusy).sum()
    f10 = (((k_vals_minus - mean_diff) ** 2) * p_xminusy).sum()

    # 式 (4.7.14): f11 = -Σ p_{x-y}(k) log p_{x-y}(k)
    p_tmp = p_xminusy + eps
    f11 = -(p_tmp * np.log(p_tmp)).sum()

    # HX, HY, HXY, HXY1, HXY2
    # 式の定義:
    # HX   = -Σ p(i) log p(i)
    # HY   = -Σ p(j) log p(j)
    # HXY  = -ΣΣ p(i,j) log p(i,j)
    # HXY1 = -ΣΣ p(i,j) log[p(i)p(j)]
    # HXY2 = -ΣΣ p(i)p(j) log[p(i)p(j)]
    px_eps = px + eps
    py_eps = py + eps

    HX = -(px_eps * np.log(px_eps)).sum()
    HY = -(py_eps * np.log(py_eps)).sum()
    HXY = f9  # すでに計算済み

    HXY1 = -(p_flat * np.log(px_eps[:, None] * py_eps[None, :])).sum()

    outer = px_eps[:, None] * py_eps[None, :]
    HXY2 = -(outer * np.log(outer)).sum()

    # 式 (4.7.15): f12 = (HXY - HXY1) / max(HX, HY)
    denom = max(HX, HY, eps)
    f12 = (HXY - HXY1) / denom

    # 式: f13 = sqrt(1 - exp(-2(HXY2 - HXY)))
    f13 = np.sqrt(1 - np.exp(-2.0 * (HXY2 - HXY)))

    # Q(i,j) = Σ_k [ p(i,k)p(j,k) / (p(i)p(k)) ]
    # f14 = sqrt(2番目に大きい固有値)
    Q = np.zeros_like(p)
    for i in range(g):
        for j in range(g):
            denom_q = px[i] * px + eps
            Q[i, j] = (p[i, :] * p[j, :] / denom_q).sum()

    eigvals = np.linalg.eigvals(Q)
    eigvals = np.sort(np.real(eigvals))
    if len(eigvals) >= 2:
        f14 = np.sqrt(eigvals[-2])  # 2番目に大きい固有値
    else:
        f14 = 0.0

    # ---- 特徴量を辞書形式で返す ----
    return {
        "f1": f1, "f2": f2, "f3": f3, "f4": f4,
        "f5": f5, "f6": f6, "f7": f7, "f8": f8,
        "f9": f9, "f10": f10, "f11": f11,
        "f12": f12, "f13": f13, "f14": f14,
    }


#---------------------------------------------------------
# メイン処理部分
#---------------------------------------------------------
if __name__ == "__main__":
    img = np.array([
        [1, 0, 1, 0],
        [0, 1, 0, 0],
        [1, 0, 1, 1],
        [1, 1, 1, 0]
    ], dtype=np.int32)

    p = glcm_p(img, d=1, levels=2)   # p(i,j) を計算
    feats = haralick_features(p)     # 特徴量 f1～f14 を計算

    for k, v in feats.items():
        print(k, "=", v)
