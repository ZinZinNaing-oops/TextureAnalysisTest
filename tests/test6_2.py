import numpy as np
import math

#---------------------------------------------------------
# 関数       : box_count
# 概要       : ボックスカウント法により画像内の黒以外の領域を
#              r×r のボックス単位で数え上げる
# 入力値     : image - 2次元の二値画像（NumPy配列）
#              r     - ボックスサイズ（整数）
# 戻り値     : count - ボックスに1以上の値が含まれる個数
#---------------------------------------------------------
def box_count(image, r):
    H, W = image.shape
    count = 0
    for y in range(0, H, r):
        for x in range(0, W, r):
            # このボックス領域に1が含まれる場合はカウント
            if image[y:y+r, x:x+r].max() > 0:
                count += 1
    return count

#---------------------------------------------------------
# 関数       : create_checkerboard
# 概要       : 指定サイズのチェッカーボード（二値画像）を生成する
# 入力値     : size - 画像サイズ（size×size の二値画像）
# 戻り値     : img  - 生成されたチェッカーボード画像（NumPy配列）
#---------------------------------------------------------
def create_checkerboard(size):
    img = np.zeros((size, size))
    for i in range(size):
        for j in range(size):
            # (i + j) が偶数のとき白(1)、奇数のとき黒(0)
            if (i + j) % 2 == 0:
                img[i, j] = 1
    return img

#---------------------------------------------------------
# 関数       : estimate_fractal_dimension
# 概要       : ボックスカウント法を用いてフラクタル次元を推定する
# 入力値     : img - 二値画像（NumPy配列）
#              r1, r2 - ボックスサイズ（整数, r1 < r2）
# 戻り値     : 推定されたフラクタル次元D
#---------------------------------------------------------
def estimate_fractal_dimension(img, r1, r2):
    # N(1), N(r1), N(r2) を計算
    N1  = box_count(img, 1)
    Nr1 = box_count(img, r1)
    Nr2 = box_count(img, r2)

    # 離散化した方程式 (4.9.15) に基づき D を計算
    num = math.log(Nr2 / N1) - math.log(Nr1 / N1)
    den = math.log(r2) - math.log(r1)
    D = - num / den

    return N1, Nr1, Nr2, D

#---------------------------------------------------------
# メイン処理部分
#---------------------------------------------------------
if __name__ == "__main__":
    # 1. チェッカーボード画像の生成
    size = 64
    img = create_checkerboard(size)

    # 2. スケール r1, r2 を設定
    r1 = 1
    r2 = 2

    # 3. フラクタル次元の推定
    N1, Nr1, Nr2, D = estimate_fractal_dimension(img, r1, r2)

    # 4. 結果の表示
    print("N(1) =", N1)
    print(f"N({r1}) =", Nr1)
    print(f"N({r2}) =", Nr2)
    print("推定されたフラクタル次元 D =", D)
