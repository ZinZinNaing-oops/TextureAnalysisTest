import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

#---------------------------------------------------------
# 関数：画像ファイルを読み込み、グレースケール2次元配列として返す
#---------------------------------------------------------
def load_gray_image(path: str) -> np.ndarray:
    img = Image.open(path).convert("L")          # 画像を開き、8bitのグレースケール("L")に変換
    return np.asarray(img, dtype=np.float64)     # NumPy配列(float64)として返す

#---------------------------------------------------------
# 関数       : autocorrelation_matrix
# 概要       : 入力画像に対して自己相関値 R(m, n) を計算し、
#              その結果を行列（2次元配列）として返す。
#              m, n の範囲は -max_shift ～ +max_shift。
#
# 入力値     : img         - 入力画像（2次元 NumPy 配列）
#              d          - 画素間隔（シフト距離）
#              max_shift  - 最大シフト量 M（m, n の範囲を決める）
#
# 戻り値     : R           - 自己相関行列（形状： (2*max_shift+1, 2*max_shift+1)）
#---------------------------------------------------------
def autocorrelation_matrix(img: np.ndarray, d: int, max_shift: int) -> np.ndarray:
    Height, Width = img.shape                      # 画像の高さ(H)、幅(W)
    size = 2 * max_shift + 1                       # 出力行列のサイズ
    R = np.zeros((size, size), dtype=np.float64)   # 自己相関値を格納する行列

    # m: x方向シフト, n: y方向シフト
    # 範囲は -max_shift ～ +max_shift
    for mi, m in enumerate(range(-max_shift, max_shift + 1)):
        for ni, n in enumerate(range(-max_shift, max_shift + 1)):

            dx = m * d   # x方向のシフト量 (md)
            dy = n * d   # y方向のシフト量 (nd)

            # シフト後の画像と元画像が重なる領域を求める
            # （重なる部分だけを抽出して相関を計算する）        
            if dx >= 0:  # x方向シフトが正（右方向）
                x1a, x1b = 0, Width - dx   # 元画像パッチの x 範囲
                x2a, x2b = dx,Width        # シフト画像パッチの x 範囲
            else:
                x1a, x1b = -dx,Width       # 元画像パッチ（dxが負なら左側を削る）
                x2a, x2b = 0,Width + dx    # シフト画像パッチ
            
            if dy >= 0:  # y方向シフトが正（下方向）
                y1a, y1b = 0, Height - dy  
                y2a, y2b = dy,Height
            else:
                y1a, y1b = -dy,Height
                y2a, y2b = 0,  Height + dy

            # 2つのパッチを切り出す（重なり領域）
            patch1 = img[y1a:y1b, x1a:x1b]      # 元画像パッチ
            patch2 = img[y2a:y2b, x2a:x2b]      # シフト画像パッチ

            # 重なり領域が存在しない場合は 0 を代入
            if patch1.size == 0 or patch2.size == 0:
                R[ni, mi] = 0.0
                continue

            # 正規化付き自己相関の計算（式 4.4.2）
            # R(m,n) = Σ f · f_shift / sqrt( Σf^2 · Σf_shift^2 )
            num = np.sum(patch1 * patch2)                        # 分子：積の総和
            den = np.sqrt(np.sum(patch1**2) * np.sum(patch2**2)) # 分母：平方和の平方根

            # 分母が0の場合（真っ黒画像など） → 0 とする
            if den == 0:
                R[ni, mi] = 0.0
            else:
                R[ni, mi] = num / den   # 正規化自己相関値

    return R

#---------------------------------------------------------
# メイン処理部分
#---------------------------------------------------------
if __name__ == "__main__":

    image_path = "images/test1_2.jpg"  # 入力画像のパス
    d = 1                              # 画素間隔
    max_shift = 10                     # シフト最大値 M

    img = load_gray_image(image_path)  # 画像読み込み
    R = autocorrelation_matrix(img, d, max_shift)  # 自己相関行列の計算

    print("Autocorrelation matrix shape:", R.shape)  # 行列サイズ表示
    print(R)                                         # 計算結果を表示

    plt.figure(figsize=(5,5))
    plt.title("Autocorrelation R(m,n)")
    plt.imshow(R)
    plt.colorbar()
    plt.show()

