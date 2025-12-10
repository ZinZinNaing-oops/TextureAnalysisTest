import cv2
import numpy as np
import matplotlib.pyplot as plt

#---------------------------------------------------------
# 関数       : compute_and_draw_normalized_line_feature
# 概要       : 入力画像から最も支配的（最も強い）1本の直線を検出し、
#              その直線の正規化特徴ベクトル F = [rho_norm, theta_norm] を計算する。
#              また、検出された直線を描画した画像も生成する。
# 入力値     : img - 入力画像（NumPy 配列）
# 戻り値     : (rho_norm, theta_norm) - 正規化された直線特徴ベクトル
#              line_img               - 検出された直線を描画した画像（NumPy 配列）
#---------------------------------------------------------
def compute_and_draw_normalized_line_feature(img: np.ndarray):
    # 画像がカラー（3チャンネル）の場合はグレースケールへ変換
    if img.ndim == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        # すでにグレースケールの場合はそのままコピー
        gray = img.copy()

    # ノイズ除去のためガウシアンぼかしを適用
   # gray = cv2.GaussianBlur(gray, (5, 5), 0)

    # Canny エッジ検出でエッジ画像を生成
    edges = cv2.Canny(gray, 100, 200, apertureSize=3)

    # Hough変換で直線を検出（無限長の直線）
    lines = cv2.HoughLines(edges, 1, np.pi / 180, 150)

    # 描画用に元画像をコピー（直接上書きしないため）
    img_with_line = img.copy()

    # 直線が1本も検出できなかった場合、特徴量は0にして返す
    if lines is None or len(lines) == 0:
        F = np.array([0.0, 0.0], dtype=np.float32)
        return F, img_with_line

     # 最も強い（投票数が最大の）直線を取得
    rho, theta = lines[0][0]

    # ここから特徴量正規化
    # 画像の高さと幅を取得
    h, w = gray.shape[:2]
    diag = np.sqrt(w**2 + h**2)

    # ρを [-diag, diag] → [0,1] に変換
    rho_norm = (rho + diag) / (2 * diag)
    rho_norm = np.clip(rho_norm, 0.0, 1.0)

    # θ を [0, π] の範囲に整えてから [0,1] に正規化
    theta = theta % np.pi
    theta_norm = theta / np.pi

    # 特徴ベクトル F を作成
    F = np.array([rho_norm, theta_norm], dtype=np.float32)

    # 直線の描画処理
    # 直線のパラメトリック式 x cosθ + y sinθ = ρ を利用
    a = np.cos(theta)
    b = np.sin(theta)
    x0 = a * rho
    y0 = b * rho

   # 画像全体を覆うように点を遠くまで延長する
    x1 = int(x0 + 1000 * (-b))
    y1 = int(y0 + 1000 * (a))
    x2 = int(x0 - 1000 * (-b))
    y2 = int(y0 - 1000 * (a))

    # 赤色(0,0,255)で直線を描画（太さ2px）
    cv2.line(img_with_line, (x1, y1), (x2, y2), (0, 0, 255), 2)

    return F, img_with_line

#---------------------------------------------------------
# メイン処理部分
#---------------------------------------------------------
if __name__ == "__main__":
    img = cv2.imread("images/test1_2.jpg")
    F, img_with_line = compute_and_draw_normalized_line_feature(img)

    print("Normalized feature:", F)

    # matplotlib用に BGR → RGB に変換して色を正しく表示
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_with_line_rgb = cv2.cvtColor(img_with_line, cv2.COLOR_BGR2RGB)
    
    # 画像を並べて表示
    plt.figure(figsize=(8, 4))
    plt.subplot(1, 2, 1); plt.title("Original Image")
    plt.imshow(img_rgb); plt.axis("off")
    plt.subplot(1, 2, 2); plt.title("Dominant Line")
    plt.imshow(img_with_line_rgb); plt.axis("off")
    plt.tight_layout()
    plt.show()
