import numpy as np
import cv2
import matplotlib.pyplot as plt

#---------------------------------------------------------
# 関数       : create_line_image_from_feature
# 概要       : 正規化された直線特徴量 F = [rho_norm, theta_norm] から
#              指定したサイズの直線画像を生成する
# 入力値     : F - 正規化直線特徴量 [rho_norm, theta_norm]（0〜1）
#             img_size - 出力画像サイズ (height, width)
# 戻り値     : line_img - 直線が描画されたグレースケール画像（NumPy配列）
#---------------------------------------------------------
def create_line_image_from_feature(F, img_size=(512, 512)):
    rho_norm, theta_norm = float(F[0]), float(F[1])
    h, w = img_size

    # 元の rho, theta に逆変換
    diag = np.sqrt(w**2 + h**2)
    rho   = (2.0 * rho_norm - 1.0) * diag      # [-diag, diag] に戻す
    theta = theta_norm * np.pi                 # [0, π) に戻す

    # 真っ黒な画像を用意
    line_img = np.zeros((h, w), dtype=np.uint8)

    # (rho, theta) → 2 点表現に変換して線を引く
    a = np.cos(theta)
    b = np.sin(theta)
    x0 = a * rho
    y0 = b * rho

    # 画面外まで伸ばした 2 点
    x1 = int(x0 + 1000 * (-b))
    y1 = int(y0 + 1000 * ( a))
    x2 = int(x0 - 1000 * (-b))
    y2 = int(y0 - 1000 * ( a))

    # 白線を描画
    cv2.line(line_img, (x1, y1), (x2, y2), 255, 2)

    return line_img

#---------------------------------------------------------
# メイン処理部分
#---------------------------------------------------------
if __name__ == "__main__":
    # 例: F はどこかで計算しておいた特徴量
    F = [0.60993403, 0.70555556]
    line_img = create_line_image_from_feature(F, img_size=(600, 600))
    
    plt.imshow(line_img, cmap="gray")
    plt.title("Reconstructed Straight Line Image")
    plt.axis("off")
    plt.show()