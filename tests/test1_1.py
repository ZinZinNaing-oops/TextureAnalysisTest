import cv2
import numpy as np
import matplotlib.pyplot as plt

#---------------------------------------------------------
# 関数       : detect_straight_lines
# 概要       : 入力画像に対してハフ変換(Hough Transform)を用いて
#              直線を検出し、その結果を描画した画像を返す
# 入力値     : img - 入力画像（NumPy配列, グレースケールまたはカラー画像）
# 戻り値     : 直線検出結果を描画した画像
#---------------------------------------------------------
def detect_straight_lines(img: np.ndarray):
    #グレースケール変換
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    #エッジ検出（Canny）
    edges = cv2.Canny(gray, 100, 200)

    #ハフ変換による直線検出
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi/180,
        threshold=80,
        minLineLength=30,
        maxLineGap=10
    )

    img_hough = img.copy()

    if lines is not None:
        for x1, y1, x2, y2 in lines[:, 0]:
            cv2.line(img_hough, (x1, y1), (x2, y2), (0, 0, 255), 2)
    return img_hough

#---------------------------------------------------------
# メイン処理部分
#---------------------------------------------------------
if __name__ == "__main__":
    #画像読込
    img_bgr = cv2.imread("images/test1_1.jpg")
    if img_bgr is None:
        raise FileNotFoundError("images/test1_1.jpg not found")
    
    imgstraightlines = detect_straight_lines(img_bgr)
        
    #結果表示
    plt.figure(figsize=(8, 4))
    plt.subplot(1, 2, 1); plt.title("Original Image")
    plt.imshow(img_bgr); plt.axis("off")
    plt.subplot(1, 2, 2); plt.title("Hough Lines Image"); 
    plt.imshow(cv2.cvtColor(imgstraightlines, cv2.COLOR_BGR2RGB)); plt.axis("off")
    plt.tight_layout()
    plt.show()
