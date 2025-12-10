import numpy as np
import matplotlib.pyplot as plt
import math

# -----------------------------------
# 1. Make a checkerboard image
# -----------------------------------
size = 64              # 64 x 64 pixels
img = np.zeros((size, size))

for i in range(size):
    for j in range(size):
        # (i + j) even -> white (=1), odd -> black (=0)
        if (i + j) % 2 == 0:
            img[i, j] = 1

# -----------------------------------
# 2. Box counting: N(r)
# -----------------------------------
def box_count(image, r):
    H, W = image.shape
    count = 0
    for y in range(0, H, r):
        for x in range(0, W, r):
            if image[y:y+r, x:x+r].max() > 0:
                count += 1
    return count

# use scales that divide 64 nicely
r_values = [1, 2, 4, 8, 16, 32]
N_values = [box_count(img, r) for r in r_values]

print("r   N(r)")
for r, N in zip(r_values, N_values):
    print(f"{r:2d}  {N}")

# -----------------------------------
# 3. Estimate fractal dimension
#    D ≈ (log N(r1) - log N(r2)) / (log r2 - log r1)
#    (do linear regression in log-log space)
# -----------------------------------
log_r = [math.log(r) for r in r_values]
log_N = [math.log(N) for N in N_values]

# simple least-squares line fit: log N = a + b log r
n = len(log_r)
sum_x = sum(log_r)
sum_y = sum(log_N)
sum_xx = sum(x*x for x in log_r)
sum_xy = sum(x*y for x, y in zip(log_r, log_N))

b = (n*sum_xy - sum_x*sum_y) / (n*sum_xx - sum_x*sum_x)  # slope
D = -b  # fractal dimension is -slope in box-counting

print("Estimated fractal dimension D ≈", D)

# -----------------------------------
# 4. Show the checkerboard
# -----------------------------------
plt.imshow(img, cmap="gray_r")
plt.axis("off")
plt.show()
