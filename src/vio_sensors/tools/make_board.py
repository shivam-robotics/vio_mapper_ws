import cv2
import numpy as np

# 10x7 squares + 80px white padding on all sides
board = np.ones((860, 1160), dtype=np.uint8) * 255
for y in range(7):
    for x in range(10):
        if (x + y) % 2 == 0:
            board[80 + y*100 : 80 + (y+1)*100, 80 + x*100 : 80 + (x+1)*100] = 0

cv2.imwrite("board.png", board)
print("Saved board.png with white border")
