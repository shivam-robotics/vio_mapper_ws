import cv2
import numpy as np
import time

URL = "http://192.0.0.4:8080/video"
BOARD = (9, 6)
SQUARE_M = 0.025  # Measure square width on your screen in meters
TARGET = 20

objp = np.zeros((54, 3), np.float32)
objp[:, :2] = np.mgrid[0:9, 0:6].T.reshape(-1, 2) * SQUARE_M
objpoints, imgpoints = [], []

cap = cv2.VideoCapture(URL)
last_time = 0
print(f"Point phone at full-screen board.png (Target: {TARGET} frames)...")

while len(objpoints) < TARGET:
    ret, frame = cap.read()
    if not ret or (time.time() - last_time < 1.5):
        continue

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    found, corners = cv2.findChessboardCorners(gray, BOARD, None)

    if found:
        objpoints.append(objp)
        imgpoints.append(corners)
        last_time = time.time()
        print(f"[{len(objpoints)}/{TARGET}] Captured!")

cap.release()
err, K, D, _, _ = cv2.calibrateCamera(objpoints, imgpoints, gray.shape[::-1], None, None)
print(f"\nReprojection Error: {err:.4f} px\nK:\n{K}\nD:\n{D.ravel()}")
np.savez("cam_calib.npz", K=K, D=D)
print("Saved cam_calib.npz")
