import cv2
import os

print("Current folder:", os.getcwd())

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Camera could not be opened")
    exit()

print("✅ Camera opened")

ret, frame = cap.read()

print("Read status:", ret)

if ret:
    success = cv2.imwrite("test.jpg", frame)
    print("Image saved:", success)
else:
    print("Failed to capture image")

cap.release()