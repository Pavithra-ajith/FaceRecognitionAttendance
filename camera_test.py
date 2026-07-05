import cv2

print("Starting program...")

cap = cv2.VideoCapture(0)

print("Camera object created")

if not cap.isOpened():
    print("❌ Camera could not be opened")
    exit()

print("✅ Camera opened successfully")

ret, frame = cap.read()

print("Read status:", ret)

if ret:
    cv2.imshow("Camera", frame)
    cv2.waitKey(5000)
else:
    print("Couldn't read frame")

cap.release()
cv2.destroyAllWindows()

print("Program finished")