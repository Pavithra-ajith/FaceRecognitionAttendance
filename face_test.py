import cv2
from facenet_pytorch import MTCNN
from PIL import Image

# Create the face detector
mtcnn = MTCNN()

# Open the webcam
cap = cv2.VideoCapture(0)

print("Press SPACE to detect a face.")
print("Press Q to quit.")

while True:

    ret, frame = cap.read()

    if not ret:
        break

    cv2.imshow("Face Detection", frame)

    key = cv2.waitKey(1)

    if key == 32:  # SPACE

        # Convert OpenCV image (BGR) to RGB
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        image = Image.fromarray(rgb)

        face = mtcnn(image)

        if face is None:
            print("❌ No face detected")
        else:
            print("✅ Face detected!")

    elif key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()