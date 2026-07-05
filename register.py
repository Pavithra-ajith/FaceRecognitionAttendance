import cv2
import os

# Ask the user for the student's name
name = input("Enter student name: ")

# Create folder if it doesn't exist
folder = os.path.join("dataset", name)

os.makedirs(folder, exist_ok=True)

# Open webcam
cap = cv2.VideoCapture(0)

count = 0

print("Press SPACE to capture an image.")
print("Press Q to quit.")

while True:

    ret, frame = cap.read()

    if not ret:
        print("Could not read camera.")
        break

    cv2.imshow("Register Student", frame)

    key = cv2.waitKey(1)

    # SPACE key
    if key == 32:

        count += 1

        filename = os.path.join(folder, f"image_{count}.jpg")

        cv2.imwrite(filename, frame)

        print(f"Saved {filename}")

    # Q key
    elif key == ord('q'):
        break

    if count == 20:
        print("20 images captured.")
        break

cap.release()
cv2.destroyAllWindows()