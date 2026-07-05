import cv2
import pickle
import torch
import pandas as pd
import os
from datetime import datetime
from PIL import Image
from facenet_pytorch import MTCNN, InceptionResnetV1

# Load saved embeddings
with open("embeddings/faces.pkl", "rb") as f:
    database = pickle.load(f)

# Load AI models
mtcnn = MTCNN(image_size=160)
resnet = InceptionResnetV1(pretrained="vggface2").eval()

# Create attendance folder if it doesn't exist
os.makedirs("attendance", exist_ok=True)

attendance_file = "attendance/attendance.csv"

cap = cv2.VideoCapture(0)

print("Press Q to quit")

while True:

    ret, frame = cap.read()

    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb)

    face = mtcnn(image)

    if face is not None:

        face = face.unsqueeze(0)

        embedding = resnet(face).detach()

        best_name = "Unknown"
        best_distance = float("inf")

        for person in database:

            for stored_embedding in database[person]:

                distance = torch.dist(embedding, stored_embedding).item()

                if distance < best_distance:
                    best_distance = distance
                    best_name = person

        # Threshold (you can adjust this later)
        if best_distance < 0.9:

            cv2.putText(frame,
                        f"{best_name}",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0,255,0),
                        2)

            now = datetime.now()

            date = now.strftime("%Y-%m-%d")
            time = now.strftime("%H:%M:%S")

            if os.path.exists(attendance_file):
                df = pd.read_csv(attendance_file)
            else:
                df = pd.DataFrame(columns=["Name","Date","Time"])

            # Prevent duplicate attendance for the same day
            already_marked = (
                (df["Name"] == best_name) &
                (df["Date"] == date)
            ).any()

            if not already_marked:

                new_row = pd.DataFrame({
                    "Name":[best_name],
                    "Date":[date],
                    "Time":[time]
                })

                df = pd.concat([df, new_row], ignore_index=True)
                df.to_csv(attendance_file, index=False)

                print(f"Attendance marked for {best_name}")

    cv2.imshow("Attendance System", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()