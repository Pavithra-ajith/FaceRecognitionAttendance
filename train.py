import os
import pickle
from PIL import Image

import torch
from facenet_pytorch import MTCNN, InceptionResnetV1

# Face detector
mtcnn = MTCNN(image_size=160)

# Face recognition model
resnet = InceptionResnetV1(pretrained="vggface2").eval()

embeddings = {}

dataset_path = "dataset"

for person in os.listdir(dataset_path):

    person_folder = os.path.join(dataset_path, person)

    if not os.path.isdir(person_folder):
        continue

    person_embeddings = []

    print(f"Processing {person}")

    for image_name in os.listdir(person_folder):

        image_path = os.path.join(person_folder, image_name)

        image = Image.open(image_path)

        face = mtcnn(image)

        if face is None:
            print(f"No face found in {image_name}")
            continue

        face = face.unsqueeze(0)

        embedding = resnet(face)

        person_embeddings.append(embedding.detach())

    embeddings[person] = person_embeddings

with open("embeddings/faces.pkl", "wb") as f:
    pickle.dump(embeddings, f)

print("Embeddings saved successfully!")