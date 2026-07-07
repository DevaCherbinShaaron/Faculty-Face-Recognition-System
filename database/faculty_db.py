import os
import json
import cv2
from insightface.app import FaceAnalysis

# Define paths for our database and the input image.
# We place the JSON file inside the 'database' directory to keep things organized.
IMAGE_PATH = "data/Shaaron.jpg"
DB_PATH = "database/faculty_data.json"

print("Loading InsightFace...")
# 2. Initialize the FaceAnalysis application in CPU mode (ctx_id=-1).
# We also call app.prepare() to load the actual detection models into memory.
app = FaceAnalysis(ctx_id=-1)
app.prepare(ctx_id=-1, det_size=(640, 640))
print("InsightFace loaded successfully!")

# 1. Load the image from data/Shaaron.jpg using OpenCV.
# OpenCV's cv2.imread loads the image array. If the file path is incorrect, it returns None.
print(f"Loading image from {IMAGE_PATH}...")
img = cv2.imread(IMAGE_PATH)

if img is None:
    print(f"Error: Could not load the image from '{IMAGE_PATH}'. Please ensure it exists.")
    exit(1)

# 3. Detect the face and extract the embedding.
print("Detecting faces and extracting features...")
faces = app.get(img)

# Ensure that at least one face was detected in the image before proceeding.
if len(faces) == 0:
    print("Error: No faces detected in the image. Please try another image.")
    exit(1)

# We grab the first detected face (index 0) assuming there is only one person in the image.
detected_face = faces[0]

# Extract the face embedding vector.
# This is a NumPy array of 512 dimensions representing the face's unique features.
face_embedding = detected_face.embedding

# 4. Ask for the faculty name using Python's built-in input() function.
# This will pause execution in the terminal and wait for the user to type the name and press Enter.
faculty_name = input("Enter the faculty name: ").strip()

if not faculty_name:
    print("Error: Faculty name cannot be empty.")
    exit(1)

# 5. Convert the embedding to a standard Python list.
# IMPORTANT: NumPy arrays are NOT directly serializable into JSON format.
# We call the .tolist() method to convert the NumPy float32 array into a standard Python list of floats
# so it can be successfully saved in a JSON text file.
embedding_list = face_embedding.tolist()

# 6. Read existing records from database/faculty_data.json.
# We ensure the 'database' folder exists by using os.makedirs.
os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)

# If the JSON database file already exists, we load its contents so we don't lose old records.
# If it does not exist, we initialize an empty list to store our records.
if os.path.exists(DB_PATH):
    try:
        print(f"Reading existing records from {DB_PATH}...")
        with open(DB_PATH, "r") as json_file:
            faculty_records = json.load(json_file)
    except json.JSONDecodeError:
        # If the file is empty or corrupted, start fresh.
        print("Warning: JSON file was empty or invalid. Starting a new database structure.")
        faculty_records = []
else:
    print("No existing database file found. Creating a new database structure.")
    faculty_records = []

# 7. Append a new faculty record containing name and embedding.
# Each record is represented as a dictionary.
new_record = {
    "name": faculty_name,
    "embedding": embedding_list
}
faculty_records.append(new_record)

# 8. Save the updated data back to faculty_data.json.
# We open the file in write mode ("w") which overwrites the file with our updated list of records.
# 'indent=4' structures the JSON beautifully, making it easy to read for humans.
print(f"Saving updated database to {DB_PATH}...")
with open(DB_PATH, "w") as json_file:
    json.dump(faculty_records, json_file, indent=4)

# 9. Print a success message.
print(f"Success! Registered '{faculty_name}' in the database.")
