import os
import json
import cv2
import numpy as np
from insightface.app import FaceAnalysis

# Define paths for the video file and the database file.
# Note: You can replace VIDEO_PATH with 0 to use your computer's webcam in real-time!
VIDEO_PATH = "data/test_video.mp4"
DB_PATH = "database/faculty_data.json"
THRESHOLD = 0.6  # Similarity threshold above which a face is considered recognized.

# Cosine similarity helper function to compare two embedding vectors
def calculate_cosine_similarity(emb1, emb2):
    vec1 = np.array(emb1)
    vec2 = np.array(emb2)
    
    # Calculate the dot product: sum(vec1[i] * vec2[i])
    dot_product = np.dot(vec1, vec2)
    
    # Calculate the magnitude (Euclidean norm) of each vector: sqrt(sum(vec[i]^2))
    norm_vec1 = np.linalg.norm(vec1)
    norm_vec2 = np.linalg.norm(vec2)
    
    if norm_vec1 == 0 or norm_vec2 == 0:
        return 0.0
    return dot_product / (norm_vec1 * norm_vec2)

print("Loading InsightFace...")
# Initialize InsightFace in CPU mode (ctx_id=-1)
app = FaceAnalysis(ctx_id=-1)
app.prepare(ctx_id=-1, det_size=(640, 640))
print("InsightFace loaded successfully!")

# Load faculty database from database/faculty_data.json
print("Loading faculty records from database...")
try:
    with open(DB_PATH, "r") as json_file:
        faculty_records = json.load(json_file)
except (FileNotFoundError, json.JSONDecodeError):
    print(f"Error: Database file not found or corrupted at '{DB_PATH}'. Please run database setup first.")
    exit(1)

# Initialize OpenCV video capture
# If the video file doesn't exist, we fall back to the primary webcam (device 0) as a convenience.
if not os.path.exists(VIDEO_PATH) and VIDEO_PATH != 0:
    print(f"Warning: Video file '{VIDEO_PATH}' not found. Falling back to webcam...")
    cap = cv2.VideoCapture(0)
else:
    print(f"Opening video file: {VIDEO_PATH}")
    cap = cv2.VideoCapture(VIDEO_PATH)

# Check if video input opened successfully
if not cap.isOpened():
    print("Error: Could not open video source.")
    exit(1)

print("Processing video stream. Press 'q' on the video window to quit.")

# Process video frames one by one in a loop
while True:
    # Read the next frame from the video source
    ret, frame = cap.read()
    
    # If ret is False, we have reached the end of the video or the source is unavailable
    if not ret:
        print("End of video stream or cannot read frame. Exiting loop...")
        break

    # Detect faces in the current frame using InsightFace
    # app.get() returns a list of Face objects (can detect multiple faces in one frame!)
    faces = app.get(frame)

    # Process each detected face
    for face in faces:
        # Retrieve bounding box coordinates and cast them to integers
        bbox = face.bbox.astype(int)
        x1, y1, x2, y2 = bbox

        # Extract the 512-dimensional embedding vector for the detected face
        query_embedding = face.embedding

        # --- REFACTOR: Separate "best match search" from "recognition decision" ---
        # Instead of deciding inside the database loop, we divide this process into two distinct steps:
        # 1. Best Match Search: Find the most similar face in the database.
        # 2. Recognition Decision: Check if the similarity score is high enough to count as a match.

        # Step 1: Initialize search variables. We assume we have no match yet.
        best_match_name = None
        highest_similarity = -1.0

        # Step 2: Loop through the database to find the closest match.
        # Inside this loop, we ONLY update highest_similarity and best_match_name.
        # We do not make any decision here about whether it meets the threshold.
        for record in faculty_records:
            stored_name = record["name"]
            stored_embedding = record["embedding"]

            # Compute similarity
            similarity = calculate_cosine_similarity(query_embedding, stored_embedding)

            # Update our tracker if this record has a higher similarity score than the previous ones
            if similarity > highest_similarity:
                highest_similarity = similarity
                best_match_name = stored_name

        # Step 3: Recognition Decision
        # Once the loop has finished, we now evaluate if our best match meets or exceeds the THRESHOLD.
        if best_match_name is not None and highest_similarity >= THRESHOLD:
            # Recognized Face: Green rectangle (BGR: 0, 255, 0)
            box_color = (0, 255, 0)
            label = f"{best_match_name} ({highest_similarity:.2f})"
        else:
            # Unknown Face: Red rectangle (BGR: 0, 0, 255)
            box_color = (0, 0, 255)
            label = f"Unknown ({highest_similarity:.2f})" if highest_similarity > 0 else "Unknown"

        # Draw the bounding box around the face
        cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)

        # Draw the label text above the bounding box
        # Parameters: (image, text, position_coord, font, scale, color, thickness)
        # We place the label 10 pixels above the top-left corner of the bounding box (y1 - 10)
        cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, box_color, 2)

    # Display the processed frame in a window
    cv2.imshow("Faculty Video Face Recognition", frame)

    # cv2.waitKey(1) waits for 1 millisecond and checks if a key was pressed.
    # 0xFF == ord('q') checks if the 'q' key was pressed to break out of the loop.
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("Quit key 'q' pressed. Closing window...")
        break

# Release the video capture object and destroy all OpenCV windows to free resources
cap.release()
cv2.destroyAllWindows()
print("Video recognition module shutdown successfully.")
