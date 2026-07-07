import json
import cv2
import numpy as np
from insightface.app import FaceAnalysis

# Define paths for the image we want to recognize and the database file.
IMAGE_PATH = "data/Shaaron.jpg"
DB_PATH = "database/faculty_data.json"

# BEGINNER EXPLANATION: Cosine Similarity
# 
# Cosine similarity is a metric used to measure how similar two vectors are.
# It calculates the cosine of the angle between two vectors in a high-dimensional space.
# - A score of 1.0 means the vectors point in the exact same direction (perfect match).
# - A score of 0.0 means the vectors are orthogonal (completely unrelated).
# - A score of -1.0 means they point in opposite directions.
#
# Math formula: (A dot B) / (norm(A) * norm(B))
def calculate_cosine_similarity(emb1, emb2):
    # Convert vectors to NumPy arrays to perform mathematical operations
    vec1 = np.array(emb1)
    vec2 = np.array(emb2)
    
    # Calculate the dot product: sum(vec1[i] * vec2[i])
    dot_product = np.dot(vec1, vec2)
    
    # Calculate the magnitude (Euclidean norm) of each vector: sqrt(sum(vec[i]^2))
    norm_vec1 = np.linalg.norm(vec1)
    norm_vec2 = np.linalg.norm(vec2)
    
    # Cosine Similarity is dot product divided by the product of magnitudes
    if norm_vec1 == 0 or norm_vec2 == 0:
        # Avoid division by zero
        return 0.0
    return dot_product / (norm_vec1 * norm_vec2)

print("Loading InsightFace...")
# 2. Initialize the FaceAnalysis application in CPU mode (ctx_id=-1) and prepare models.
app = FaceAnalysis(ctx_id=-1)
app.prepare(ctx_id=-1, det_size=(640, 640))
print("InsightFace loaded successfully!")

# 1. Load the image we want to recognize.
print(f"Loading query image from {IMAGE_PATH}...")
img = cv2.imread(IMAGE_PATH)

if img is None:
    print(f"Error: Could not load the image from '{IMAGE_PATH}'.")
    exit(1)

# 3. Detect the face and generate the embedding.
print("Detecting face and generating embedding vector...")
faces = app.get(img)

if len(faces) == 0:
    print("Error: No faces detected in the query image.")
    exit(1)

# Extract the embedding vector for the first detected face.
query_embedding = faces[0].embedding

# 4. Load faculty records from database/faculty_data.json.
print(f"Loading faculty records from database...")
try:
    with open(DB_PATH, "r") as json_file:
        faculty_records = json.load(json_file)
except (FileNotFoundError, json.JSONDecodeError):
    print(f"Error: Database file not found or corrupted at '{DB_PATH}'. Please run database setup first.")
    exit(1)

if not faculty_records:
    print("Error: The database is empty. No faculty registered.")
    exit(1)

# Variables to keep track of the best matching record
best_match_name = None
highest_similarity = -1.0

# 5. Compare the new embedding with all stored embeddings using cosine similarity.
# 6. Find the highest similarity score.
print("Comparing query face embedding with database entries...")
for record in faculty_records:
    stored_name = record["name"]
    stored_embedding = record["embedding"]
    
    # Calculate similarity score between the query face and the current database record
    similarity = calculate_cosine_similarity(query_embedding, stored_embedding)
    print(f"  - Similarity with '{stored_name}': {similarity:.4f}")
    
    # If this similarity is higher than any we've seen before, update our best match
    if similarity > highest_similarity:
        highest_similarity = similarity
        best_match_name = stored_name

# 7 & 8. Threshold comparison.
# If similarity is greater than 0.6, print the faculty name and similarity score.
# Otherwise, classify as "Unknown Faculty".
THRESHOLD = 0.6
print("\n--- Recognition Result ---")
if highest_similarity >= THRESHOLD:
    print(f"Match Found!")
    print(f"Faculty Name: {best_match_name}")
    print(f"Confidence Score (Similarity): {highest_similarity:.4f}")
else:
    print("Unknown Faculty")
    print(f"Closest match was '{best_match_name}' with a low similarity score of {highest_similarity:.4f}")
