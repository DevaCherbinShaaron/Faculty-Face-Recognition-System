import cv2
from insightface.app import FaceAnalysis

# Print a message to inform the user that the initialization process is beginning.
print("Loading InsightFace...")

# Initialize the FaceAnalysis application in CPU mode by passing ctx_id=-1.
# - ctx_id >= 0 specifies a GPU device ID to use (e.g., 0 for the first GPU).
# - ctx_id = -1 configures the models to run on the CPU.
app = FaceAnalysis(ctx_id=-1)

# Prepare the face analysis models. This step loads the actual model weights (like buffalo_l)
# into memory and sets the input image size.
# We pass ctx_id=-1 here as well to ensure the execution providers run on CPU.
app.prepare(ctx_id=-1, det_size=(640, 640))

# Print a success message indicating that the library and models are loaded and ready.
print("InsightFace loaded successfully!")

# Load the image from data/Shaaron.jpg using OpenCV.
# OpenCV reads images in BGR (Blue, Green, Red) format.
image_path = "data/Shaaron.jpg"
print(f"Loading image from {image_path}...")
img = cv2.imread(image_path)

# Verify if the image was loaded successfully
if img is None:
    print(f"Error: Could not load the image from '{image_path}'. Make sure the file exists and is a valid image.")
    exit(1)

# Detect faces in the image using InsightFace app.get().
# The app.get() method takes the image and returns a list of Face objects containing details
# like bounding boxes, landmarks, gender, age, and embeddings.
print("Detecting faces in the image...")
faces = app.get(img)

# Print the total number of faces detected in the image.
num_faces = len(faces)
print(f"\n--- Face Detection Results ---")
print(f"Total number of faces detected: {num_faces}")

# BEGINNER EXPLANATION: What is a Face Embedding?
#
# An "embedding" is a high-dimensional vector (a list of numbers, typically 512 for InsightFace)
# that acts as a unique digital signature or "fingerprint" of a face.
#
# How it works:
# 1. Extraction: A deep learning model analyzes a cropped face image and extracts key facial features
#    (like distance between eyes, nose shape, jawline, etc.) and represents them as numerical values.
# 2. Vector Space: These numbers place the face in a 512-dimensional coordinate space.
# 3. Recognition: Two different images of the same person will produce very similar vectors (points close
#    to each other in the 512-dimensional space). Images of different people will produce very different
#    vectors (points far apart).
# 4. Comparison: To recognize a face, we don't compare the raw pixels. Instead, we compute the distance
#    (e.g., Euclidean distance or Cosine similarity) between the embedding of the detected face and stored
#    embeddings in a database. If the distance is below a certain threshold, we have a match!

# Iterate through each detected face and print its details.
for i, face in enumerate(faces):
    # 1. Retrieve and print the bounding box coordinates: [x_min, y_min, x_max, y_max]
    # The coordinates are floats, so we cast them to integers for drawing/displaying.
    bbox = face.bbox.astype(int)
    x1, y1, x2, y2 = bbox
    
    # 2. Retrieve the embedding vector and print its shape.
    # The embedding attribute contains the 512-dimensional feature vector.
    embedding = face.embedding
    embedding_shape = embedding.shape
    
    print(f"\nFace {i+1}:")
    print(f"  - Bounding Box Coordinates: x1={x1}, y1={y1}, x2={x2}, y2={y2}")
    print(f"  - Embedding Vector Shape  : {embedding_shape}")
    print(f"  - Embedding Vector Snippet: {embedding[:5]}... (showing first 5 values)")

    # Draw a green rectangle around each face on the image.
    # Parameters: (image, start_point, end_point, color_in_BGR, thickness)
    # Green is (0, 255, 0) in BGR. Thickness is set to 2 pixels.
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

print("\n-------------------------------\n")

# Display the image in an OpenCV window.
# Parameters: (window_name, image)
cv2.imshow("Face Detection - Shaaron", img)

# Wait for a key press and then close the window.
# cv2.waitKey(0) pauses the program execution and waits indefinitely until any key is pressed.
print("Displaying image window. Press any key on the image window to close.")
cv2.waitKey(0)

# Destroys/closes all windows created by OpenCV to free system resources.
cv2.destroyAllWindows()
print("Window closed. Program finished successfully.")
