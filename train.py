import functions_framework
import tensorflow as tf
from PIL import Image
import numpy as np
import io
import os

# --- Global variables for the model and class labels ---
# The model is loaded once per function instance to reduce latency on subsequent calls.
model = None
MODEL_FILENAME = 'best_disease_classifier.keras'
DISEASE_CLASSES = [
    'Banded Chlorosis', 'Brown Rust', 'Brown Spot', 'Dried Leaves',
    'Grassy shoot', 'Healthy Leaves', 'Pokkah Boeng', 'Sett Rot',
    'smut', 'Viral Disease', 'Yellow Leaf'
]

def load_model():
    """
    Loads the Keras model from the local filesystem where the function is deployed.
    In a more advanced setup, you could download this from a Google Cloud Storage bucket.
    """
    global model
    if model is None:
        try:
            print(f"* Loading model: {MODEL_FILENAME}")
            # The model file should be deployed alongside this main.py
            model = tf.keras.models.load_model(MODEL_FILENAME)
            print("* Model loaded successfully.")
        except Exception as e:
            print(f"* ERROR: Could not load model: {e}")
            # The function will still deploy but will fail on prediction.
            # This helps in debugging deployment issues.
            model = None

# Load the model when the function instance starts up (a "cold start")
load_model()

def preprocess_image(image_bytes):
    """Preprocesses the image to the format the model expects."""
    img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    img = img.resize((128, 128))
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)  # Create a batch
    img_array /= 255.0  # Rescale
    return img_array

@functions_framework.http
def predict_disease(request):
    """
    HTTP Cloud Function to handle image predictions.
    This function is triggered by an HTTP request.
    """
    # Set CORS headers for the preflight request and the main request
    headers = {
        'Access-Control-Allow-Origin': '*',
        'Access-Control-Allow-Methods': 'POST, OPTIONS',
        'Access-Control-Allow-Headers': 'Content-Type',
        'Access-Control-Max-Age': '3600'
    }

    if request.method == 'OPTIONS':
        return ('', 204, headers)
        
    # --- Main request handling ---
    if request.method != 'POST':
        return ('Method not allowed', 405, headers)

    if model is None:
        return ({'error': 'Model is not loaded on the server.'}, 500, headers)

    file = request.files.get('file')

    if not file:
        return ({'error': 'No file part in the request'}, 400, headers)

    try:
        img_bytes = file.read()
        processed_image = preprocess_image(img_bytes)
        prediction = model.predict(processed_image)
        
        predicted_index = np.argmax(prediction[0])
        predicted_class = DISEASE_CLASSES[predicted_index]
        confidence = float(np.max(prediction[0])) * 100
        
        response_data = {
            'prediction': predicted_class,
            'confidence': f'{confidence:.2f}'
        }
        
        return (response_data, 200, headers)

    except Exception as e:
        print(f"An error occurred during prediction: {e}")
        return ({'error': 'Error processing the image'}, 500, headers)
