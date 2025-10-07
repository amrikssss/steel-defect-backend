from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import tensorflow as tf
import numpy as np
from PIL import Image
import io
import logging
from typing import Dict, Any
import os

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Steel Defect Prediction API",
    description="API for predicting steel surface defects using MobileNetV2 model",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variable to store the loaded model
model = None

# Class names for the 6 defect types
CLASS_NAMES = [
    "crazing",
    "inclusion", 
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches"
]

def load_model():
    """Load the trained model from the saved file."""
    global model
    try:
        # Try different model file paths
        model_paths = [
            "neu_model.keras",  # New format
            "neu_model_fixed.h5",  # Fixed legacy format
            "neu_model.h5"  # Original
        ]
        
        model_path = None
        for path in model_paths:
            if os.path.exists(path):
                model_path = path
                break
        
        if model_path is None:
            raise FileNotFoundError(f"No model file found. Tried: {', '.join(model_paths)}")
        
        logger.info(f"Loading model from {model_path}...")
        
        # Try different loading strategies for compatibility
        try:
            # First try: standard load with compile=False
            model = tf.keras.models.load_model(model_path, compile=False)
            logger.info("Model loaded successfully with standard method!")
        except Exception as e1:
            logger.warning(f"Standard loading failed: {str(e1)}")
            try:
                # Second try: load with custom_objects to handle version differences
                model = tf.keras.models.load_model(
                    model_path, 
                    compile=False,
                    custom_objects={'tf': tf}
                )
                logger.info("Model loaded successfully with custom_objects!")
            except Exception as e2:
                logger.warning(f"Custom objects loading failed: {str(e2)}")
                try:
                    # Third try: load weights only and rebuild model
                    logger.info("Attempting to rebuild model architecture...")
                    
                    # Define the model architecture based on your notebook
                    base_model = tf.keras.applications.MobileNetV2(
                        input_shape=(200, 200, 3),
                        include_top=False,
                        weights='imagenet'
                    )
                    base_model.trainable = False
                    
                    model = tf.keras.Sequential([
                        base_model,
                        tf.keras.layers.GlobalAveragePooling2D(),
                        tf.keras.layers.Dense(256, activation='relu'),
                        tf.keras.layers.Dropout(0.5),
                        tf.keras.layers.Dense(6, activation='softmax')
                    ])
                    
                    # Load weights
                    model.load_weights(model_path)
                    logger.info("Model loaded successfully by rebuilding architecture!")
                except Exception as e3:
                    logger.error(f"All loading methods failed: {str(e3)}")
                    raise e3
        
        return model
    except Exception as e:
        logger.error(f"Error loading model: {str(e)}")
        raise

def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """Preprocess the uploaded image for model prediction."""
    try:
        # Open image from bytes
        image = Image.open(io.BytesIO(image_bytes))
        
        # Convert to RGB if necessary
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Resize to model input size (200x200)
        image = image.resize((200, 200))
        
        # Convert to numpy array and normalize
        image_array = np.array(image) / 255.0
        
        # Add batch dimension
        image_array = np.expand_dims(image_array, axis=0)
        
        return image_array
    except Exception as e:
        logger.error(f"Error preprocessing image: {str(e)}")
        raise

@app.on_event("startup")
async def startup_event():
    """Load the model when the application starts."""
    load_model()

@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "message": "Steel Defect Prediction API",
        "version": "1.0.0",
        "endpoints": {
            "/predict": "POST - Upload an image to predict steel defects",
            "/health": "GET - Check API health status",
            "/classes": "GET - Get list of defect classes"
        }
    }

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "message": "API is running successfully"
    }

@app.get("/classes")
async def get_classes():
    """Get the list of defect classes."""
    return {
        "classes": CLASS_NAMES,
        "total_classes": len(CLASS_NAMES)
    }

@app.post("/predict", response_model=Dict[str, Any])
async def predict_defect(file: UploadFile = File(...)):
    """
    Predict steel surface defects from uploaded image.
    
    Args:
        file: Image file (JPEG, PNG, etc.)
    
    Returns:
        Dictionary containing prediction results
    """
    # Check if model is loaded
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    # Validate file type
    if not file.content_type.startswith('image/'):
        raise HTTPException(
            status_code=400, 
            detail="File must be an image (JPEG, PNG, etc.)"
        )
    
    try:
        # Read file content
        image_bytes = await file.read()
        
        # Preprocess image
        processed_image = preprocess_image(image_bytes)
        
        # Make prediction
        predictions = model.predict(processed_image, verbose=0)
        
        # Get predicted class index and confidence
        predicted_class_index = np.argmax(predictions[0])
        confidence = float(predictions[0][predicted_class_index])
        
        # Get class name
        predicted_class = CLASS_NAMES[predicted_class_index]
        
        # Get all class probabilities
        class_probabilities = {
            class_name: float(prob) 
            for class_name, prob in zip(CLASS_NAMES, predictions[0])
        }
        
        return {
            "predicted_class": predicted_class,
            "predicted_class_index": int(predicted_class_index),
            "confidence": confidence,
            "all_probabilities": class_probabilities,
            "filename": file.filename,
            "file_size": len(image_bytes)
        }
        
    except Exception as e:
        logger.error(f"Error during prediction: {str(e)}")
        raise HTTPException(
            status_code=500, 
            detail=f"Error processing image: {str(e)}"
        )

@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Global exception handler."""
    logger.error(f"Unhandled exception: {str(exc)}")
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"}
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000) 