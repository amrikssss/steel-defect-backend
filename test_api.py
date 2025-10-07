import requests
import numpy as np
from PIL import Image
import io
import json

def create_test_image():
    """Create a test image for API testing."""
    # Create a random image (200x200 RGB)
    test_image = Image.fromarray(np.random.randint(0, 255, (200, 200, 3), dtype=np.uint8))
    
    # Convert to bytes
    img_byte_arr = io.BytesIO()
    test_image.save(img_byte_arr, format='PNG')
    img_byte_arr.seek(0)
    
    return img_byte_arr

def test_api():
    """Test the steel defect prediction API."""
    base_url = "http://localhost:8000"
    
    print("🧪 Testing Steel Defect Prediction API")
    print("=" * 50)
    
    # Test 1: Health check
    print("\n1. Testing health endpoint...")
    try:
        response = requests.get(f"{base_url}/health")
        if response.status_code == 200:
            data = response.json()
            print(f"✅ Health check passed: {data}")
        else:
            print(f"❌ Health check failed: {response.status_code}")
            return
    except Exception as e:
        print(f"❌ Health check error: {e}")
        return
    
    # Test 2: Get classes
    print("\n2. Testing classes endpoint...")
    try:
        response = requests.get(f"{base_url}/classes")
        if response.status_code == 200:
            data = response.json()
            print(f"✅ Classes retrieved: {data['classes']}")
        else:
            print(f"❌ Classes endpoint failed: {response.status_code}")
    except Exception as e:
        print(f"❌ Classes endpoint error: {e}")
    
    # Test 3: Prediction with test image
    print("\n3. Testing prediction endpoint...")
    try:
        # Create test image
        test_image = create_test_image()
        
        # Prepare files for upload
        files = {'file': ('test_image.png', test_image, 'image/png')}
        
        # Make prediction request
        response = requests.post(f"{base_url}/predict", files=files)
        
        if response.status_code == 200:
            data = response.json()
            print("✅ Prediction successful!")
            print(f"   Predicted class: {data['predicted_class']}")
            print(f"   Confidence: {data['confidence']:.4f}")
            print(f"   Class index: {data['predicted_class_index']}")
            print("\n   All probabilities:")
            for class_name, prob in data['all_probabilities'].items():
                print(f"     {class_name}: {prob:.4f}")
        else:
            print(f"❌ Prediction failed: {response.status_code}")
            print(f"   Response: {response.text}")
            
    except Exception as e:
        print(f"❌ Prediction error: {e}")
    
    # Test 4: Test with invalid file
    print("\n4. Testing with invalid file...")
    try:
        # Create a text file instead of image
        files = {'file': ('test.txt', io.BytesIO(b'This is not an image'), 'text/plain')}
        
        response = requests.post(f"{base_url}/predict", files=files)
        
        if response.status_code == 400:
            print("✅ Invalid file correctly rejected")
        else:
            print(f"❌ Invalid file not rejected: {response.status_code}")
            
    except Exception as e:
        print(f"❌ Invalid file test error: {e}")
    
    print("\n" + "=" * 50)
    print("🏁 API testing completed!")

if __name__ == "__main__":
    test_api() 