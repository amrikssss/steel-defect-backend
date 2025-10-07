#!/usr/bin/env python3
"""
Startup script for Steel Defect Prediction API
Checks dependencies and starts the FastAPI server
"""

import sys
import os
import subprocess
import importlib.util

def check_python_version():
    """Check if Python version is compatible."""
    if sys.version_info < (3, 8):
        print("❌ Error: Python 3.8 or higher is required")
        print(f"   Current version: {sys.version}")
        return False
    print(f"✅ Python version: {sys.version.split()[0]}")
    return True

def check_dependencies():
    """Check if required packages are installed."""
    required_packages = [
        'fastapi',
        'uvicorn',
        'tensorflow',
        'pillow',
        'numpy',
        'pydantic'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        spec = importlib.util.find_spec(package)
        if spec is None:
            missing_packages.append(package)
        else:
            print(f"✅ {package} is installed")
    
    if missing_packages:
        print(f"\n❌ Missing packages: {', '.join(missing_packages)}")
        print("Please install them using:")
        print("pip install -r requirements.txt")
        return False
    
    return True

def check_model_file():
    """Check if the model file exists."""
    model_path = "neu_model.h5"
    if not os.path.exists(model_path):
        print(f"❌ Model file not found: {model_path}")
        print("Please ensure neu_model.h5 is in the current directory")
        return False
    print(f"✅ Model file found: {model_path}")
    return True

def install_dependencies():
    """Install missing dependencies."""
    print("\n📦 Installing dependencies...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✅ Dependencies installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install dependencies: {e}")
        return False

def start_server():
    """Start the FastAPI server."""
    print("\n🚀 Starting Steel Defect Prediction API...")
    print("=" * 50)
    print("API will be available at:")
    print("  • http://localhost:8000")
    print("  • Interactive docs: http://localhost:8000/docs")
    print("  • Alternative docs: http://localhost:8000/redoc")
    print("\nPress Ctrl+C to stop the server")
    print("=" * 50)
    
    try:
        # Import and run the FastAPI app
        from main import app
        import uvicorn
        
        uvicorn.run(
            app,
            host="0.0.0.0",
            port=8000,
            log_level="info"
        )
    except KeyboardInterrupt:
        print("\n\n🛑 Server stopped by user")
    except Exception as e:
        print(f"\n❌ Error starting server: {e}")
        return False
    
    return True

def main():
    """Main startup function."""
    print("🔧 Steel Defect Prediction API Startup")
    print("=" * 40)
    
    # Check Python version
    if not check_python_version():
        sys.exit(1)
    
    # Check dependencies
    if not check_dependencies():
        print("\nWould you like to install missing dependencies? (y/n): ", end="")
        response = input().lower().strip()
        if response in ['y', 'yes']:
            if not install_dependencies():
                sys.exit(1)
        else:
            sys.exit(1)
    
    # Check model file
    if not check_model_file():
        sys.exit(1)
    
    # Start server
    start_server()

if __name__ == "__main__":
    main() 