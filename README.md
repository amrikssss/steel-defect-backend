# 🔧 Steel Defect Detection System

A complete AI-powered steel surface defect detection system using MobileNetV2 deep learning model with FastAPI backend and modern web interface.

![Steel Defect Detection](https://img.shields.io/badge/AI-Powered-blue?style=for-the-badge&logo=tensorflow)
![FastAPI](https://img.shields.io/badge/FastAPI-0.104.1-green?style=for-the-badge&logo=fastapi)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.17.1-orange?style=for-the-badge&logo=tensorflow)
![Python](https://img.shields.io/badge/Python-3.8+-blue?style=for-the-badge&logo=python)

## 🎯 Features

- **AI-Powered Detection**: MobileNetV2 model trained on steel surface images
- **6 Defect Types**: Crazing, Inclusion, Patches, Pitted Surface, Rolled-in Scale, Scratches
- **FastAPI Backend**: High-performance REST API with automatic documentation
- **Modern Web Interface**: Responsive design with drag-and-drop functionality
- **Real-time Analysis**: Instant defect classification with confidence scores
- **Report Generation**: Download detailed analysis reports
- **Cross-platform**: Works on Windows, macOS, and Linux

## 📋 Defect Types Detected

| Defect Type         | Description                | Impact                          |
| ------------------- | -------------------------- | ------------------------------- |
| **Crazing**         | Fine cracks on the surface | Structural integrity compromise |
| **Inclusion**       | Foreign material embedded  | Weak points in material         |
| **Patches**         | Surface patches or spots   | Coating/material issues         |
| **Pitted Surface**  | Small holes or depressions | Corrosion risk                  |
| **Rolled-in Scale** | Scale rolled into surface  | Finish quality issues           |
| **Scratches**       | Linear surface damage      | Appearance and performance      |

## 🏗️ Architecture

```
Steel Defect Detection System/
├── main.py                 # FastAPI application
├── requirements.txt        # Python dependencies
├── neu_model.h5           # Trained model file
├── convert_model.py       # Model conversion utility
├── test_api.py           # API testing script
├── start_api.py          # Startup script
├── website/              # Web interface
│   ├── index.html        # Main website
│   ├── styles.css        # Styling
│   ├── script.js         # Frontend logic
│   └── server.py         # Web server
└── README.md             # This file
```

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- Git
- Modern web browser

### Installation

1. **Clone the repository**

   ```bash
   git clone https://github.com/yourusername/steel-defect-detection.git
   cd steel-defect-detection
   ```

2. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

3. **Start the API server**

   ```bash
   python main.py
   ```

   The API will be available at `http://localhost:8000`

4. **Start the web interface**
   ```bash
   cd website
   python server.py
   ```
   The website will be available at `http://localhost:3000`

## 📖 Usage

### Web Interface (Recommended)

1. Open your browser and go to `http://localhost:3000`
2. Drag and drop a steel surface image or click to select
3. Click "Analyze Defect" to process the image
4. View results with confidence scores and defect descriptions
5. Download the analysis report if needed

### API Usage

#### Health Check

```bash
curl http://localhost:8000/health
```

#### Get Defect Classes

```bash
curl http://localhost:8000/classes
```

#### Predict Defect

```bash
curl -X POST "http://localhost:8000/predict" \
     -F "file=@path/to/your/steel_image.jpg"
```

#### Python Example

```python
import requests

# Upload image for prediction
with open('steel_image.jpg', 'rb') as f:
    files = {'file': f}
    response = requests.post('http://localhost:8000/predict', files=files)

if response.status_code == 200:
    result = response.json()
    print(f"Predicted defect: {result['predicted_class']}")
    print(f"Confidence: {result['confidence']:.2%}")
```

### API Documentation

Once the server is running, visit:

- **Interactive Docs**: `http://localhost:8000/docs`
- **Alternative Docs**: `http://localhost:8000/redoc`

## 🔧 Configuration

### Model Files

The system supports multiple model formats:

- `neu_model.h5` - Original HDF5 format
- `neu_model.keras` - New Keras format
- `neu_model_fixed.h5` - Fixed compatibility format

### Environment Variables

Create a `.env` file for custom configuration:

```env
API_HOST=0.0.0.0
API_PORT=8000
WEB_PORT=3000
MODEL_PATH=neu_model.h5
```

## 🧪 Testing

### Run API Tests

```bash
python test_api.py
```

### Manual Testing

1. Start both servers (API and web)
2. Upload test images through the web interface
3. Verify results in the API documentation

## 🚀 Deployment

### Local Development

```bash
# Terminal 1: Start API
python main.py

# Terminal 2: Start Web Interface
cd website
python server.py
```

### Production Deployment

#### Using Docker

```dockerfile
FROM python:3.9-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

#### Using Cloud Platforms

**Heroku:**

```bash
heroku create your-app-name
git push heroku main
```

**Railway:**

```bash
railway login
railway init
railway up
```

**Vercel:**

```bash
vercel --prod
```

## 📊 Model Information

- **Architecture**: MobileNetV2 with custom classification head
- **Input Size**: 200x200 pixels (RGB)
- **Output**: 6-class softmax probabilities
- **Training**: Categorical crossentropy loss, Adam optimizer
- **Dataset**: NEU Surface Defect Database

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

### Development Setup

```bash
# Clone your fork
git clone https://github.com/yourusername/steel-defect-detection.git
cd steel-defect-detection

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run tests
python test_api.py
```

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- NEU Surface Defect Database for training data
- TensorFlow and Keras for deep learning framework
- FastAPI for the web framework
- Font Awesome for icons

## 📞 Support

- **Issues**: [GitHub Issues](https://github.com/yourusername/steel-defect-detection/issues)
- **Email**: your.email@example.com
- **Documentation**: [Wiki](https://github.com/yourusername/steel-defect-detection/wiki)

## 🔄 Changelog

### v1.0.0 (2024-01-XX)

- Initial release
- FastAPI backend with MobileNetV2 model
- Modern web interface
- Support for 6 defect types
- Real-time analysis and reporting

---

**Made with ❤️ for the steel industry**
