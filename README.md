# MedGemma - Medical Image Analysis Chat

A lightweight web application for medical image analysis using Google's MedGemma-27B model with 4-bit quantization for efficient GPU usage.

## ⚠️ Medical Disclaimer

This application is for **educational and research purposes only**. It should not be used for actual medical diagnosis or treatment decisions. Always consult qualified medical professionals for medical advice.

## ✨ Features

- 📷 Upload medical images (JPG, PNG, GIF up to 5MB)
- 💬 Interactive chat interface for image analysis
- 🚀 GPU-accelerated inference with 4-bit quantization
- 📱 Responsive web interface
- 🏥 Specialized medical AI model (MedGemma-27B)

## 📋 Prerequisites

- Python 3.11+
- NVIDIA GPU with 16GB+ VRAM (tested on RTX 5090 with 32GB)
- [uv](https://docs.astral.sh/uv/) package manager
- Hugging Face account with access token

## 🚀 Quick Start

1. **Clone and setup**:

   ```bash
   git clone git@github.com:mugoosse/medgemma-demo.git
   cd medgemma-demo
   ```

2. **Set up your Hugging Face token**:

   ```bash
   cp .env.example .env
   # Edit .env and add your token:
   # HUGGING_FACE_HUB_TOKEN=hf_your_actual_token_here
   ```

3. **Start the API server**:

   ```bash
   uv run medgemma_api.py
   ```

   The server will automatically:

   - Install all required dependencies
   - Download the MedGemma-27B model (~51GB, first time only)
   - Load with 4-bit quantization (reduces to ~15GB VRAM)
   - Start the FastAPI server on http://localhost:8000

4. **Open the web interface**:
   - Open `static/index.html` in your browser
   - Or serve it: `cd static && python -m http.server 3000`
   - Then visit http://localhost:3000

## 💡 Usage

1. Upload a medical image (drag & drop or click to browse)
2. Ask questions like:
   - "What do you see in this X-ray?"
   - "Describe the anatomical structures visible"
   - "Are there any notable findings?"
3. Get detailed educational analysis from MedGemma-27B

## 🔧 Technical Details

- **Model**: Google MedGemma-27B-IT (multimodal medical AI)
- **Quantization**: 4-bit with BitsAndBytes (51GB → 15GB VRAM)
- **API**: FastAPI with OpenAI-compatible endpoints
- **Frontend**: Vanilla HTML/CSS/JavaScript
- **Dependencies**: Automatically managed by uv

## 📁 Project Structure

```
medgemma-demo/
├── medgemma_api.py    # Standalone API server with inline dependencies
├── static/
│   └── index.html     # Web interface
├── .env.example       # Environment template
├── .gitignore         # Git ignore rules
├── xray.png          # Test image
└── README.md         # This file
```

## 🐛 Troubleshooting

1. **GPU not detected**:

   ```bash
   python -c "import torch; print(torch.cuda.is_available())"
   ```

2. **Out of memory**:

   - Ensure 16GB+ GPU VRAM available
   - Close other GPU applications
   - The 4-bit quantization should fit most modern GPUs

3. **Model access denied**:

   - Verify HuggingFace token in `.env`
   - Request access to google/medgemma-27b-it model

4. **Slow first startup**:
   - Model downloads ~51GB on first run
   - Subsequent starts are much faster (model cached)

## 🏥 Sample Analysis

The AI can provide detailed analysis like:

> **Image Quality & Positioning**: This is a high-quality chest X-ray with good contrast...
>
> **Anatomical Structures**: The heart appears normal in size and position...
>
> **Notable Findings**: The lung fields show clear, well-aerated appearance...
>
> **Educational Note**: This appears to be a normal chest radiograph for educational purposes...
