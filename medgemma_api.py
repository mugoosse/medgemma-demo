#!/usr/bin/env python3
"""
MedGemma API Server - FastAPI wrapper for MedGemma-27B
Compatible with OpenAI Chat Completions API
"""

# /// script
# dependencies = [
#     "transformers>=4.45.0",
#     "torch>=2.0.0", 
#     "torchvision>=0.15.0",
#     "Pillow>=9.0.0",
#     "accelerate>=0.20.0",
#     "bitsandbytes>=0.41.0",
#     "fastapi>=0.116.1",
#     "uvicorn>=0.35.0",
# ]
# ///

import torch
import logging
import sys
import base64
import io
from typing import List, Dict, Any, Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from transformers import AutoProcessor, AutoModelForCausalLM, BitsAndBytesConfig
from PIL import Image
import gc
import uvicorn

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

# Global model and processor
processor = None
model = None

class Message(BaseModel):
    role: str
    content: List[Dict[str, Any]]

class ChatCompletionRequest(BaseModel):
    model: str
    messages: List[Message]
    max_tokens: Optional[int] = 500
    temperature: Optional[float] = 0.3

class ChatCompletionResponse(BaseModel):
    choices: List[Dict[str, Any]]

app = FastAPI(title="MedGemma API", version="1.0.0")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def setup_token():
    """Load HuggingFace token"""
    import os
    
    token = os.getenv("HUGGING_FACE_HUB_TOKEN")
    if not token:
        logger.info("Reading token from .env file...")
        try:
            with open(".env", "r") as f:
                for line in f:
                    if line.startswith("HUGGING_FACE_HUB_TOKEN="):
                        token = line.split("=", 1)[1].strip()
                        os.environ["HUGGING_FACE_HUB_TOKEN"] = token
                        logger.info("Token loaded from .env file")
                        break
        except FileNotFoundError:
            logger.error("No .env file found!")
            return None
    return token

def load_medgemma():
    """Load MedGemma model with 4-bit quantization"""
    global processor, model
    
    if processor is not None and model is not None:
        return True
        
    model_id = "google/medgemma-27b-it"
    
    logger.info("Loading MedGemma-27B...")
    
    # Setup token
    token = setup_token()
    if not token:
        return False
    
    # Clear memory
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()
    
    try:
        # Load processor
        logger.info("Loading processor...")
        processor = AutoProcessor.from_pretrained(
            model_id, 
            trust_remote_code=True,
            token=token
        )
        
        # Setup 4-bit quantization
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4"
        )
        
        # Load model
        logger.info("Loading model with 4-bit quantization...")
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb_config,
            device_map="auto",
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
            token=token,
            max_memory={0: "30GB"},
        )
        
        logger.info("✅ MedGemma loaded successfully!")
        return True
        
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        return False

def decode_base64_image(base64_string: str) -> Image.Image:
    """Decode base64 image string to PIL Image"""
    if base64_string.startswith('data:image/'):
        base64_string = base64_string.split(',')[1]
    
    image_bytes = base64.b64decode(base64_string)
    image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    return image

@app.on_event("startup")
async def startup_event():
    """Load model on startup"""
    logger.info("🏥 Starting MedGemma API Server...")
    success = load_medgemma()
    if not success:
        logger.error("Failed to load MedGemma model!")
        raise RuntimeError("Model loading failed")

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "model_loaded": model is not None}

@app.post("/v1/chat/completions", response_model=ChatCompletionResponse)
async def chat_completions(request: ChatCompletionRequest):
    """OpenAI-compatible chat completions endpoint"""
    global processor, model
    
    if processor is None or model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Extract message content
        user_message = request.messages[-1]  # Get last user message
        
        text_content = ""
        image = None
        
        # Parse content
        for content_item in user_message.content:
            if content_item["type"] == "text":
                text_content = content_item["text"]
            elif content_item["type"] == "image_url":
                image_url = content_item["image_url"]["url"]
                image = decode_base64_image(image_url)
        
        if not image:
            raise HTTPException(status_code=400, detail="No image provided")
        
        # Prepare conversation format
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": text_content}
                ]
            }
        ]
        
        # Process inputs
        prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = processor(images=image, text=prompt, return_tensors="pt")
        
        # Move to device
        if torch.cuda.is_available():
            inputs = {k: v.to(model.device) if torch.is_tensor(v) else v for k, v in inputs.items()}
        
        # Generate
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=request.max_tokens,
                temperature=request.temperature,
                do_sample=True,
                pad_token_id=processor.tokenizer.eos_token_id,
                use_cache=True,
            )
        
        # Decode response
        generated_text = processor.decode(outputs[0], skip_special_tokens=True)
        
        # Extract assistant response
        if "assistant" in generated_text:
            response = generated_text.split("assistant")[-1].strip()
        else:
            response = generated_text
        
        return ChatCompletionResponse(
            choices=[
                {
                    "message": {
                        "role": "assistant",
                        "content": response
                    },
                    "finish_reason": "stop",
                    "index": 0
                }
            ]
        )
        
    except Exception as e:
        logger.error(f"Chat completion error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(
        "medgemma_api:app",
        host="0.0.0.0",
        port=8000,
        log_level="info",
        reload=False
    )