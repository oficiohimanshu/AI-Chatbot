from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
import subprocess
import logging
from typing import Optional

# Configure basic logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI()

# CORS Configuration - expanded for development
origins = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://localhost:8000",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
async def root():
    return {"message": "Offline Chatbot Backend is running!"}

@app.get("/health")
async def health_check():
    """Endpoint for frontend to check connection"""
    try:
        # Simple check if ollama command exists
        subprocess.run(["ollama", "--version"], capture_output=True, check=True)
        return {"status": "connected", "model": "gemma3:1b"}
    except Exception as e:
        logger.error(f"Health check failed: {str(e)}")
        return {"status": "disconnected", "error": str(e)}

def get_ollama_reply(prompt: str) -> str:
    """
    Run Ollama via subprocess with timeout and better error handling
    """
    try:
        result = subprocess.run(
            ["ollama", "run", "gemma3:1b", prompt],
            capture_output=True,
            text=True,
            timeout=60  # 60 second timeout
        )
        if result.returncode != 0:
            error_msg = result.stderr.strip() or "Unknown Ollama error"
            logger.error(f"Ollama error: {error_msg}")
            return error_msg
        return result.stdout.strip()
    except subprocess.TimeoutExpired:
        error_msg = "Ollama response timed out (60s)"
        logger.error(error_msg)
        return error_msg
    except FileNotFoundError:
        error_msg = "Ollama not installed or not in PATH"
        logger.error(error_msg)
        return error_msg
    except Exception as e:
        error_msg = f"Unexpected error: {str(e)}"
        logger.error(error_msg)
        return error_msg

@app.post("/message")
async def get_message(request: Request):
    try:
        data = await request.json()
        user_message = data.get("message", "").strip()
        
        if not user_message:
            raise HTTPException(status_code=400, detail="Empty message")
        
        # Force UTF-8 encoding
        result = subprocess.run(
            ["ollama", "run", "gemma3:1b", user_message],
            capture_output=True,
            text=True,
            encoding='utf-8',  # Explicit encoding
            timeout=60
        )
        
        if result.returncode != 0:
            error_msg = result.stderr.strip() or "Ollama error"
            return {"reply": error_msg}
            
        # Clean the output
        clean_output = result.stdout.strip().encode('utf-8').decode('utf-8')
        return {"reply": clean_output}
        
    except subprocess.TimeoutExpired:
        return {"reply": "AI response timed out"}
    except Exception as e:
        return {"reply": f"Error: {str(e)}"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app:app",  # Required for auto-reload
        host="127.0.0.1", 
        port=8000,
        log_level="info",
        reload=True
    )