import os
import asyncio
import logging
from contextlib import asynccontextmanager
from typing import List, Optional

from fastapi import FastAPI, Request, HTTPException, Header, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator
from starlette.concurrency import run_in_threadpool
from speechbrain.inference.text import GraphemeToPhoneme

# Environment Variables
MODEL_PATH = os.getenv("MODEL_PATH", "pretrained_models/soundchoice-g2p")
API_KEY = os.getenv("API_KEY")
MAX_TEXT_LENGTH = int(os.getenv("MAX_TEXT_LENGTH", "4000"))
MAX_CONCURRENT_INFERENCES = int(os.getenv("MAX_CONCURRENT_INFERENCES", "2"))
INFER_TIMEOUT_SECONDS = int(os.getenv("INFER_TIMEOUT_SECONDS", "30"))

# These keys are used to store and retrieve application-wide state.
MODEL_STATE_KEY = "g2p_model"
SEMAPHORE_STATE_KEY = "semaphore"

# Logging
logger = logging.getLogger("g2p_service")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s"
)


class TextInput(BaseModel):
    """Defines the expected structure and constraints for the input JSON payload."""
    text: str = Field(..., max_length=MAX_TEXT_LENGTH)

    @field_validator('text')
    @classmethod
    def validate_not_empty(cls, v: str) -> str:
        """
        Ensures the input text is not empty or just whitespace.
        Pydantic's `min_length` does not cover whitespace-only strings.
        """
        if not v.strip():
            raise ValueError("Input text cannot be empty.")
        return v


class PhonemeOutput(BaseModel):
    """The original text that was processed."""
    text: str
    """A list of phonemes corresponding to the input text."""
    phonemes: List[str]


def require_api_key(x_api_key: Optional[str] = Header(None)):
    """
    A FastAPI dependency that enforces API key authentication.

    It checks for the `x-api-key` header and validates it against the `API_KEY`
    environment variable. If `API_KEY` is not set on the server, authentication
    is bypassed, allowing for open access in development environments.
    """
    if not API_KEY:
        return
    if x_api_key is None or x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Unauthorized")


@asynccontextmanager
async def lifespan(fastapi_app: FastAPI):
    """
    Manages the application's startup and shutdown events.

    On startup, it initializes a semaphore for concurrency control and loads the
    heavy G2P model into the application state. This ensures the model is loaded
    only once per worker, saving memory and time. The model loading is performed
    in a separate thread to avoid blocking the server's event loop.

    On shutdown, it cleans up these resources.
    """
    # 1. Initialize a semaphore to limit concurrent model inferences.
    semaphore = asyncio.Semaphore(MAX_CONCURRENT_INFERENCES)
    setattr(fastapi_app.state, SEMAPHORE_STATE_KEY, semaphore)

    # 2. Validate that the pre-downloaded model files exist.
    if not os.path.exists(MODEL_PATH):
        logger.critical(f"Model path not found: {MODEL_PATH}")
        raise FileNotFoundError(f"Model directory missing: {MODEL_PATH}")
    
    # 3. Load the model in a non-blocking way and store it in the app state.
    logger.info("Worker starting: loading model from %s", MODEL_PATH)
    try:
        model = await run_in_threadpool(
            lambda: GraphemeToPhoneme.from_hparams(
                source=MODEL_PATH,
                savedir=MODEL_PATH
            )
        )
        setattr(fastapi_app.state, MODEL_STATE_KEY, model)
        logger.info("Model loaded successfully.")
    except Exception as e:
        logger.exception("Model load failed.")
        raise e

    yield

    # 4. Clean up resources when the application is shutting down.
    setattr(fastapi_app.state, MODEL_STATE_KEY, None)
    setattr(fastapi_app.state, SEMAPHORE_STATE_KEY, None)
    logger.info("Worker shutting down.")


# FastAPI Application
app = FastAPI(title="G2P Service", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    # Enable Cross-Origin Resource Sharing (CORS) to allow web clients
    # from any origin to interact with the API.
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/healthz")
def health():
    """A simple liveness probe endpoint to confirm the service is running."""
    return {"status": "ok"}


@app.get("/ready")
def ready(request: Request):
    """
    A readiness probe endpoint.

    It checks if the model and other essential resources have been successfully
    loaded and initialized, indicating the service is ready to accept traffic.
    """
    model = getattr(request.app.state, MODEL_STATE_KEY, None)
    semaphore = getattr(request.app.state, SEMAPHORE_STATE_KEY, None)

    if model is None or semaphore is None:
        raise HTTPException(status_code=503, detail="Service not ready")
    return {"ready": True}


@app.post("/phonemize", response_model=PhonemeOutput, dependencies=[Depends(require_api_key)])
async def phonemize(payload: TextInput, request: Request):
    """
    The main endpoint for converting text to phonemes.

    It retrieves the shared model and semaphore from the application state,
    then runs the synchronous, CPU-bound model inference in a separate thread
    to avoid blocking the server. The operation is protected by a concurrency
    limit and a timeout.
    """
    # Retrieve shared resources initialized during startup.
    model = getattr(request.app.state, MODEL_STATE_KEY, None)
    semaphore = getattr(request.app.state, SEMAPHORE_STATE_KEY, None)

    if model is None or semaphore is None:
        raise HTTPException(status_code=503, detail="Service not initialized")

    try:
        # Limit concurrent requests and run the blocking model inference in a thread pool.
        async with semaphore:
            raw_output = await asyncio.wait_for(
                run_in_threadpool(lambda: model([payload.text])),
                timeout=INFER_TIMEOUT_SECONDS
            )
    except asyncio.TimeoutError:
        logger.warning(f"Timeout processing text length {len(payload.text)}")
        raise HTTPException(status_code=504, detail="Inference timed out")
    except Exception:
        logger.exception("Unexpected inference error")
        raise HTTPException(status_code=500, detail="Internal processing error")

    # Defensively handle the model's output to ensure it's in the expected format.
    if not raw_output or not isinstance(raw_output, list):
        logger.error(f"Unexpected model output format: {type(raw_output)}")
        raise HTTPException(status_code=500, detail="Model output error")

    return {
        "text": payload.text,
        # The model returns a list containing one list of phonemes, so we take the first element.
        "phonemes": raw_output[0]
    }