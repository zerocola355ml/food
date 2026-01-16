"""
FastAPI application entry point for Stool Analysis AI API.
"""
from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from typing import Annotated

from schemas import AnalysisResult
from model import load_model
from services import get_analysis_service
from utils import preprocess_image, preprocess_image_with_segmentation, validate_image


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup and shutdown events."""
    # Startup: Load model and initialize service
    model = load_model()
    service = get_analysis_service(model=model)
    yield
    # Shutdown: Cleanup (if needed)
    # Model and service will be garbage collected automatically


app = FastAPI(
    title="Stool Analysis AI API",
    description="Bristol Stool Scale classification and color anomaly detection",
    version="1.0.0",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
async def root():
    """Serve the frontend index.html."""
    return FileResponse("static/index.html")


@app.get("/health")
async def health_check():
    """Detailed health check endpoint."""
    service = get_analysis_service()
    return {
        "status": "healthy",
        "model_loaded": service.model is not None
    }


@app.post(
    "/analyze",
    response_model=AnalysisResult,
    summary="Analyze Stool Image",
    description="Analyze a stool image and return Bristol Stool Scale classification with color analysis",
    responses={
        200: {
            "description": "Successful analysis",
            "content": {
                "application/json": {
                    "example": {
                        "bristol_type": 4,
                        "description": "Like a sausage or snake, smooth and soft",
                        "color_analysis": "Normal Brown",
                        "health_flag": "Healthy",
                        "confidence": 0.92,
                        "warning": "이 분석 결과는 참고용이며 의학적 진단을 대체할 수 없습니다."
                    }
                }
            }
        },
        400: {"description": "Bad request - invalid image or processing error"},
        422: {"description": "Unprocessable entity - invalid file format"},
        500: {"description": "Internal server error - model not loaded"}
    }
)
async def analyze_stool(
    image: Annotated[UploadFile, File(description="Stool image to analyze (JPEG, PNG, WebP)")]
) -> AnalysisResult:
    """
    Analyze a stool image and return Bristol Stool Scale classification.
    
    Args:
        image: Uploaded image file
        
    Returns:
        AnalysisResult with bristol_type, description, color_analysis, etc.
        
    Raises:
        HTTPException: If image is invalid or processing fails
    """
    try:
        # Validate image file
        if not validate_image(image):
            raise HTTPException(
                status_code=422,
                detail="Invalid image file. Please upload a valid image (JPEG, PNG, etc.)"
            )
        
        # Read image in memory (no disk saving)
        image_bytes = await image.read()
        
        # Preprocess image with segmentation to extract stool region only
        # This removes background elements like toilet, diaper, etc.
        processed_image = preprocess_image_with_segmentation(
            image_bytes,
            apply_segmentation=True,  # Enable YOLO-based segmentation
            segmentation_model_size="n",  # Use nano model for faster inference
            segmentation_confidence=0.25  # Detection confidence threshold
        )
        
        # Get analysis service and perform analysis
        service = get_analysis_service()
        result = service.analyze_stool_image(processed_image)
        
        return result
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Error processing image: {str(e)}"
        )


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Global exception handler for unhandled errors."""
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error", "error": str(exc)}
    )

