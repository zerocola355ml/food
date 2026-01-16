"""
Utility functions for image preprocessing and validation.
"""
from fastapi import UploadFile
from PIL import Image
import io
from typing import Tuple, Optional

# Supported image formats
ALLOWED_CONTENT_TYPES = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/webp"
}

ALLOWED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp"
}

# Standard image size for model input
STANDARD_SIZE: Tuple[int, int] = (224, 224)


def validate_image(file: UploadFile) -> bool:
    """
    Validate uploaded image file.
    
    Args:
        file: UploadFile object from FastAPI
        
    Returns:
        True if image is valid, False otherwise
    """
    # Check content type
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        return False
    
    # Check file extension
    if not any(file.filename.lower().endswith(ext) for ext in ALLOWED_EXTENSIONS):
        return False
    
    return True


def preprocess_image(image_bytes: bytes) -> Image.Image:
    """
    Preprocess image for model inference.
    
    Args:
        image_bytes: Raw image bytes
        
    Returns:
        Preprocessed PIL Image
        
    Raises:
        ValueError: If image cannot be decoded
    """
    try:
        # Load image from bytes (no disk saving)
        image = Image.open(io.BytesIO(image_bytes))
        
        # Convert to RGB if needed (handles RGBA, L, etc.)
        if image.mode != "RGB":
            image = image.convert("RGB")
        
        # Resize to standard size (maintains aspect ratio if needed)
        # For model input, we may want fixed size without aspect ratio
        image = image.resize(STANDARD_SIZE, Image.Resampling.LANCZOS)
        
        return image
        
    except Exception as e:
        raise ValueError(f"Failed to decode image: {str(e)}")


def normalize_image(image: Image.Image) -> Image.Image:
    """
    Normalize image pixel values (if needed for model).
    
    Args:
        image: PIL Image
        
    Returns:
        Normalized PIL Image
        
    Note:
        This is a placeholder. Actual normalization may be done
        when converting to tensor in model inference.
    """
    # Normalization is typically done in tensor conversion
    # This function can be extended if needed
    return image


def preprocess_image_with_segmentation(
    image_bytes: bytes,
    apply_segmentation: bool = True,
    segmentation_model_path: Optional[str] = None,
    segmentation_model_size: str = "n",
    segmentation_confidence: float = 0.25
) -> Image.Image:
    """
    이미지를 전처리하고 필요시 세그멘테이션을 적용합니다.
    
    세그멘테이션을 적용하면 원본 크기에서 대변 영역만 추출한 후,
    모델 입력 크기로 리사이즈합니다.
    
    Args:
        image_bytes: 원본 이미지 바이트
        apply_segmentation: 세그멘테이션 적용 여부
        segmentation_model_path: 세그멘테이션 모델 경로 (None이면 사전 학습 모델)
        segmentation_model_size: 세그멘테이션 모델 크기 ('n', 's', 'm', 'l', 'x')
        segmentation_confidence: 세그멘테이션 신뢰도 임계값
        
    Returns:
        전처리된 PIL Image (세그멘테이션 적용됨)
        
    Raises:
        ValueError: If image cannot be decoded
    """
    try:
        # 원본 이미지 로드 (아직 리사이즈하지 않음)
        image = Image.open(io.BytesIO(image_bytes))
        
        # RGB로 변환
        if image.mode != "RGB":
            image = image.convert("RGB")
        
        # 세그멘테이션 적용 (원본 크기에서 수행)
        if apply_segmentation:
            try:
                from segmentation import segment_stool_region
                image = segment_stool_region(
                    image,
                    model_path=segmentation_model_path,
                    model_size=segmentation_model_size,
                    confidence_threshold=segmentation_confidence,
                    fill_background="white"
                )
            except Exception as e:
                print(f"Warning: Segmentation failed: {e}. Using original image.")
                # 세그멘테이션 실패 시 원본 이미지 사용
        
        # 모델 입력 크기로 리사이즈
        image = image.resize(STANDARD_SIZE, Image.Resampling.LANCZOS)
        
        return image
        
    except Exception as e:
        raise ValueError(f"Failed to preprocess image: {str(e)}")

