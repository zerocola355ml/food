"""
Business logic layer for stool analysis service.
"""
from PIL import Image
import numpy as np
from fastapi import HTTPException
import albumentations as A
from albumentations.pytorch import ToTensorV2

from schemas import AnalysisResult
from model import predict_stool_type, load_model
import torch
import torch.nn as nn


class StoolAnalysisService:
    """Service class for stool image analysis business logic."""
    
    def __init__(self, model: nn.Module | None = None):
        """
        Initialize the service with an optional model.
        
        Args:
            model: Pre-loaded PyTorch model. If None, model will be loaded on first use.
        """
        self._model = model
    
    def analyze_stool_image(self, image: Image.Image) -> AnalysisResult:
        """
        Analyze a stool image and return comprehensive analysis results.
        
        This method orchestrates the complete analysis pipeline:
        1. Ensures model is loaded
        2. Performs model inference
        3. Returns formatted results with medical disclaimer
        
        Args:
            image: Preprocessed PIL Image object
            
        Returns:
            AnalysisResult with bristol_type, color_analysis, health_flag, etc.
            
        Raises:
            HTTPException: If model is not available or inference fails
        """
        # Ensure model is loaded
        if self._model is None:
            self._model = load_model()
        
        if self._model is None:
            raise HTTPException(
                status_code=500,
                detail="Model not loaded. Please check server logs."
            )
        
        try:
            # Perform model inference
            result = predict_stool_type(self._model, image)
            
            return result
            
        except Exception as e:
            raise HTTPException(
                status_code=500,
                detail=f"Error during model inference: {str(e)}"
            )
    
    @property
    def model(self) -> nn.Module | None:
        """Get the loaded model."""
        return self._model
    
    @model.setter
    def model(self, value: nn.Module | None) -> None:
        """Set the model."""
        self._model = value


# Global service instance (will be initialized in main.py)
_service_instance: StoolAnalysisService | None = None


def get_advanced_augmentation_pipeline() -> A.Compose:
    """
    대변 이미지용 고급 데이터 증강 파이프라인.
    
    형태적 특징은 유지하면서 질감과 조명만 변하게 설정:
    - 형태 유지: 회전, 크롭, 플립 제한
    - 질감 변화: 노이즈, 블러, 샤프닝
    - 조명 변화: 밝기, 대비, 색상 조정
    
    Note: Resize는 포함하지 않음 (데이터셋에서 별도로 처리)
    
    Returns:
        Albumentations Compose 객체
    """
    return A.Compose([
        # 조명 및 색상 변환 (형태 유지)
        A.RandomBrightnessContrast(
            brightness_limit=0.2,  # 밝기 변화 ±20%
            contrast_limit=0.2,    # 대비 변화 ±20%
            p=0.7
        ),
        A.ColorJitter(
            brightness=0.15,       # 밝기 조정
            contrast=0.15,         # 대비 조정
            saturation=0.1,        # 채도 조정 (색상 변화 최소화)
            hue=0.05,              # 색조 변화 최소화 (형태 유지)
            p=0.6
        ),
        A.CLAHE(
            clip_limit=2.0,        # 대비 제한 적응형 히스토그램 균등화
            tile_grid_size=(8, 8),
            p=0.5
        ),
        
        # 질감 변환 (형태 유지)
        A.OneOf([
            A.GaussNoise(
                var_limit=(10.0, 50.0),  # 가우시안 노이즈
                p=0.5
            ),
            A.ISONoise(
                color_shift=(0.01, 0.05),  # ISO 노이즈
                intensity=(0.1, 0.5),
                p=0.5
            ),
        ], p=0.4),
        
        A.OneOf([
            A.GaussianBlur(
                blur_limit=(3, 7),  # 가우시안 블러
                p=0.5
            ),
            A.MotionBlur(
                blur_limit=7,       # 모션 블러
                p=0.5
            ),
        ], p=0.3),
        
        A.Sharpen(
            alpha=(0.2, 0.5),      # 샤프닝 (질감 강조)
            lightness=(0.5, 1.0),
            p=0.3
        ),
        
        # 미세한 기하학적 변환 (형태 유지)
        A.ShiftScaleRotate(
            shift_limit=0.05,      # 이동 최소화 (±5%)
            scale_limit=0.1,       # 크기 변화 최소화 (±10%)
            rotate_limit=5,        # 회전 최소화 (±5도)
            border_mode=0,         # 패딩
            p=0.4
        ),
        
        # 정규화 (ImageNet 통계)
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
            max_pixel_value=255.0
        ),
        
        # PyTorch 텐서 변환
        ToTensorV2()
    ])


def get_training_augmentation_pipeline() -> A.Compose:
    """
    학습용 강력한 데이터 증강 파이프라인.
    
    테스트/추론 시에는 사용하지 않음.
    
    Note: Resize는 포함하지 않음 (데이터셋에서 별도로 처리)
    
    Returns:
        Albumentations Compose 객체
    """
    return A.Compose([
        # 조명 및 색상 변환
        A.RandomBrightnessContrast(
            brightness_limit=0.3,
            contrast_limit=0.3,
            p=0.8
        ),
        A.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.15,
            hue=0.08,
            p=0.7
        ),
        A.CLAHE(clip_limit=3.0, tile_grid_size=(8, 8), p=0.6),
        
        # 질감 변환
        A.OneOf([
            A.GaussNoise(var_limit=(10.0, 80.0), p=0.5),
            A.ISONoise(color_shift=(0.01, 0.08), intensity=(0.1, 0.7), p=0.5),
        ], p=0.5),
        
        A.OneOf([
            A.GaussianBlur(blur_limit=(3, 9), p=0.5),
            A.MotionBlur(blur_limit=9, p=0.5),
            A.MedianBlur(blur_limit=5, p=0.3),
        ], p=0.4),
        
        A.Sharpen(alpha=(0.2, 0.6), lightness=(0.5, 1.0), p=0.4),
        
        # 기하학적 변환 (약간 더 강하게)
        A.ShiftScaleRotate(
            shift_limit=0.1,
            scale_limit=0.15,
            rotate_limit=10,
            border_mode=0,
            p=0.5
        ),
        
        # 정규화
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
            max_pixel_value=255.0
        ),
        
        ToTensorV2()
    ])


def apply_augmentation(image: Image.Image, augmentation_pipeline: A.Compose) -> Image.Image:
    """
    PIL Image에 데이터 증강을 적용.
    
    Args:
        image: PIL Image (RGB)
        augmentation_pipeline: Albumentations 파이프라인
        
    Returns:
        증강된 PIL Image
    """
    # PIL Image를 numpy array로 변환
    image_np = np.array(image)
    
    # Albumentations 적용 (numpy array 입력)
    augmented = augmentation_pipeline(image=image_np)
    
    # 텐서를 다시 PIL Image로 변환
    # Albumentations는 텐서를 반환하므로 다시 numpy로 변환
    if isinstance(augmented['image'], torch.Tensor):
        # 텐서를 numpy로 변환하고 denormalize
        tensor = augmented['image']
        # Denormalize
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        tensor = tensor * std + mean
        tensor = torch.clamp(tensor, 0, 1)
        # CHW -> HWC
        image_np = tensor.permute(1, 2, 0).numpy()
        image_np = (image_np * 255).astype(np.uint8)
    else:
        image_np = augmented['image']
    
    return Image.fromarray(image_np)


def get_analysis_service(model: nn.Module | None = None) -> StoolAnalysisService:
    """
    Get or create the global stool analysis service instance.
    
    Args:
        model: Optional model to use. If provided and service doesn't exist,
               a new service will be created with this model.
               
    Returns:
        StoolAnalysisService instance
    """
    global _service_instance
    
    if _service_instance is None:
        _service_instance = StoolAnalysisService(model=model)
    elif model is not None and _service_instance.model is None:
        _service_instance.model = model
    
    return _service_instance
