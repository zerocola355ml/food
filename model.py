"""
Model loading and inference logic for stool analysis.
"""
import torch
import torch.nn as nn
from typing import Any
from PIL import Image
import numpy as np
import torchvision.transforms as transforms

from schemas import AnalysisResult
from models import create_stool_classifier

# Bristol Stool Scale descriptions
BRISTOL_DESCRIPTIONS = {
    1: "Separate hard lumps, like nuts (difficult to pass)",
    2: "Sausage-shaped, but lumpy",
    3: "Like a sausage but with cracks on its surface",
    4: "Like a sausage or snake, smooth and soft",
    5: "Soft blobs with clear cut edges (passed easily)",
    6: "Fluffy pieces with ragged edges, a mushy stool",
    7: "Watery, no solid pieces, entirely liquid"
}


def load_model() -> nn.Module | None:
    """
    Load the stool analysis model with ImageNet pretrained weights.
    
    Returns:
        Loaded PyTorch model or None if model file not found.
    """
    try:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"Loading StoolClassifier model on {device}...")
        print("Using ImageNet pretrained weights from torchvision")
        
        # Create model with ImageNet pretrained weights
        # For production, load from checkpoint_path after fine-tuning
        model = create_stool_classifier(
            num_classes=7,
            pretrained=True,  # Use ImageNet pretrained weights
            checkpoint_path=None,  # Set path to trained checkpoint if available
            device=device
        )
        
        print("Model loaded successfully with ImageNet pretrained weights")
        return model
        
    except Exception as e:
        print(f"Error loading model: {e}")
        return None


def preprocess_image_for_model(image: Image.Image) -> torch.Tensor:
    """
    PIL Image를 모델 입력용 Tensor로 변환.
    
    Args:
        image: PIL Image (RGB, 224x224 권장)
        
    Returns:
        Preprocessed tensor (1, 3, 224, 224)
    """
    # 이미지가 RGB인지 확인
    if image.mode != "RGB":
        image = image.convert("RGB")
    
    # 전처리 파이프라인 (ImageNet normalization)
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],  # ImageNet mean
            std=[0.229, 0.224, 0.225]   # ImageNet std
        )
    ])
    
    # 변환 및 배치 차원 추가
    tensor = transform(image).unsqueeze(0)
    
    return tensor


def predict_stool_type(model: nn.Module | None, image: Image.Image) -> AnalysisResult:
    """
    Predict Bristol Stool Scale type and analyze color from preprocessed image.
    
    Args:
        model: Loaded PyTorch model (StoolClassifier)
        image: Preprocessed PIL Image
        
    Returns:
        AnalysisResult with predictions
    """
    if model is None:
        raise ValueError("Model is not loaded. Cannot perform inference.")
    
    try:
        # 이미지를 텐서로 변환
        input_tensor = preprocess_image_for_model(image)
        
        # 디바이스 확인 및 이동
        device = next(model.parameters()).device
        input_tensor = input_tensor.to(device)
        
        # 모델 추론
        model.eval()
        with torch.no_grad():
            # Bristol 타입 예측
            bristol_type, probabilities = model.predict_bristol_type(
                input_tensor,
                return_proba=True
            )
            
            # 결과 추출
            bristol_type = bristol_type.item()
            confidence = probabilities[0].max().item()
        
        # 색상 분석
        color_analysis = analyze_color(image)
        
        # 건강 플래그 결정
        health_flag = determine_health_flag(bristol_type, color_analysis)
        
        return AnalysisResult(
            bristol_type=bristol_type,
            description=BRISTOL_DESCRIPTIONS[bristol_type],
            color_analysis=color_analysis,
            health_flag=health_flag,
            confidence=confidence,
            warning="이 분석 결과는 참고용이며 의학적 진단을 대체할 수 없습니다."
        )
        
    except Exception as e:
        raise RuntimeError(f"Error during model inference: {str(e)}")


def analyze_color(image: Image.Image) -> str:
    """
    Analyze stool color for anomalies.
    
    Args:
        image: PIL Image to analyze
        
    Returns:
        Color analysis result string
    """
    # TODO: Implement actual color analysis
    # Convert to RGB if needed
    if image.mode != "RGB":
        image = image.convert("RGB")
    
    # Placeholder color analysis
    # In actual implementation, analyze dominant colors and detect anomalies:
    # - Normal brown: healthy
    # - Red: possible blood
    # - Black: possible upper GI bleeding
    # - Green: possible rapid transit
    # - Yellow: possible fat malabsorption
    
    return "Normal Brown"


def determine_health_flag(bristol_type: int, color_analysis: str) -> str:
    """
    Determine health flag based on Bristol type and color analysis.
    
    Args:
        bristol_type: Bristol Stool Scale type (1-7)
        color_analysis: Color analysis result
        
    Returns:
        Health flag: "Healthy", "Concerning", or "Unhealthy"
    """
    # Healthy types: 3, 4
    if bristol_type in [3, 4] and "Normal" in color_analysis:
        return "Healthy"
    
    # Concerning types: 2, 5
    if bristol_type in [2, 5]:
        return "Concerning"
    
    # Unhealthy types: 1, 6, 7 or abnormal colors
    if bristol_type in [1, 6, 7] or "Red" in color_analysis or "Black" in color_analysis:
        return "Unhealthy"
    
    return "Concerning"

