"""
실제 대변 이미지로 모델 추론 테스트 스크립트
"""
import torch
from PIL import Image
import torchvision.transforms as transforms
from pathlib import Path
from models import StoolClassifier, create_stool_classifier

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


def preprocess_image_for_model(image_path: str) -> torch.Tensor:
    """
    PIL Image를 모델 입력용 Tensor로 변환
    
    Args:
        image_path: 이미지 파일 경로
        
    Returns:
        Preprocessed tensor (1, 3, 224, 224)
    """
    # 이미지 로드
    image = Image.open(image_path)
    
    # RGB로 변환
    if image.mode != "RGB":
        image = image.convert("RGB")
    
    # 전처리 파이프라인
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


def test_single_image(model: StoolClassifier, image_path: str):
    """
    단일 이미지에 대한 추론 테스트
    
    Args:
        model: StoolClassifier 모델
        image_path: 테스트할 이미지 경로
    """
    print(f"\n{'='*60}")
    print(f"Testing: {Path(image_path).name}")
    print(f"{'='*60}")
    
    try:
        # 이미지 전처리
        print("1. Loading and preprocessing image...")
        input_tensor = preprocess_image_for_model(image_path)
        print(f"   - Input shape: {input_tensor.shape}")
        
        # 모델 추론
        print("2. Running model inference...")
        model.eval()
        with torch.no_grad():
            # 확률값 예측
            probabilities = model.predict_proba(input_tensor)
            
            # Bristol 타입 예측
            bristol_type, probs = model.predict_bristol_type(
                input_tensor, 
                return_proba=True
            )
        
        # 결과 출력
        print("3. Results:")
        print(f"   - Predicted Bristol Type: {bristol_type.item()}")
        print(f"   - Description: {BRISTOL_DESCRIPTIONS[bristol_type.item()]}")
        print(f"   - Confidence: {probs[0].max().item():.4f} ({probs[0].max().item()*100:.2f}%)")
        print(f"\n   - All class probabilities:")
        for i in range(7):
            prob = probs[0][i].item()
            marker = " <-- PREDICTED" if i == (bristol_type.item() - 1) else ""
            print(f"     Type {i+1}: {prob:.4f} ({prob*100:.2f}%){marker}")
        
        return bristol_type.item(), probs[0].max().item()
        
    except Exception as e:
        print(f"[ERROR] Failed to process image: {e}")
        import traceback
        traceback.print_exc()
        return None, None


def main():
    """메인 테스트 함수"""
    print("="*60)
    print("Stool Image Inference Test")
    print("="*60)
    
    # 이미지 폴더 경로
    image_dir = Path("data/images/stool")
    
    if not image_dir.exists():
        print(f"[ERROR] Directory not found: {image_dir}")
        return
    
    # 지원하는 이미지 확장자
    image_extensions = {'.jpg', '.jpeg', '.png', '.webp', '.JPG', '.JPEG', '.PNG', '.WEBP'}
    
    # 이미지 파일 찾기
    image_files = [f for f in image_dir.iterdir() 
                   if f.is_file() and f.suffix in image_extensions]
    
    if not image_files:
        print(f"[WARNING] No image files found in {image_dir}")
        print(f"   Supported formats: {', '.join(image_extensions)}")
        return
    
    print(f"\nFound {len(image_files)} image(s):")
    for img_file in image_files:
        print(f"  - {img_file.name}")
    
    # 모델 로드
    print(f"\n{'='*60}")
    print("Loading Model")
    print(f"{'='*60}")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    
    try:
        # pretrained=False로 모델 생성 (pretrained weights가 없으므로)
        model = create_stool_classifier(
            num_classes=7,
            pretrained=False,
            device=device
        )
        print("[OK] Model loaded successfully")
        print(f"   Note: Using random weights (not trained on stool images)")
        print(f"   For accurate predictions, fine-tune the model on stool dataset")
    except Exception as e:
        print(f"[ERROR] Failed to load model: {e}")
        return
    
    # 각 이미지 테스트
    results = []
    for image_file in image_files:
        bristol_type, confidence = test_single_image(model, str(image_file))
        if bristol_type is not None:
            results.append((image_file.name, bristol_type, confidence))
    
    # 요약
    print(f"\n{'='*60}")
    print("Summary")
    print(f"{'='*60}")
    if results:
        print(f"Processed {len(results)} image(s) successfully:")
        for img_name, bristol_type, confidence in results:
            print(f"  - {img_name}: Type {bristol_type} (confidence: {confidence:.2%})")
    else:
        print("No images were processed successfully.")
    
    print(f"\n{'='*60}")
    print("Note:")
    print("  - Current model uses random weights (not trained)")
    print("  - Predictions are not accurate yet")
    print("  - Fine-tune the model on stool images for real predictions")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
