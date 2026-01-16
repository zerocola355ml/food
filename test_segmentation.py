"""
세그멘테이션 테스트 스크립트
실제로 YOLO 모델이 대변을 탐지하는지 확인
"""
from pathlib import Path
from PIL import Image
from segmentation import segment_stool_region, StoolSegmenter
from ultralytics import YOLO
import numpy as np

def test_yolo_detection():
    """YOLO 모델이 어떤 객체를 탐지하는지 확인"""
    print("=" * 60)
    print("YOLO 모델 탐지 테스트")
    print("=" * 60)
    
    # YOLO 모델 로드
    model = YOLO("yolov8n-seg.pt")
    
    # COCO 클래스 이름 확인
    print(f"\nYOLO 모델이 탐지할 수 있는 클래스 수: {len(model.names)}")
    print("주요 클래스들:")
    for i, name in list(model.names.items())[:20]:
        print(f"  {i}: {name}")
    print("  ...")
    print("\n⚠️  'stool' (대변) 클래스가 없습니다!")
    print("=" * 60)
    
    # 테스트 이미지로 실제 탐지 확인
    image_dir = Path("data/images/stool")
    test_images = list(image_dir.glob("*.jpg"))[:3]  # 처음 3개만 테스트
    
    for img_path in test_images:
        print(f"\n테스트 이미지: {img_path.name}")
        image = Image.open(img_path)
        image_np = np.array(image)
        
        # YOLO 예측
        results = model.predict(image_np, conf=0.25, verbose=False)
        
        if len(results) > 0 and results[0].boxes is not None:
            detections = results[0].boxes
            if len(detections) > 0:
                print(f"  탐지된 객체: {len(detections)}개")
                for i, box in enumerate(detections):
                    class_id = int(box.cls[0])
                    confidence = float(box.conf[0])
                    class_name = model.names[class_id]
                    print(f"    {i+1}. {class_name} (신뢰도: {confidence:.2f})")
            else:
                print("  ❌ 탐지된 객체 없음")
        else:
            print("  ❌ 탐지된 객체 없음")
        
        # 마스크 확인
        if len(results) > 0 and results[0].masks is not None:
            print(f"  마스크 생성됨: {len(results[0].masks)}개")
        else:
            print("  ❌ 마스크 없음")


def test_segmentation_on_images():
    """실제 이미지들에 대해 세그멘테이션 테스트"""
    print("\n" + "=" * 60)
    print("세그멘테이션 함수 테스트")
    print("=" * 60)
    
    image_dir = Path("data/images/stool")
    test_images = list(image_dir.glob("*.jpg"))[:5]  # 5개 테스트
    
    success_count = 0
    fail_count = 0
    
    for img_path in test_images:
        print(f"\n이미지: {img_path.name}")
        try:
            image = Image.open(img_path)
            
            # 세그멘테이션 시도
            segmented = segment_stool_region(
                image,
                model_size="n",
                confidence_threshold=0.25,
                fill_background="white"
            )
            
            # 원본과 비교
            original_pixels = np.array(image).sum()
            segmented_pixels = np.array(segmented).sum()
            
            if abs(original_pixels - segmented_pixels) < 1000:  # 거의 동일하면
                print(f"  ❌ 실패: 원본 이미지 반환됨 (배경 제거 안 됨)")
                fail_count += 1
            else:
                print(f"  ✓ 성공: 배경 제거됨")
                success_count += 1
                
        except Exception as e:
            print(f"  ❌ 오류: {e}")
            fail_count += 1
    
    print("\n" + "=" * 60)
    print(f"결과: 성공 {success_count}개, 실패 {fail_count}개")
    print("=" * 60)


if __name__ == "__main__":
    test_yolo_detection()
    test_segmentation_on_images()
    
    print("\n" + "=" * 60)
    print("결론:")
    print("=" * 60)
    print("YOLO 모델은 COCO 데이터셋으로 학습되어 대변을 탐지할 수 없습니다.")
    print("따라서 세그멘테이션이 작동하지 않습니다.")
    print("\n해결 방법:")
    print("1. 세그멘테이션 비활성화: --no_segmentation 플래그 사용")
    print("2. 대변 전용 YOLO 모델 fine-tuning (시간 소요)")
    print("3. 색상 기반 세그멘테이션으로 변경 (복잡)")
    print("=" * 60)
