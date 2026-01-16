"""
색상 기반 세그멘테이션 테스트 스크립트
"""
from pathlib import Path
from PIL import Image
from segmentation import segment_stool_by_color, segment_stool_region
import numpy as np

def test_color_segmentation():
    """색상 기반 세그멘테이션 테스트"""
    print("=" * 60)
    print("색상 기반 세그멘테이션 테스트")
    print("=" * 60)
    
    image_dir = Path("data/images/stool")
    test_images = list(image_dir.glob("*.jpg"))[:5] + list(image_dir.glob("*.jpeg"))[:3]
    
    success_count = 0
    fail_count = 0
    
    for img_path in test_images[:8]:  # 최대 8개 테스트
        print(f"\n이미지: {img_path.name}")
        try:
            image = Image.open(img_path)
            
            # 색상 기반 세그멘테이션
            segmented, mask = segment_stool_by_color(image, fill_background="white")
            
            # 원본과 비교
            original_pixels = np.array(image).sum()
            segmented_pixels = np.array(segmented).sum()
            mask_ratio = np.sum(mask > 0) / (mask.shape[0] * mask.shape[1])
            
            # 오버플로우 방지
            diff = abs(int(original_pixels) - int(segmented_pixels))
            threshold = int(original_pixels * 0.1)  # 10% 차이
            
            if diff < threshold:
                print(f"  ❌ 실패: 배경 제거 안 됨 (마스크 비율: {mask_ratio:.2%})")
                fail_count += 1
            else:
                print(f"  ✓ 성공: 배경 제거됨 (마스크 비율: {mask_ratio:.2%})")
                success_count += 1
                
                # 결과 저장 (선택적)
                # output_dir = Path("data/images/stool_segmented_color")
                # output_dir.mkdir(exist_ok=True)
                # segmented.save(output_dir / f"color_seg_{img_path.name}")
                
        except Exception as e:
            print(f"  ❌ 오류: {e}")
            fail_count += 1
    
    print("\n" + "=" * 60)
    print(f"결과: 성공 {success_count}개, 실패 {fail_count}개")
    print("=" * 60)


def compare_methods():
    """YOLO vs 색상 기반 세그멘테이션 비교"""
    print("\n" + "=" * 60)
    print("세그멘테이션 방법 비교")
    print("=" * 60)
    
    image_dir = Path("data/images/stool")
    test_image = list(image_dir.glob("*.jpg"))[0]
    
    print(f"\n테스트 이미지: {test_image.name}")
    image = Image.open(test_image)
    
    # 방법 1: YOLO (기존)
    print("\n1. YOLO 기반 세그멘테이션:")
    try:
        yolo_result = segment_stool_region(
            image,
            use_color_segmentation=False
        )
        yolo_pixels = np.array(yolo_result).sum()
        original_pixels = np.array(image).sum()
        yolo_diff = abs(yolo_pixels - original_pixels) / original_pixels
        print(f"   차이: {yolo_diff:.2%} ({'실패' if yolo_diff < 0.1 else '성공'})")
    except Exception as e:
        print(f"   오류: {e}")
    
    # 방법 2: 색상 기반
    print("\n2. 색상 기반 세그멘테이션:")
    try:
        color_result, mask = segment_stool_by_color(image)
        color_pixels = np.array(color_result).sum()
        original_pixels = np.array(image).sum()
        color_diff = abs(color_pixels - original_pixels) / original_pixels
        mask_ratio = np.sum(mask > 0) / (mask.shape[0] * mask.shape[1])
        print(f"   차이: {color_diff:.2%}, 마스크 비율: {mask_ratio:.2%} ({'실패' if color_diff < 0.1 else '성공'})")
    except Exception as e:
        print(f"   오류: {e}")
    
    print("\n" + "=" * 60)


if __name__ == "__main__":
    test_color_segmentation()
    compare_methods()
