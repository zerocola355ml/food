"""
색상 기반 세그멘테이션 결과 저장 스크립트
"""
import os
from pathlib import Path
from PIL import Image
from segmentation import segment_stool_by_color
import numpy as np
from tqdm import tqdm

def save_all_segmented_images():
    """모든 이미지에 대해 세그멘테이션 결과 저장"""
    input_dir = Path("data/images/stool")
    output_dir = Path("data/images/stool_segmented_color")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 이미지 파일 목록 (대소문자 구분 없이)
    extensions = ['.jpg', '.jpeg', '.png', '.webp', '.JPG', '.JPEG', '.PNG', '.WEBP']
    image_files = [f for f in input_dir.iterdir() if f.is_file() and f.suffix in extensions]
    
    print(f"총 {len(image_files)}개의 이미지를 처리합니다...")
    
    for img_path in tqdm(image_files):
        try:
            image = Image.open(img_path)
            # 색상 기반 세그멘테이션 적용
            segmented, _ = segment_stool_by_color(image, fill_background="white")
            
            # 결과 저장
            output_path = output_dir / f"segmented_{img_path.name}"
            # .JPG나 .PNG 등 원본 확장자 유지
            segmented.save(output_path)
            
        except Exception as e:
            print(f"Error processing {img_path.name}: {e}")

if __name__ == "__main__":
    save_all_segmented_images()
    print("\n작업 완료!")
    print(f"결과 확인 위치: data/images/stool_segmented_color")
