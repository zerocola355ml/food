"""
YOLOv8/v11 기반 대변 영역 세그멘테이션 모듈.

대변 사진에서 변기나 기저귀 같은 방해요소를 제거하고 대변 영역만 추출합니다.
"""
from PIL import Image
import numpy as np
from typing import Optional, Tuple
from ultralytics import YOLO
import cv2
import torch
from scipy import ndimage


class StoolSegmenter:
    """
    YOLOv8/v11 기반 대변 영역 세그멘테이션 클래스.
    
    인스턴스 세그멘테이션을 통해 대변 영역만 추출하고,
    배경(변기, 기저귀 등)을 제거합니다.
    """
    
    def __init__(
        self,
        model_path: Optional[str] = None,
        model_size: str = "n",  # n, s, m, l, x
        device: Optional[str] = None,
        confidence_threshold: float = 0.25
    ):
        """
        StoolSegmenter 초기화.
        
        Args:
            model_path: 사전 학습된 YOLO 모델 경로 (None이면 사전 학습 모델 사용)
            model_size: 모델 크기 ('n'=nano, 's'=small, 'm'=medium, 'l'=large, 'x'=xlarge)
            device: 사용할 디바이스 ('cuda' or 'cpu', None이면 자동 선택)
            confidence_threshold: 탐지 신뢰도 임계값 (0.0-1.0)
        """
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        self.device = device
        self.confidence_threshold = confidence_threshold
        
        # 모델 로드
        if model_path:
            print(f"Loading custom YOLO model from {model_path}...")
            self.model = YOLO(model_path)
        else:
            # 사전 학습된 YOLOv8 또는 YOLOv11 세그멘테이션 모델 사용
            # yolov8n-seg.pt는 가장 작은 모델, yolov8x-seg.pt는 가장 큰 모델
            model_name = f"yolov8{model_size}-seg.pt"
            print(f"Loading pretrained YOLO segmentation model: {model_name}...")
            print("Note: Using general YOLO model. For better results, fine-tune with stool-specific dataset.")
            self.model = YOLO(model_name)
        
        self.model.to(device)
        print(f"YOLO segmentation model loaded on {device}")
    
    def segment_stool(
        self,
        image: Image.Image,
        return_mask: bool = True,
        fill_background: str = "white"
    ) -> Tuple[Image.Image, Optional[np.ndarray]]:
        """
        대변 이미지에서 대변 영역만 추출합니다.
        
        Args:
            image: 입력 PIL Image (RGB)
            return_mask: 마스크도 반환할지 여부
            fill_background: 배경 채우기 방식 ('white', 'black', 'transparent')
            
        Returns:
            (segmented_image, mask) 튜플
            - segmented_image: 대변 영역만 남긴 PIL Image
            - mask: 세그멘테이션 마스크 (numpy array, return_mask=True일 때만 반환)
        """
        # PIL Image를 numpy array로 변환
        if image.mode != "RGB":
            image = image.convert("RGB")
        
        image_np = np.array(image)
        original_shape = image_np.shape[:2]  # (height, width)
        
        # YOLO 모델 실행 (인스턴스 세그멘테이션)
        results = self.model.predict(
            image_np,
            conf=self.confidence_threshold,
            device=self.device,
            verbose=False
        )
        
        # 마스크 생성
        mask = np.zeros(original_shape, dtype=np.uint8)
        
        # 결과에서 모든 탐지된 객체의 마스크를 합성
        if len(results) > 0 and results[0].masks is not None:
            # 여러 마스크가 있을 수 있음 (여러 객체 탐지)
            for mask_data in results[0].masks.data:
                # 마스크를 원본 이미지 크기로 리사이즈
                mask_resized = self._resize_mask(
                    mask_data.cpu().numpy(),
                    original_shape
                )
                # 마스크 합성 (OR 연산)
                mask = np.maximum(mask, (mask_resized * 255).astype(np.uint8))
        
        # 마스크가 없거나 너무 작으면 전체 이미지를 반환
        if mask.sum() == 0:
            print("Warning: No stool region detected. Returning original image.")
            if return_mask:
                return image.copy(), mask
            return image.copy(), None
        
        # 마스크를 사용하여 대변 영역만 추출
        segmented_image = self._apply_mask(
            image_np,
            mask,
            fill_background=fill_background
        )
        
        segmented_pil = Image.fromarray(segmented_image)
        
        if return_mask:
            return segmented_pil, mask
        return segmented_pil, None
    
    def _resize_mask(self, mask: np.ndarray, target_shape: Tuple[int, int]) -> np.ndarray:
        """
        마스크를 타겟 크기로 리사이즈.
        
        Args:
            mask: 원본 마스크 (H, W)
            target_shape: 타겟 크기 (height, width)
            
        Returns:
            리사이즈된 마스크
        """
        if mask.shape[:2] == target_shape:
            return mask
        
        # 마스크를 0-1 범위로 정규화
        if mask.max() > 1.0:
            mask = mask / 255.0
        
        # cv2.resize 사용하여 리사이즈
        mask_resized = cv2.resize(
            mask,
            (target_shape[1], target_shape[0]),  # (width, height)
            interpolation=cv2.INTER_LINEAR
        )
        
        # 임계값 적용하여 이진 마스크로 만들기
        mask_resized = (mask_resized > 0.5).astype(np.float32)
        
        return mask_resized
    
    def _apply_mask(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        fill_background: str = "white"
    ) -> np.ndarray:
        """
        마스크를 이미지에 적용하여 배경 제거.
        
        Args:
            image: 원본 이미지 (H, W, 3)
            mask: 이진 마스크 (H, W, 0-255)
            fill_background: 배경 채우기 방식
            
        Returns:
            마스크가 적용된 이미지
        """
        # 마스크를 3채널로 확장
        if len(mask.shape) == 2:
            mask_3ch = np.stack([mask] * 3, axis=-1)
        else:
            mask_3ch = mask
        
        # 마스크 정규화 (0-1 범위)
        mask_normalized = mask_3ch.astype(np.float32) / 255.0
        
        # 배경 색상 결정
        if fill_background == "white":
            bg_color = np.array([255, 255, 255], dtype=np.uint8)
        elif fill_background == "black":
            bg_color = np.array([0, 0, 0], dtype=np.uint8)
        else:  # transparent - alpha 채널 추가 필요하므로 여기서는 white로 처리
            bg_color = np.array([255, 255, 255], dtype=np.uint8)
        
        # 마스크 적용: 마스크 영역은 원본, 나머지는 배경 색상
        segmented = (
            image.astype(np.float32) * mask_normalized +
            bg_color.astype(np.float32) * (1 - mask_normalized)
        ).astype(np.uint8)
        
        return segmented


# 전역 세그멘터 인스턴스
_segmenter_instance: Optional[StoolSegmenter] = None


def get_segmenter(
    model_path: Optional[str] = None,
    model_size: str = "n",
    device: Optional[str] = None,
    confidence_threshold: float = 0.25
) -> StoolSegmenter:
    """
    전역 StoolSegmenter 인스턴스를 가져오거나 생성합니다.
    
    Args:
        model_path: 사전 학습된 YOLO 모델 경로
        model_size: 모델 크기 ('n', 's', 'm', 'l', 'x')
        device: 사용할 디바이스
        confidence_threshold: 탐지 신뢰도 임계값
        
    Returns:
        StoolSegmenter 인스턴스
    """
    global _segmenter_instance
    
    if _segmenter_instance is None:
        _segmenter_instance = StoolSegmenter(
            model_path=model_path,
            model_size=model_size,
            device=device,
            confidence_threshold=confidence_threshold
        )
    
    return _segmenter_instance


def segment_stool_by_color(
    image: Image.Image,
    fill_background: str = "white"
) -> Tuple[Image.Image, np.ndarray]:
    """
    색상 기반 대변 영역 세그멘테이션.
    YOLO 모델 없이 대변의 갈색/황금색 특성을 이용해 배경을 제거합니다.
    
    Args:
        image: 입력 PIL Image (RGB)
        fill_background: 배경 채우기 방식 ('white', 'black')
        
    Returns:
        (segmented_image, mask) 튜플
    """
    if image.mode != "RGB":
        image = image.convert("RGB")
    
    image_np = np.array(image)
    h, w = image_np.shape[:2]
    
    # RGB를 HSV로 변환 (색상 기반 세그멘테이션에 유리)
    hsv = cv2.cvtColor(image_np, cv2.COLOR_RGB2HSV)
    
    # 대변 색상 범위 정의 (갈색, 황금색, 노란색 계열)
    # HSV 범위:
    # - 갈색: H=10-25, S=50-255, V=50-255
    # - 황금색/노란색: H=15-35, S=100-255, V=100-255
    # - 어두운 갈색: H=5-20, S=100-255, V=30-150
    
    # 낮은 채도/밝기 제외 (흰색, 회색 배경)
    mask1 = cv2.inRange(hsv, (5, 50, 30), (35, 255, 255))
    
    # 추가: RGB 공간에서도 갈색 계열 확인
    r, g, b = image_np[:, :, 0], image_np[:, :, 1], image_np[:, :, 2]
    
    # 갈색 조건: R > G > B (대략적으로)
    brown_mask = (r > g) & (g > b) & (r > 80) & (g > 50) & (b > 30)
    brown_mask = brown_mask.astype(np.uint8) * 255
    
    # 두 마스크 결합
    mask = cv2.bitwise_or(mask1, brown_mask)
    
    # 노이즈 제거 (morphological operations)
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)  # 작은 구멍 채우기
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)   # 작은 노이즈 제거
    
    # 가장 큰 연결된 영역만 유지 (배경 노이즈 제거)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    
    if num_labels > 1:  # 배경(0) 외에 다른 영역이 있으면
        # 배경을 제외한 가장 큰 영역 찾기
        largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        mask = (labels == largest_label).astype(np.uint8) * 255
    
    # 마스크가 너무 작으면 (전체의 5% 미만) 실패로 간주
    mask_ratio = np.sum(mask > 0) / (h * w)
    if mask_ratio < 0.05:
        # 원본 반환
        if fill_background == "white":
            bg_color = np.array([255, 255, 255], dtype=np.uint8)
        else:
            bg_color = np.array([0, 0, 0], dtype=np.uint8)
        
        mask_3ch = np.stack([mask] * 3, axis=-1) / 255.0
        segmented = (
            image_np.astype(np.float32) * mask_3ch +
            bg_color.astype(np.float32) * (1 - mask_3ch)
        ).astype(np.uint8)
        return Image.fromarray(segmented), mask
    
    # 선택적: GrabCut으로 마스크 정제 (느리지만 더 정확)
    # 주석 처리: 기본적으로 morphological operations만 사용 (빠름)
    # 필요시 아래 주석을 해제하여 사용
    # try:
    #     bgd_model = np.zeros((1, 65), np.float64)
    #     fgd_model = np.zeros((1, 65), np.float64)
    #     mask_gc = np.zeros((h, w), np.uint8)
    #     mask_gc[mask > 127] = cv2.GC_PR_FGD
    #     mask_gc[mask <= 127] = cv2.GC_BGD
    #     cv2.grabCut(image_np, mask_gc, None, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_MASK)
    #     mask = np.where((mask_gc == cv2.GC_FGD) | (mask_gc == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    # except:
    #     pass
    
    # 마스크 적용
    if fill_background == "white":
        bg_color = np.array([255, 255, 255], dtype=np.uint8)
    else:
        bg_color = np.array([0, 0, 0], dtype=np.uint8)
    
    mask_3ch = np.stack([mask] * 3, axis=-1) / 255.0
    segmented = (
        image_np.astype(np.float32) * mask_3ch +
        bg_color.astype(np.float32) * (1 - mask_3ch)
    ).astype(np.uint8)
    
    return Image.fromarray(segmented), mask


def segment_stool_region(
    image: Image.Image,
    model_path: Optional[str] = None,
    model_size: str = "n",
    confidence_threshold: float = 0.25,
    fill_background: str = "white",
    use_color_segmentation: bool = True
) -> Image.Image:
    """
    대변 이미지에서 대변 영역만 추출하는 편의 함수.
    
    Args:
        image: 입력 PIL Image
        model_path: 사전 학습된 YOLO 모델 경로 (None이면 사전 학습 모델 사용)
        model_size: 모델 크기 ('n', 's', 'm', 'l', 'x')
        confidence_threshold: 탐지 신뢰도 임계값
        fill_background: 배경 채우기 방식 ('white', 'black')
        use_color_segmentation: True면 색상 기반 세그멘테이션 사용, False면 YOLO 사용
        
    Returns:
        대변 영역만 추출된 PIL Image
    """
    # 색상 기반 세그멘테이션 사용 (YOLO 없이)
    if use_color_segmentation:
        segmented_image, _ = segment_stool_by_color(image, fill_background=fill_background)
        return segmented_image
    
    # YOLO 기반 세그멘테이션 (기존 방식)
    segmenter = get_segmenter(
        model_path=model_path,
        model_size=model_size,
        confidence_threshold=confidence_threshold
    )
    
    segmented_image, _ = segmenter.segment_stool(
        image,
        return_mask=False,
        fill_background=fill_background
    )
    
    return segmented_image
