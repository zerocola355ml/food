# 세그멘테이션 테스트 가이드

## 배경 제거 결과 확인하기

`data/images/stool/` 안의 이미지들에 대해 배경 제거가 잘 되는지 확인하는 방법입니다.

## 1. 필요한 패키지 설치

먼저 ultralytics 라이브러리를 설치해야 합니다:

```bash
# 가상환경 활성화
.\foodenv\Scripts\Activate.ps1

# requirements.txt의 모든 패키지 설치
pip install -r requirements.txt
```

또는 ultralytics만 설치:

```bash
pip install ultralytics>=8.0.0
```

## 2. 테스트 스크립트 실행

```bash
# 기본 설정으로 실행 (모든 이미지 테스트)
python test_segmentation.py
```

### 커스텀 옵션

```bash
# 모델 크기 변경 (더 큰 모델 = 더 정확하지만 느림)
python test_segmentation.py --model_size s

# 신뢰도 임계값 조정 (높을수록 더 확실한 탐지만)
python test_segmentation.py --confidence 0.3

# 출력 디렉토리 변경
python test_segmentation.py --output_dir results/segmented
```

### 사용 가능한 옵션

- `--image_dir`: 테스트할 이미지 디렉토리 (기본: `data/images/stool`)
- `--output_dir`: 결과 저장 디렉토리 (기본: `data/images/stool_segmented`)
- `--model_size`: 세그멘테이션 모델 크기 (기본: `n`, 선택: `n`, `s`, `m`, `l`, `x`)
- `--confidence`: 탐지 신뢰도 임계값 (기본: `0.25`)

## 3. 결과 확인

실행 후 `data/images/stool_segmented/` 폴더에 다음 파일들이 생성됩니다:

- `segmented_*.jpg`: 배경 제거된 결과 이미지
- `mask_*.jpg`: 세그멘테이션 마스크 (검은색=제거된 영역, 흰색=유지된 영역)

## 4. 결과 해석

### 좋은 결과 ✅
- 마스크 비율이 5-80% 범위: 대변 영역만 적절히 추출됨
- 배경(변기, 기저귀 등)이 제거되고 대변만 남아있음

### 문제가 있는 경우 ⚠️

1. **마스크 비율 < 1%**
   - 대변 영역이 탐지되지 않았습니다
   - 해결: `--confidence` 값을 낮추세요 (예: 0.1)

2. **마스크 비율 > 95%**
   - 거의 모든 영역이 유지되었습니다 (배경 제거 실패)
   - 해결: `--model_size`를 더 큰 모델로 변경하거나 커스텀 모델 학습 필요

3. **마스크가 없음**
   - YOLO 모델이 대변을 탐지하지 못했습니다
   - 원본 이미지가 그대로 저장됩니다

## 5. 현재 이미지 목록

현재 `data/images/stool/`에 있는 이미지:
- `images.jpg`
- `images (1).jpg`
- `QLwf5MM7SatkBserfoqEc.png`
- `9RvNJSHaKRlbtmfTDQqLi.png`

(그 외 IMG_*.jpg 파일들도 있을 수 있습니다)

## 참고사항

⚠️ **중요**: YOLOv8 사전 학습 모델은 COCO 데이터셋으로 학습되어 있어 "대변" 클래스를 직접 인식하지 못합니다. 

따라서:
1. 다른 객체를 탐지할 수 있음 (특히 형태가 비슷한 물체)
2. 대변 영역을 제대로 탐지하지 못할 수 있음
3. **더 나은 결과를 위해서는 대변 전용 데이터셋으로 YOLO 모델을 fine-tuning하는 것을 권장합니다**

현재 모델은 범용 객체 탐지 모델이므로, 대변 특화 결과를 기대하기 어렵습니다.
