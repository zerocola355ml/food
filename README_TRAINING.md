# 모델 학습 가이드

## 학습 준비

### 1. 레이블 파일 준비

각 이미지의 Bristol Stool Scale 타입(1-7)을 지정해야 합니다.

#### 방법 1: 기존 레이블 파일 수정
```bash
# labels.json 파일을 열어서 각 이미지의 타입을 수정
{
  "IMG_9917.jpg": 4,  # 실제 Bristol 타입으로 변경
  "IMG_9900.jpg": 3,  # 실제 Bristol 타입으로 변경
  ...
}
```

#### 방법 2: 레이블 템플릿 생성
```bash
python train.py --create_labels
# labels.json 파일이 생성되면 각 이미지의 타입을 수정하세요
```

### 2. 데이터셋 구조 확인

```
data/
└── images/
    └── stool/
        ├── IMG_9917.jpg
        ├── IMG_9900.jpg
        └── ... (기타 이미지들)
```

## 학습 실행

### 기본 학습
```bash
# 가상환경 활성화
.\foodenv\Scripts\Activate.ps1

# 기본 설정으로 학습 시작
python train.py
```

### 커스텀 설정으로 학습
```bash
python train.py \
    --data_dir data/images/stool \
    --labels_file labels.json \
    --epochs 100 \
    --batch_size 4 \
    --learning_rate 1e-4 \
    --output_dir checkpoints \
    --segmentation_model_size n \
    --segmentation_confidence 0.25
```

**중요**: 기본적으로 세그멘테이션이 활성화되어 있습니다. 이는 추론 시와 동일한 전처리를 보장하여 모델 성능을 향상시킵니다. 세그멘테이션을 비활성화하려면 `--no_segmentation` 플래그를 사용하세요.

### 학습 재개
```bash
python train.py --resume checkpoints/checkpoint_epoch_50.pth
```

## 학습 파라미터 설명

- `--data_dir`: 이미지 디렉토리 경로 (기본: `data/images/stool`)
- `--labels_file`: 레이블 JSON 파일 경로 (기본: `labels.json`)
- `--epochs`: 학습 에포크 수 (기본: 50)
- `--batch_size`: 배치 크기 (기본: 4, GPU 메모리에 따라 조정)
- `--learning_rate`: 학습률 (기본: 1e-4)
- `--output_dir`: 체크포인트 저장 디렉토리 (기본: `checkpoints`)
- `--resume`: 재개할 체크포인트 경로
- `--create_labels`: 레이블 파일 템플릿 생성
- `--no_segmentation`: 세그멘테이션 비활성화 (배경 제거 안 함, 기본값: 활성화)
- `--segmentation_model_size`: 세그멘테이션 모델 크기 (기본: 'n', 선택: 'n', 's', 'm', 'l', 'x')
- `--segmentation_confidence`: 세그멘테이션 신뢰도 임계값 (기본: 0.25)

## 학습 과정

1. **데이터 로딩**: 이미지와 레이블 로드
2. **세그멘테이션 적용**: YOLO 기반 대변 영역 추출 (배경 제거) - **추론 시와 동일한 전처리**
3. **데이터 분할**: 80% 학습, 20% 검증
4. **데이터 증강**: 학습 시 Albumentations 파이프라인 적용
5. **모델 학습**: ImageNet pretrained weights로 시작
6. **체크포인트 저장**: 최고 성능 모델 자동 저장

## 체크포인트 구조

```
checkpoints/
├── best_model.pth          # 최고 성능 모델
├── checkpoint_epoch_10.pth # 10 에포크마다 저장
├── checkpoint_epoch_20.pth
└── ...
```

## 학습된 모델 사용

### API 서버에서 사용
`model.py`의 `load_model()` 함수를 수정:

```python
def load_model() -> nn.Module | None:
    model = create_stool_classifier(
        num_classes=7,
        pretrained=True,
        checkpoint_path="checkpoints/best_model.pth",  # 학습된 모델 경로
        device=device
    )
    return model
```

### 추론 스크립트에서 사용
```python
from models import create_stool_classifier

model = create_stool_classifier(
    num_classes=7,
    pretrained=True,
    checkpoint_path="checkpoints/best_model.pth",
    device="cuda"
)
```

## 주의사항

1. **세그멘테이션 적용**: 기본적으로 훈련 시에도 세그멘테이션이 적용됩니다. 이는 추론 시와 동일한 전처리를 보장하여 모델 성능을 향상시킵니다.
2. **데이터 부족**: 현재 6개 이미지만 있으므로 데이터 증강이 매우 중요합니다.
3. **레이블 정확도**: 각 이미지의 Bristol 타입을 정확히 지정해야 합니다.
4. **과적합 주의**: 데이터가 적으므로 조기 종료(Early Stopping)를 고려하세요.
5. **검증 정확도**: 검증 데이터가 적어 정확도가 불안정할 수 있습니다.
6. **세그멘테이션 성능**: YOLO 모델이 대변 영역을 정확히 탐지하지 못할 경우, 원본 이미지로 대체됩니다.

## 데이터 증강 전략

학습 시 자동으로 적용되는 증강:
- 조명 변환: 밝기, 대비, 색상 조정
- 질감 변환: 노이즈, 블러, 샤프닝
- 미세한 기하학적 변환: 형태 유지하면서 약간의 변형

## 성능 개선 팁

1. **더 많은 데이터 수집**: 최소 50-100개 이상 권장
2. **Transfer Learning**: ImageNet pretrained weights 활용 (현재 적용됨)
3. **Fine-tuning**: 백본은 고정하고 분류 헤드만 학습
4. **앙상블**: 여러 모델의 예측 결합

## 문제 해결

### Out of Memory 오류
- `--batch_size`를 줄이세요 (예: 2 또는 1)
- 이미지 크기를 줄이세요

### 학습이 수렴하지 않음
- `--learning_rate`를 조정하세요 (예: 1e-5)
- 더 많은 에포크로 학습하세요

### 검증 정확도가 낮음
- 레이블이 정확한지 확인하세요
- 더 많은 데이터를 수집하세요
- 데이터 증강 강도를 조정하세요
