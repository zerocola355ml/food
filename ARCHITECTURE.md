# 대변 이미지 분석 API 프로젝트 아키텍처

## 프로젝트 개요

Bristol Stool Scale (Type 1-7) 분류 및 색상 이상 탐지를 위한 FastAPI 기반 REST API입니다. 의료 AI 애플리케이션으로, 환자의 대변 이미지를 분석하여 건강 상태를 평가합니다.

## 기술 스택

### Backend Framework
- **FastAPI** (0.104+): 비동기 웹 프레임워크
- **Python** 3.10+: 프로그래밍 언어

### AI/ML 라이브러리
- **PyTorch** (2.0+): 딥러닝 프레임워크
- **torchvision**: EfficientNet-V2-S with ImageNet pretrained weights
- **Ultralytics** (8.0+): YOLOv8/v11 기반 인스턴스 세그멘테이션 (대변 영역 추출)
- **Albumentations** (1.3+): 고급 데이터 증강 (질감/조명 변환)
- **PIL (Pillow)**: 이미지 처리
- **OpenCV (cv2)**: 이미지 마스크 처리

### 데이터 검증
- **Pydantic v2**: 요청/응답 스키마 검증

### 배포
- **Docker**: 컨테이너화
- **Uvicorn**: ASGI 서버

## 프로젝트 구조

```
food/
├── main.py                 # FastAPI 애플리케이션 진입점 (API 엔드포인트)
├── model.py                # 모델 로딩 및 추론 로직
├── models.py               # PyTorch 모델 정의 (StoolClassifier)
├── schemas.py              # Pydantic 요청/응답 모델
├── services.py             # 비즈니스 로직 레이어
├── segmentation.py         # YOLO 기반 대변 영역 세그멘테이션 모듈
├── utils.py                # 이미지 전처리 및 유틸리티 함수
├── __init__.py             # Python 패키지 초기화
├── requirements.txt        # Python 의존성 목록
├── Dockerfile              # Docker 컨테이너 설정
├── .dockerignore           # Docker 빌드 최적화
├── .gitignore              # Git 제외 파일 목록
├── .cursorrules            # 프로젝트 규칙 및 가이드라인
├── ARCHITECTURE.md         # 프로젝트 아키텍처 문서 (본 문서)
├── test_model.py           # 모델 테스트 스크립트
└── data/                   # 데이터 폴더 (Git 제외)
    ├── images/
    │   └── stool/          # 대변 이미지 저장 위치
    └── README.md           # 데이터 폴더 설명

참고:
- test.py: 삭제됨 (음식 분류 관련 코드)
- test.jpg: 테스트 이미지 (유지, 대변 이미지 테스트용으로 사용 가능)
- data/ 폴더: .gitignore에 포함되어 Git에 커밋되지 않음
```

## 데이터 흐름

### 1. 이미지 업로드 및 분석 요청

```
Client (HTTP Request)
    ↓
FastAPI Router (main.py)
    ↓
Image Validation (utils.py)
    ↓
Image Preprocessing with Segmentation (utils.py + segmentation.py)
    ↓ (YOLO-based segmentation to extract stool region only)
Business Logic (services.py)
    ↓
Model Inference (model.py)
    ↓
Response Formatting (schemas.py)
    ↓
Client (JSON Response)
```

### 2. 상세 데이터 흐름 (API)
... (생략)

### 3. 학습 프로세스 최적화 (train.py)
- **세그멘테이션 캐싱**: 매 에포크마다 반복되는 세그멘테이션 연산을 방지하기 위해 첫 에포크 수행 후 결과를 메모리에 캐싱합니다.
- **상태 분리**: random_split 대신 개별 데이터셋 인스턴스를 사용하여 학습(Train)과 검증(Validation) 모드의 설정(Augmentation 등)이 섞이지 않도록 보장합니다.
- **성능**: 34개 내외의 소규모 데이터셋의 경우 첫 에포크 이후 학습 속도가 약 10~20배 향상됩니다.

### 2. 상세 데이터 흐름

```
[POST /analyze]
1. 클라이언트가 이미지 파일을 multipart/form-data로 업로드
   └─ FastAPI의 UploadFile을 통해 수신

2. utils.validate_image()
   └─ 파일 형식 검증 (JPEG, PNG, WebP)
   └─ Content-Type 검증

3. 이미지 바이트를 메모리에서 읽기 (디스크 저장 없음)
   └─ Privacy First 원칙 준수

4. utils.preprocess_image_with_segmentation()
   └─ PIL Image로 변환
   └─ RGB 변환
   └─ segmentation.segment_stool_region() - YOLO 기반 세그멘테이션
      └─ YOLOv8/v11 모델로 대변 영역만 추출 (변기, 기저귀 등 배경 제거)
      └─ 마스크 생성 및 적용
   └─ 표준 크기로 리사이즈 (224x224)

5. services.StoolAnalysisService.analyze_stool_image()
   └─ 비즈니스 로직 오케스트레이션
   └─ 모델 로딩 확인 및 초기화
   └─ 모델 추론 호출
   └─ 에러 처리 및 결과 반환

6. models.StoolClassifier.predict_bristol_type()
   └─ EfficientNet-V2-S 백본을 사용한 Bristol Stool Scale 분류
   └─ 7개 클래스에 대한 확률값 반환
   └─ model.analyze_color()로 색상 분석 (향후 구현)
   └─ model.determine_health_flag()로 건강 플래그 결정

7. schemas.AnalysisResult로 응답 구성
   └─ Pydantic 모델로 자동 검증
   └─ 의료 면책 조항 포함

8. JSON 응답 반환
```

## 파일별 역할

### main.py
- **역할**: FastAPI 애플리케이션 진입점 및 라우팅
- **주요 기능**:
  - FastAPI 앱 초기화 및 설정
  - CORS 미들웨어 설정
  - Lifespan 이벤트 관리 (모델 로딩 및 서비스 초기화)
  - API 엔드포인트 정의:
    - `GET /`: 헬스 체크
    - `GET /health`: 상세 헬스 체크 (모델 로딩 상태 포함)
    - `POST /analyze`: 대변 이미지 분석
  - 전역 예외 처리
  - services.py의 StoolAnalysisService를 통해 비즈니스 로직 호출

### models.py
- **역할**: PyTorch 모델 아키텍처 정의
- **주요 클래스**:
  - `StoolClassifier`: EfficientNet-V2-S 기반 Bristol Stool Scale 분류 모델
    - `forward()`: 모델 순전파 (logits 반환)
    - `predict_proba()`: 클래스별 확률값 반환
    - `predict_bristol_type()`: Bristol 타입 예측 (1-7)
    - `analyze_color()`: 색상 분석 (향후 구현 예정)
  - `create_stool_classifier()`: 모델 생성 팩토리 함수

### model.py
- **역할**: AI 모델 로딩 및 추론 로직
- **주요 기능**:
  - `load_model()`: PyTorch 모델 로딩 (models.py의 StoolClassifier 사용)
  - `predict_stool_type()`: Bristol Stool Scale 분류
  - `analyze_color()`: 색상 이상 탐지
  - `determine_health_flag()`: 건강 상태 플래그 결정
  - Bristol Stool Scale 설명 딕셔너리

### schemas.py
- **역할**: Pydantic 모델 정의 및 검증
- **주요 모델**:
  - `AnalysisResult`: 분석 결과 응답 스키마
    - bristol_type: 1-7
    - description: Bristol 타입 설명
    - color_analysis: 색상 분석 결과
    - health_flag: Healthy/Concerning/Unhealthy
    - confidence: 신뢰도 (0.0-1.0)
    - warning: 의료 면책 조항
  - `ErrorResponse`: 에러 응답 스키마

### services.py
- **역할**: 비즈니스 로직 레이어
- **주요 클래스/함수**:
  - `StoolAnalysisService`: 분석 서비스 클래스
    - `analyze_stool_image()`: 이미지 분석 오케스트레이션
    - 모델 관리 및 초기화
    - 에러 처리 및 예외 관리
  - `get_analysis_service()`: 전역 서비스 인스턴스 팩토리 함수

### utils.py
- **역할**: 유틸리티 함수 및 이미지 전처리
- **주요 기능**:
  - `validate_image()`: 이미지 파일 검증
  - `preprocess_image()`: 이미지 전처리 (리사이즈, RGB 변환)
  - `preprocess_image_with_segmentation()`: 세그멘테이션 포함 이미지 전처리
  - `normalize_image()`: 이미지 정규화 (향후 확장용)

### segmentation.py
- **역할**: YOLOv8/v11 기반 대변 영역 세그멘테이션
- **주요 클래스/함수**:
  - `StoolSegmenter`: YOLO 기반 세그멘테이션 클래스
    - `segment_stool()`: 대변 영역만 추출 (배경 제거)
    - 인스턴스 세그멘테이션을 통해 변기, 기저귀 등 방해요소 제거
  - `get_segmenter()`: 전역 세그멘터 인스턴스 팩토리 함수
  - `segment_stool_region()`: 편의 함수로 대변 영역만 추출

## API 엔드포인트

### GET /
- **설명**: 기본 헬스 체크
- **응답**: `{"message": "Stool Analysis AI API is running"}`

### GET /health
- **설명**: 상세 헬스 체크
- **응답**: 
  ```json
  {
    "status": "healthy",
    "model_loaded": true
  }
  ```

### POST /analyze
- **설명**: 대변 이미지 분석
- **요청**: multipart/form-data (image 파일)
- **응답**: `AnalysisResult` 스키마
- **에러 코드**:
  - 400: 이미지 처리 오류
  - 422: 잘못된 파일 형식
  - 500: 모델 로딩 실패

## 보안 및 프라이버시

### Privacy First 원칙
- 업로드된 이미지는 **디스크에 저장하지 않음**
- 모든 이미지 처리는 **메모리에서 수행**
- 디버깅 목적으로만 명시적 요청 시 저장 가능

### 의료 면책 조항
- 모든 API 응답에 다음 면책 조항 포함:
  > "이 분석 결과는 참고용이며 의학적 진단을 대체할 수 없습니다."

## 의존성 관리

### requirements.txt
```
fastapi>=0.104.0
uvicorn[standard]>=0.24.0
pydantic>=2.0.0
python-multipart>=0.0.6
torch>=2.0.0
torchvision>=0.15.0
albumentations>=1.3.0
pillow>=10.0.0
numpy>=1.24.0
ultralytics>=8.0.0
```

## 배포

### Docker 사용
```bash
# 이미지 빌드
docker build -t stool-analysis-api .

# 컨테이너 실행
docker run -p 8000:8000 stool-analysis-api
```

### 로컬 개발
```bash
# 의존성 설치
pip install -r requirements.txt

# 개발 서버 실행
uvicorn main:app --reload
```

## 주요 기능

### 대변 영역 세그멘테이션
- **YOLOv8/v11 기반 인스턴스 세그멘테이션**: 대변 사진에서 변기, 기저귀 같은 방해요소를 자동으로 제거하고 대변 영역만 추출
- **원본 크기 처리**: 세그멘테이션은 원본 이미지 크기에서 수행하여 정확도 향상
- **자동 배경 제거**: 탐지된 대변 영역 외의 배경은 흰색 또는 검은색으로 채움
- **모델 선택**: YOLOv8n-seg (nano)부터 YOLOv8x-seg (xlarge)까지 다양한 크기 지원

## 확장 계획

### 향후 추가 가능한 기능
1. **세그멘테이션 모델 개선**:
   - 대변 전용 데이터셋으로 YOLO 모델 fine-tuning
   - 커스텀 클래스 정의 (stool, toilet, diaper 등)
   - 세그멘테이션 성능 모니터링

2. **모델 관리**:
   - 여러 모델 버전 지원
   - 모델 A/B 테스팅
   - 모델 성능 모니터링

2. **인증 및 권한**:
   - API 키 인증
   - JWT 토큰 기반 인증
   - 역할 기반 접근 제어

3. **로깅 및 모니터링**:
   - 구조화된 로깅
   - 메트릭 수집 (Prometheus)
   - 에러 추적 (Sentry)

4. **데이터베이스**:
   - 분석 결과 저장 (선택적)
   - 사용자 기록 관리
   - 통계 및 분석

5. **배치 처리**:
   - 여러 이미지 일괄 분석
   - 비동기 작업 큐 (Celery)

## 개발 가이드라인

### 코드 스타일
- **타입 힌팅**: 모든 함수에 타입 힌팅 필수
- **에러 처리**: 명확한 HTTP 상태 코드 반환
- **문서화**: 모든 함수에 docstring 작성

### 모듈 구조
- 각 모듈은 단일 책임 원칙 준수
- 비즈니스 로직은 `services.py`에 집중
- 모델 관련 로직은 `model.py`에 집중
- 유틸리티 함수는 `utils.py`에 집중

### 테스트 전략
- 단위 테스트: 각 함수별 테스트
- 통합 테스트: API 엔드포인트 테스트
- 모델 테스트: 추론 정확도 검증

## 참고 자료

- [FastAPI 공식 문서](https://fastapi.tiangolo.com/)
- [PyTorch 공식 문서](https://pytorch.org/docs/)
- [Bristol Stool Scale](https://en.wikipedia.org/wiki/Bristol_stool_scale)
- [Pydantic v2 문서](https://docs.pydantic.dev/)
