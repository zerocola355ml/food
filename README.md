# 💩 Stool Analysis AI API

[![FastAPI](https://img.shields.io/badge/FastAPI-005571?style=for-the-badge&logo=fastapi)](https://fastapi.tiangolo.com/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-00A9E0?style=for-the-badge&logo=ultralytics&logoColor=white)](https://github.com/ultralytics/ultralytics)
[![Docker](https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://www.docker.com/)

**Stool Analysis AI API**는 사용자의 대변 이미지를 분석하여 **Bristol Stool Scale (Type 1-7)**을 분류하고 건강 상태를 평가하는 의료 보조 AI 솔루션입니다. FastAPI 기반의 고성능 API 서버로 설계되었습니다.

---

## ✨ 핵심 기능

- **Bristol Stool Scale 분류**: EfficientNet-V2-S 모델을 통해 대변의 형태를 7가지 타입으로 정밀 분류
- **YOLOv8 기반 세그멘테이션**: 변기, 기저귀 등 불필요한 배경을 제거하고 대변 영역만 추출하여 분석 정확도 극대화
- **실시간 건강 상태 평가**: 분류 결과에 따른 건강 플래그(Healthy, Concerning, Unhealthy) 제공
- **Privacy First**: 모든 이미지는 메모리에서 처리되며, 디스크에 저장되지 않아 개인정보 보호 강화
- **자동 문서화**: Swagger UI(`/docs`)를 통한 쉽고 빠른 API 테스트 지원
- **사용자 친화적 웹 인터페이스**: 이미지를 드래그 앤 드롭하여 간편하게 분석 결과를 확인할 수 있는 웹 페이지 제공

---

## 🌐 웹 인터페이스 사용 방법

API 호출 외에도 간단한 웹 페이지를 통해 서비스를 이용할 수 있습니다.

1.  **서버 실행**: 아래 [시작하기](#-시작하기) 섹션의 안내에 따라 서버를 실행합니다.
2.  **페이지 접속**: 브라우저에서 `http://127.0.0.1:8000` 주소로 접속합니다.
3.  **이미지 업로드**: 분석할 사진을 화면 중앙에 드래그하거나 클릭하여 선택합니다.
4.  **분석 확인**: `분석하기` 버튼을 누르면 AI가 분석한 브리스톨 단계와 건강 상태가 화면에 표시됩니다.

---

## 🛠 기술 스택

### Backend
- **Framework**: FastAPI (Asynchronous Web Framework)
- **Data Validation**: Pydantic v2
- **Server**: Uvicorn

### AI/ML
- **Deep Learning**: PyTorch
- **Classification**: EfficientNet-V2-S
- **Segmentation**: YOLOv8 (Ultralytics)
- **Augmentation**: Albumentations

---

## 🚀 시작하기

### 1. 요구 사항
- Python 3.10+
- Docker (선택 사항)

### 2. 로컬 설치 및 실행

```bash
# 저장소 복제
git clone https://github.com/your-username/stool-analysis-ai.git
cd stool-analysis-ai

# 가상환경 활성화 (Windows PowerShell 기준)
.\foodenv\Scripts\Activate.ps1

# 의존성 설치
pip install -r requirements.txt

# 서버 실행
uvicorn main:app --reload
```

서버가 실행되면 아래 주소들을 통해 접속할 수 있습니다.
- **웹 인터페이스**: `http://127.0.0.1:8000` (일반 사용자용)
- **API 문서 (Swagger)**: `http://127.0.0.1:8000/docs` (개발자 테스트용)

### 3. Docker 사용
```bash
# 이미지 빌드
docker build -t stool-analysis-api .

# 컨테이너 실행
docker run -p 8000:8000 stool-analysis-api
```

---

## 📖 API 엔드포인트

### `GET /health`
서버 및 모델 상태를 확인합니다.

### `POST /analyze`
이미지를 업로드하여 분석 결과를 받습니다.

- **요청 본문**: `image` (Multipart File)
- **응답 예시**:
```json
{
  "bristol_type": 4,
  "description": "Like a sausage or snake, smooth and soft",
  "color_analysis": "Normal Brown",
  "health_flag": "Healthy",
  "confidence": 0.92,
  "warning": "이 분석 결과는 참고용이며 의학적 진단을 대체할 수 없습니다."
}
```

---

## 🏗 아키텍처

본 프로젝트는 유지보수와 확장을 위해 계층화된 구조를 따릅니다.

- **main.py**: API 라우팅 및 엔드포인트 정의
- **services.py**: 비즈니스 로직 오케스트레이션
- **segmentation.py**: YOLO 기반 객체 탐지 및 영역 추출
- **models.py**: PyTorch 모델 아키텍처 정의
- **utils.py**: 이미지 전처리 및 유틸리티

상세 아키텍처는 [ARCHITECTURE.md](./ARCHITECTURE.md)를 참조하세요.

---

## ⚠️ 의료 면책 조항 (Medical Disclaimer)

이 프로젝트에서 제공하는 분석 결과는 AI 모델의 예측값이며, 실제 의료 전문가의 진단을 대체할 수 없습니다. 건강상의 문제가 의심되는 경우 반드시 전문 의료 기관을 방문하여 검사를 받으시기 바랍니다.

---

## 📄 라이선스
이 프로젝트는 개인 포트폴리오 및 연구 목적으로 제작되었습니다.
