"""
FastAPI 서버 테스트 스크립트
"""
import requests
from pathlib import Path


def test_api_server():
    """API 서버 테스트"""
    base_url = "http://localhost:8000"
    
    print("=" * 60)
    print("FastAPI 서버 테스트")
    print("=" * 60)
    
    # 1. 헬스 체크
    print("\n1. Testing GET /")
    try:
        response = requests.get(f"{base_url}/")
        print(f"   Status: {response.status_code}")
        print(f"   Response: {response.json()}")
    except requests.exceptions.ConnectionError:
        print("   [ERROR] 서버가 실행 중이지 않습니다!")
        print("   먼저 다음 명령으로 서버를 실행하세요:")
        print("   uvicorn main:app --reload")
        return
    except Exception as e:
        print(f"   [ERROR] {e}")
        return
    
    # 2. 상세 헬스 체크
    print("\n2. Testing GET /health")
    try:
        response = requests.get(f"{base_url}/health")
        print(f"   Status: {response.status_code}")
        health_data = response.json()
        print(f"   Response: {health_data}")
        if health_data.get("model_loaded"):
            print("   [OK] 모델이 로드되었습니다")
        else:
            print("   [WARNING] 모델이 로드되지 않았습니다")
    except Exception as e:
        print(f"   [ERROR] {e}")
    
    # 3. 이미지 분석 테스트
    print("\n3. Testing POST /analyze")
    image_dir = Path("data/images/stool")
    image_files = list(image_dir.glob("*.jpg")) + list(image_dir.glob("*.jpeg")) + list(image_dir.glob("*.png"))
    
    if not image_files:
        print("   [WARNING] 테스트할 이미지가 없습니다")
        return
    
    # 첫 번째 이미지로 테스트
    test_image = image_files[0]
    print(f"   Testing with: {test_image.name}")
    
    try:
        with open(test_image, "rb") as f:
            files = {"image": (test_image.name, f, "image/jpeg")}
            response = requests.post(f"{base_url}/analyze", files=files)
        
        print(f"   Status: {response.status_code}")
        
        if response.status_code == 200:
            result = response.json()
            print(f"   [SUCCESS] 분석 완료!")
            print(f"   - Bristol Type: {result['bristol_type']}")
            print(f"   - Description: {result['description']}")
            print(f"   - Color Analysis: {result['color_analysis']}")
            print(f"   - Health Flag: {result['health_flag']}")
            print(f"   - Confidence: {result['confidence']:.2%}")
        else:
            print(f"   [ERROR] {response.json()}")
            
    except Exception as e:
        print(f"   [ERROR] {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "=" * 60)
    print("테스트 완료!")
    print("=" * 60)
    print("\n추가 테스트:")
    print("  - 브라우저에서 http://localhost:8000/docs 접속")
    print("  - Swagger UI에서 /analyze 엔드포인트 직접 테스트 가능")


if __name__ == "__main__":
    test_api_server()
