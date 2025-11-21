import torch
from transformers import ViTImageProcessor, ViTForImageClassification
from PIL import Image
import requests
from io import BytesIO

class FoodClassifier:
    def __init__(self):
        # Food-101 데이터셋으로 사전 학습된 ViT 모델 로드
        # model_name을 변경하여 다른 아키텍처(ResNet, EfficientNet 등)로 교체 가능
        self.model_name = 'nateraw/food'
        
        print(f"Loading model: {self.model_name}...")
        
        # 이미지 전처리기 (Resize, Normalize 등을 담당)
        self.processor = ViTImageProcessor.from_pretrained(self.model_name)
        
        # 분류 모델 로드
        self.model = ViTForImageClassification.from_pretrained(self.model_name)
        
        # 평가 모드로 전환 (Dropout 등을 비활성화)
        self.model.eval()
        
    def predict(self, image_source, top_k=3):
        """
        이미지를 입력받아 상위 k개의 예측 결과를 반환합니다.
        image_source: 이미지 파일 경로(str) 또는 URL(str)
        """
        # 1. 이미지 로드
        image = self._load_image(image_source)
        if image is None:
            return
            
        # 2. 전처리 (Preprocessing)
        # PyTorch 텐서로 변환 및 배치 차원 추가 (C, H, W -> 1, C, H, W)
        inputs = self.processor(images=image, return_tensors="pt")
        
        # 3. 추론 (Inference)
        with torch.no_grad(): # 그래디언트 계산 비활성화 (메모리 절약)
            outputs = self.model(**inputs)
            
        # 4. 결과 후처리 (Post-processing)
        logits = outputs.logits
        probabilities = torch.nn.functional.softmax(logits, dim=-1)[0]
        
        # 상위 k개 확률과 인덱스 추출
        top_probs, top_indices = torch.topk(probabilities, top_k)
        
        results = []
        for prob, idx in zip(top_probs, top_indices):
            label = self.model.config.id2label[idx.item()]
            confidence = prob.item()
            results.append((label, confidence))
            
        return results

    def _load_image(self, source):
        try:
            if source.startswith('http'):
                response = requests.get(source)
                img = Image.open(BytesIO(response.content))
            else:
                img = Image.open(source)
            return img.convert("RGB") # PNG 등의 투명 채널 제거
        except Exception as e:
            print(f"Error loading image: {e}")
            return None

# --- 실행 예시 ---
if __name__ == "__main__":
    # 분류기 인스턴스 생성
    classifier = FoodClassifier()
    
    # 테스트할 이미지 URL (피자 이미지)
    test_img_url = "test.jpg"
    
    print("\nAnalyzing image...")
    predictions = classifier.predict(test_img_url)
    
    print("\n[Analysis Result]")
    for i, (food, conf) in enumerate(predictions):
        print(f"{i+1}. {food}: {conf*100:.2f}%")