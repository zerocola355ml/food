"""
대변 이미지 분류 모델 학습 스크립트
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from PIL import Image
import numpy as np
from pathlib import Path
from tqdm import tqdm
import albumentations as A
from albumentations.pytorch import ToTensorV2
import json

from models import StoolClassifier, create_stool_classifier
from services import get_training_augmentation_pipeline, get_advanced_augmentation_pipeline
from segmentation import segment_stool_region


class StoolDataset(Dataset):
    """
    대변 이미지 데이터셋 클래스
    """
    
    def __init__(
        self,
        image_dir: str | Path,
        labels_file: str | Path | None = None,
        transform: A.Compose | None = None,
        is_training: bool = True,
        apply_segmentation: bool = True,
        segmentation_model_size: str = "n",
        segmentation_confidence: float = 0.25
    ):
        """
        Args:
            image_dir: 이미지가 저장된 디렉토리
            labels_file: JSON 파일 경로 (선택사항)
                형식: {"image_name.jpg": bristol_type (1-7), ...}
            transform: Albumentations 변환 파이프라인
            is_training: 학습 모드 여부 (증강 적용)
            apply_segmentation: 세그멘테이션 적용 여부 (배경 제거)
            segmentation_model_size: 세그멘테이션 모델 크기 ('n', 's', 'm', 'l', 'x')
            segmentation_confidence: 세그멘테이션 신뢰도 임계값
        """
        self.image_dir = Path(image_dir)
        self.is_training = is_training
        self.apply_segmentation = apply_segmentation
        self.segmentation_model_size = segmentation_model_size
        self.segmentation_confidence = segmentation_confidence
        self._cache = {}  # 세그멘테이션 결과 캐시
        
        # 이미지 파일 찾기
        image_extensions = {'.jpg', '.jpeg', '.png', '.webp', '.JPG', '.JPEG', '.PNG', '.WEBP'}
        self.image_files = sorted([
            f for f in self.image_dir.iterdir()
            if f.is_file() and f.suffix in image_extensions
        ])
        
        # 레이블 로드
        self.labels = {}
        if labels_file and Path(labels_file).exists():
            with open(labels_file, 'r', encoding='utf-8') as f:
                self.labels = json.load(f)
        else:
            # 레이블 파일이 없으면 모든 이미지를 Type 4 (중간값)로 설정
            print(f"[WARNING] 레이블 파일이 없습니다. 모든 이미지를 Type 4로 설정합니다.")
            for img_file in self.image_files:
                self.labels[img_file.name] = 4
        
        # 변환 파이프라인
        if transform is None:
            if is_training:
                # 학습용: Resize + 증강
                training_aug = get_training_augmentation_pipeline()
                # 정규화와 ToTensorV2를 제외한 증강만 추출
                aug_transforms = [t for t in training_aug.transforms 
                                if not isinstance(t, (A.Normalize, ToTensorV2))]
                self.transform = A.Compose([
                    A.Resize(224, 224),  # 모든 이미지를 224x224로 리사이즈
                    *aug_transforms,  # 증강 적용
                    A.Normalize(
                        mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225],
                        max_pixel_value=255.0
                    ),
                    ToTensorV2()
                ])
            else:
                # 검증/테스트용: Resize + 정규화만
                self.transform = A.Compose([
                    A.Resize(224, 224),  # 모든 이미지를 224x224로 리사이즈
                    A.Normalize(
                        mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225],
                        max_pixel_value=255.0
                    ),
                    ToTensorV2()
                ])
        else:
            self.transform = transform
        
        print(f"데이터셋 로드: {len(self.image_files)}개 이미지 (Mode: {'Training' if is_training else 'Validation'})")
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        image_file = self.image_files[idx]
        
        # 캐시된 이미지가 있으면 사용
        if image_file.name in self._cache:
            image = self._cache[image_file.name]
        else:
            # 이미지 로드
            image = Image.open(image_file)
            if image.mode != "RGB":
                image = image.convert("RGB")
            
            # 세그멘테이션 적용 (배경 제거) - 처음 한 번만 수행
            if self.apply_segmentation:
                try:
                    # 색상 기반 세그멘테이션 사용 (YOLO 없이)
                    image = segment_stool_region(
                        image,
                        model_path=None,
                        model_size=self.segmentation_model_size,
                        confidence_threshold=self.segmentation_confidence,
                        fill_background="white",
                        use_color_segmentation=True
                    )
                except Exception as e:
                    # 세그멘테이션 실패 시 원본 이미지 사용
                    print(f"Warning: Segmentation failed for {image_file.name}: {e}. Using original image.")
            
            # 메모리 캐시에 저장 (다음 에포크부터는 이 과정을 건너뜀)
            self._cache[image_file.name] = image
        
        # numpy array로 변환
        image_np = np.array(image)
        
        # 변환 적용 (증강 등은 매번 다르게 적용될 수 있음)
        transformed = self.transform(image=image_np)
        image_tensor = transformed['image']
        
        # 레이블 (0-6으로 변환, 모델 출력은 0-6)
        bristol_type = self.labels.get(image_file.name, 4)
        label = bristol_type - 1  # 1-7 -> 0-6
        
        return image_tensor, label


def create_labels_file(image_dir: str | Path, output_file: str = "labels.json"):
    """
    레이블 파일 템플릿 생성
    
    Args:
        image_dir: 이미지 디렉토리
        output_file: 출력 파일명
    """
    image_dir = Path(image_dir)
    image_extensions = {'.jpg', '.jpeg', '.png', '.webp', '.JPG', '.JPEG', '.PNG', '.WEBP'}
    image_files = [
        f.name for f in image_dir.iterdir()
        if f.is_file() and f.suffix in image_extensions
    ]
    
    labels = {img: 4 for img in image_files}  # 기본값: Type 4
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(labels, f, indent=2, ensure_ascii=False)
    
    print(f"레이블 템플릿 생성: {output_file}")
    print("각 이미지의 Bristol Stool Scale 타입(1-7)을 수정하세요.")


def train_epoch(model, dataloader, criterion, optimizer, device):
    """한 에포크 학습"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(dataloader, desc="Training")
    for images, labels in pbar:
        images = images.to(device)
        labels = labels.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # 통계
        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'acc': f'{100 * correct / total:.2f}%'
        })
    
    epoch_loss = running_loss / len(dataloader)
    epoch_acc = 100 * correct / total
    
    return epoch_loss, epoch_acc


def validate(model, dataloader, criterion, device):
    """검증"""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Validating"):
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    epoch_loss = running_loss / len(dataloader)
    epoch_acc = 100 * correct / total
    
    return epoch_loss, epoch_acc


def main():
    """메인 학습 함수"""
    import argparse
    
    parser = argparse.ArgumentParser(description='대변 이미지 분류 모델 학습')
    parser.add_argument('--data_dir', type=str, default='data/images/stool',
                        help='이미지 디렉토리 경로')
    parser.add_argument('--labels_file', type=str, default='labels.json',
                        help='레이블 JSON 파일 경로')
    parser.add_argument('--epochs', type=int, default=50,
                        help='학습 에포크 수')
    parser.add_argument('--batch_size', type=int, default=4,
                        help='배치 크기')
    parser.add_argument('--learning_rate', type=float, default=1e-4,
                        help='학습률')
    parser.add_argument('--output_dir', type=str, default='checkpoints',
                        help='체크포인트 저장 디렉토리')
    parser.add_argument('--resume', type=str, default=None,
                        help='재개할 체크포인트 경로')
    parser.add_argument('--create_labels', action='store_true',
                        help='레이블 파일 템플릿 생성')
    parser.add_argument('--no_segmentation', action='store_true',
                        help='세그멘테이션 비활성화 (배경 제거 안 함)')
    parser.add_argument('--segmentation_model_size', type=str, default='n',
                        choices=['n', 's', 'm', 'l', 'x'],
                        help='세그멘테이션 모델 크기 (기본: n)')
    parser.add_argument('--segmentation_confidence', type=float, default=0.25,
                        help='세그멘테이션 신뢰도 임계값 (기본: 0.25)')
    
    args = parser.parse_args()
    
    # 레이블 파일 생성 모드
    if args.create_labels:
        create_labels_file(args.data_dir, args.labels_file)
        return
    
    # 디바이스 설정
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # 모든 이미지 파일 목록 가져오기 및 분할
    image_dir = Path(args.data_dir)
    image_extensions = {'.jpg', '.jpeg', '.png', '.webp', '.JPG', '.JPEG', '.PNG', '.WEBP'}
    all_image_files = sorted([
        f for f in image_dir.iterdir()
        if f.is_file() and f.suffix in image_extensions
    ])
    
    if not all_image_files:
        print(f"Error: {args.data_dir}에 이미지가 없습니다.")
        return

    # 데이터 분할 (80% 학습, 20% 검증)
    import random
    random.seed(42)
    random.shuffle(all_image_files)
    train_count = int(0.8 * len(all_image_files))
    train_files = all_image_files[:train_count]
    val_files = all_image_files[train_count:]
    
    # 학습 데이터셋 로드
    train_dataset = StoolDataset(
        image_dir=args.data_dir,
        labels_file=args.labels_file if Path(args.labels_file).exists() else None,
        is_training=True,
        apply_segmentation=not args.no_segmentation,  # 기본값: 세그멘테이션 적용
        segmentation_model_size=args.segmentation_model_size,
        segmentation_confidence=args.segmentation_confidence
    )
    train_dataset.image_files = train_files
    
    # 검증 데이터셋 로드 (별도 인스턴스로 생성하여 학습 데이터셋과의 상태 공유 방지)
    val_dataset = StoolDataset(
        image_dir=args.data_dir,
        labels_file=args.labels_file if Path(args.labels_file).exists() else None,
        is_training=False,
        apply_segmentation=not args.no_segmentation,
        segmentation_model_size=args.segmentation_model_size,
        segmentation_confidence=args.segmentation_confidence
    )
    val_dataset.image_files = val_files
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,  # Windows 안정성을 위해 0 유지하되, 캐싱으로 속도 향상
        pin_memory=True if device.type == 'cuda' else False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True if device.type == 'cuda' else False
    )
    
    print(f"학습 데이터: {len(train_dataset)}개")
    print(f"검증 데이터: {len(val_dataset)}개")
    
    # 모델 생성
    print("\n모델 로딩...")
    model = create_stool_classifier(
        num_classes=7,
        pretrained=True,  # ImageNet pretrained weights
        device=device
    )
    
    # 손실 함수 및 옵티마이저
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=1e-4
    )
    
    # 학습률 스케줄러
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=1e-6
    )
    
    # 체크포인트 디렉토리 생성
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    
    # 재개
    start_epoch = 0
    best_val_acc = 0.0
    
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch']
        best_val_acc = checkpoint.get('best_val_acc', 0.0)
        print(f"체크포인트에서 재개: Epoch {start_epoch}")
    
    # 학습 루프
    print(f"\n학습 시작 (총 {args.epochs} 에포크)")
    print("=" * 60)
    
    for epoch in range(start_epoch, args.epochs):
        print(f"\nEpoch {epoch + 1}/{args.epochs}")
        print("-" * 60)
        
        # 학습
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, device
        )
        
        # 검증
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        
        # 학습률 업데이트
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']
        
        # 결과 출력
        print(f"\nTrain Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
        print(f"Learning Rate: {current_lr:.6f}")
        
        # 최고 성능 모델 저장
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            checkpoint = {
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'train_loss': train_loss,
                'train_acc': train_acc,
                'val_loss': val_loss,
                'val_acc': val_acc,
                'best_val_acc': best_val_acc,
            }
            torch.save(checkpoint, output_dir / 'best_model.pth')
            print(f"✓ 최고 성능 모델 저장: {val_acc:.2f}%")
        
        # 주기적 체크포인트 저장
        if (epoch + 1) % 10 == 0:
            torch.save(checkpoint, output_dir / f'checkpoint_epoch_{epoch + 1}.pth')
    
    print("\n" + "=" * 60)
    print("학습 완료!")
    print(f"최고 검증 정확도: {best_val_acc:.2f}%")
    print(f"체크포인트 저장 위치: {output_dir}")


if __name__ == "__main__":
    main()
