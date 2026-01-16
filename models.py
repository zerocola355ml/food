"""
PyTorch model definitions for stool analysis.
"""
import torch
import torch.nn as nn
from typing import Tuple
import torchvision.models as models


class StoolClassifier(nn.Module):
    """
    Bristol Stool Scale classifier using EfficientNet-V2-S as backbone.
    
    This model classifies stool images into 7 Bristol Stool Scale types (1-7).
    The architecture uses EfficientNet-V2-S as a feature extractor and adds
    a classification head for 7-class classification.
    """
    
    def __init__(
        self,
        num_classes: int = 7,
        pretrained: bool = True,
        dropout_rate: float = 0.2
    ):
        """
        Initialize the StoolClassifier model.
        
        Args:
            num_classes: Number of output classes (default: 7 for Bristol Stool Scale)
            pretrained: Whether to use pretrained weights (default: True)
            dropout_rate: Dropout rate for the classification head (default: 0.2)
        """
        super(StoolClassifier, self).__init__()
        
        # Load EfficientNet-V2-S backbone from torchvision with ImageNet pretrained weights
        efficientnet = models.efficientnet_v2_s(weights='IMAGENET1K_V1' if pretrained else None)
        
        # Extract features only (remove classifier)
        self.backbone = nn.Sequential(*list(efficientnet.features.children()))
        
        # Get the number of features from the backbone
        with torch.no_grad():
            # Create a dummy input to get feature dimensions
            dummy_input = torch.zeros(1, 3, 224, 224)
            features = self.backbone(dummy_input)
            # Features shape: (B, C, H, W)
            num_features = features.shape[1]
            
            # Global average pooling
            self.global_pool = nn.AdaptiveAvgPool2d(1)
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(num_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(512, num_classes)
        )
        
        # Color analysis head (placeholder for future implementation)
        # This will be used for color anomaly detection
        self.color_head = None  # Will be initialized when color analysis is implemented
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the model.
        
        Args:
            x: Input tensor of shape (batch_size, 3, 224, 224)
            
        Returns:
            Logits tensor of shape (batch_size, 7) for Bristol Stool Scale classification
        """
        # Extract features using backbone
        features = self.backbone(x)  # Shape: (B, C, H, W)
        
        # Global average pooling
        features = self.global_pool(features)  # Shape: (B, C, 1, 1)
        
        # Flatten
        features = features.view(features.size(0), -1)  # Shape: (B, C)
        
        # Classification
        logits = self.classifier(features)
        
        return logits
    
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """
        Predict class probabilities for Bristol Stool Scale classification.
        
        Args:
            x: Input tensor of shape (batch_size, 3, 224, 224)
            
        Returns:
            Probability tensor of shape (batch_size, 7) with probabilities for each class
        """
        self.eval()
        with torch.no_grad():
            logits = self.forward(x)
            probabilities = torch.softmax(logits, dim=1)
        return probabilities
    
    def predict_bristol_type(
        self,
        x: torch.Tensor,
        return_proba: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
        """
        Predict Bristol Stool Scale type (1-7) from input image.
        
        Args:
            x: Input tensor of shape (batch_size, 3, 224, 224)
            return_proba: If True, also return probability distribution
            
        Returns:
            If return_proba=False: Predicted class indices (1-7) as tensor
            If return_proba=True: Tuple of (predicted_classes, probabilities)
        """
        probabilities = self.predict_proba(x)
        predicted_classes = torch.argmax(probabilities, dim=1) + 1  # Convert to 1-7 range
        
        if return_proba:
            return predicted_classes, probabilities
        return predicted_classes
    
    def analyze_color(self, x: torch.Tensor) -> torch.Tensor:
        """
        Analyze stool color for anomaly detection.
        
        This is a placeholder method for future color analysis implementation.
        Currently returns a placeholder tensor.
        
        Args:
            x: Input tensor of shape (batch_size, 3, 224, 224)
            
        Returns:
            Color analysis results (placeholder - to be implemented)
            
        Note:
            This method will be implemented in the future to detect:
            - Normal brown
            - Red (possible blood)
            - Black (possible upper GI bleeding)
            - Green (possible rapid transit)
            - Yellow (possible fat malabsorption)
        """
        # TODO: Implement color analysis logic
        # This could use a separate color analysis head or a different approach
        # For now, return a placeholder
        batch_size = x.shape[0]
        # Placeholder: return a tensor indicating "Normal Brown" for all samples
        # Format: [normal_brown_prob, red_prob, black_prob, green_prob, yellow_prob]
        placeholder = torch.zeros(batch_size, 5)
        placeholder[:, 0] = 1.0  # All "Normal Brown"
        return placeholder


def create_stool_classifier(
    num_classes: int = 7,
    pretrained: bool = True,
    checkpoint_path: str | None = None,
    device: str | None = None
) -> StoolClassifier:
    """
    Factory function to create and optionally load a StoolClassifier model.
    
    Args:
        num_classes: Number of output classes (default: 7)
        pretrained: Whether to use pretrained backbone weights (default: True)
        checkpoint_path: Path to model checkpoint to load (optional)
        device: Device to load model on ('cuda', 'cpu', or None for auto)
        
    Returns:
        StoolClassifier model instance
    """
    # Determine device
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Create model
    model = StoolClassifier(
        num_classes=num_classes,
        pretrained=pretrained
    )
    
    # Load checkpoint if provided
    if checkpoint_path is not None:
        checkpoint = torch.load(checkpoint_path, map_location=device)
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        elif isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
            model.load_state_dict(checkpoint['state_dict'])
        else:
            model.load_state_dict(checkpoint)
        print(f"Loaded model checkpoint from {checkpoint_path}")
    
    # Move to device
    model = model.to(device)
    model.eval()
    
    return model
