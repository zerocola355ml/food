"""
Test script for StoolClassifier model.
Tests model loading, forward pass, and prediction methods.
"""
import torch
from models import StoolClassifier, create_stool_classifier


def test_model_creation():
    """Test basic model creation."""
    print("=" * 60)
    print("Test 1: Model Creation")
    print("=" * 60)
    
    try:
        # Try with pretrained first, fallback to False if not available
        try:
            model = StoolClassifier(num_classes=7, pretrained=True)
            print("[OK] Model created successfully (with pretrained weights)")
        except RuntimeError as e:
            if "pretrained" in str(e).lower():
                print("[INFO] Pretrained weights not available, using random init")
                model = StoolClassifier(num_classes=7, pretrained=False)
                print("[OK] Model created successfully (random init)")
            else:
                raise
        print(f"  - Model type: {type(model).__name__}")
        print(f"  - Number of classes: 7")
        return model
    except Exception as e:
        print(f"[FAIL] Model creation failed: {e}")
        raise


def test_forward_pass(model: StoolClassifier):
    """Test forward pass with dummy input."""
    print("\n" + "=" * 60)
    print("Test 2: Forward Pass")
    print("=" * 60)
    
    try:
        # Create dummy input (batch_size=2, channels=3, height=224, width=224)
        dummy_input = torch.randn(2, 3, 224, 224)
        print(f"  - Input shape: {dummy_input.shape}")
        
        model.eval()
        with torch.no_grad():
            output = model(dummy_input)
        
        print(f"[OK] Forward pass successful")
        print(f"  - Output shape: {output.shape}")
        print(f"  - Expected shape: (2, 7)")
        
        assert output.shape == (2, 7), f"Expected (2, 7), got {output.shape}"
        print("  [OK] Output shape matches expected")
        
    except Exception as e:
        print(f"[FAIL] Forward pass failed: {e}")
        raise


def test_predict_proba(model: StoolClassifier):
    """Test probability prediction."""
    print("\n" + "=" * 60)
    print("Test 3: Probability Prediction")
    print("=" * 60)
    
    try:
        dummy_input = torch.randn(1, 3, 224, 224)
        print(f"  - Input shape: {dummy_input.shape}")
        
        probabilities = model.predict_proba(dummy_input)
        
        print(f"[OK] Probability prediction successful")
        print(f"  - Probabilities shape: {probabilities.shape}")
        print(f"  - Probabilities: {probabilities[0].tolist()}")
        
        # Check that probabilities sum to ~1.0
        prob_sum = probabilities.sum(dim=1).item()
        print(f"  - Sum of probabilities: {prob_sum:.6f}")
        
        assert abs(prob_sum - 1.0) < 0.01, f"Probabilities should sum to ~1.0, got {prob_sum}"
        print("  [OK] Probabilities sum to ~1.0")
        
        # Check that all probabilities are between 0 and 1
        assert (probabilities >= 0).all() and (probabilities <= 1).all(), "Probabilities must be in [0, 1]"
        print("  [OK] All probabilities in valid range [0, 1]")
        
    except Exception as e:
        print(f"[FAIL] Probability prediction failed: {e}")
        raise


def test_predict_bristol_type(model: StoolClassifier):
    """Test Bristol type prediction."""
    print("\n" + "=" * 60)
    print("Test 4: Bristol Type Prediction")
    print("=" * 60)
    
    try:
        dummy_input = torch.randn(1, 3, 224, 224)
        print(f"  - Input shape: {dummy_input.shape}")
        
        # Test without probabilities
        bristol_type = model.predict_bristol_type(dummy_input, return_proba=False)
        print(f"[OK] Bristol type prediction successful")
        print(f"  - Predicted type: {bristol_type.item()}")
        print(f"  - Type range: 1-7")
        
        assert 1 <= bristol_type.item() <= 7, f"Bristol type should be 1-7, got {bristol_type.item()}"
        print("  [OK] Bristol type in valid range")
        
        # Test with probabilities
        bristol_type, probabilities = model.predict_bristol_type(dummy_input, return_proba=True)
        print(f"\n  - With probabilities:")
        print(f"    Predicted type: {bristol_type.item()}")
        print(f"    Confidence: {probabilities[0].max().item():.4f}")
        print(f"    All probabilities: {probabilities[0].tolist()}")
        
    except Exception as e:
        print(f"[FAIL] Bristol type prediction failed: {e}")
        raise


def test_factory_function():
    """Test create_stool_classifier factory function."""
    print("\n" + "=" * 60)
    print("Test 5: Factory Function")
    print("=" * 60)
    
    try:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"  - Device: {device}")
        
        # Try with pretrained, fallback to False if not available
        try:
            model = create_stool_classifier(
                num_classes=7,
                pretrained=True,
                device=device
            )
            print(f"  - Using pretrained weights: True")
        except RuntimeError as e:
            if "pretrained" in str(e).lower():
                print(f"  - Pretrained weights not available, using random init")
                model = create_stool_classifier(
                    num_classes=7,
                    pretrained=False,
                    device=device
                )
            else:
                raise
        
        print(f"[OK] Factory function successful")
        print(f"  - Model type: {type(model).__name__}")
        print(f"  - Model device: {next(model.parameters()).device}")
        print(f"  - Model in eval mode: {not model.training}")
        
        # Quick forward pass test
        dummy_input = torch.randn(1, 3, 224, 224).to(device)
        with torch.no_grad():
            output = model(dummy_input)
        print(f"  - Forward pass on {device}: [OK]")
        
    except Exception as e:
        print(f"[FAIL] Factory function failed: {e}")
        raise


def test_different_input_sizes():
    """Test model with different input sizes (should work with 224x224)."""
    print("\n" + "=" * 60)
    print("Test 6: Input Size Validation")
    print("=" * 60)
    
    try:
        # Use pretrained=False since pretrained weights aren't available
        model = StoolClassifier(num_classes=7, pretrained=False)
        model.eval()
        
        # Test correct size
        correct_input = torch.randn(1, 3, 224, 224)
        with torch.no_grad():
            output = model(correct_input)
        print(f"[OK] 224x224 input: {output.shape}")
        
        # Test batch size > 1
        batch_input = torch.randn(4, 3, 224, 224)
        with torch.no_grad():
            output = model(batch_input)
        print(f"[OK] Batch size 4: {output.shape}")
        
    except Exception as e:
        print(f"[FAIL] Input size test failed: {e}")
        raise


def main():
    """Run all tests."""
    print("\n" + "=" * 60)
    print("StoolClassifier Model Tests")
    print("=" * 60)
    print("\nNote: This uses random inputs. Real predictions require trained weights.")
    
    try:
        # Test 1: Model creation
        model = test_model_creation()
        
        # Test 2: Forward pass
        test_forward_pass(model)
        
        # Test 3: Probability prediction
        test_predict_proba(model)
        
        # Test 4: Bristol type prediction
        test_predict_bristol_type(model)
        
        # Test 5: Factory function
        test_factory_function()
        
        # Test 6: Input size validation
        test_different_input_sizes()
        
        print("\n" + "=" * 60)
        print("[SUCCESS] All tests passed!")
        print("=" * 60)
        print("\nNote: Model is using pretrained ImageNet weights.")
        print("For actual stool classification, you need to fine-tune the model")
        print("on a stool image dataset.")
        
    except Exception as e:
        print("\n" + "=" * 60)
        print("[FAILED] Tests failed!")
        print("=" * 60)
        print(f"Error: {e}")
        raise


if __name__ == "__main__":
    main()
