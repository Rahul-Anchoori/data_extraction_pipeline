"""
Figure Classification Module

Classifies extracted fatigue figures using a CNN model (ResNet).
Categories:
- S-N curves
- ε-N (strain-life) curves
- da/dN-ΔK (crack growth) curves
- Microstructure images
- Specimen geometry
- Other

Reference: ResNet achieves F1 score of 90% for fatigue figure classification.
"""

import json
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional
from loguru import logger

try:
    import torch
    import torch.nn as nn
    from torchvision import models, transforms
    from PIL import Image
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


FIGURE_CLASSES = [
    "S-N_curve",
    "epsilon-N_curve",
    "da_dN-DeltaK_curve",
    "microstructure",
    "specimen_geometry",
    "other",
]


@dataclass
class ClassificationResult:
    """Result of figure classification."""
    figure_id: str
    image_path: str
    predicted_class: str
    confidence: float
    all_scores: dict


class FigureClassifier:
    """
    Classifies fatigue figures using a ResNet-based CNN model.
    
    Uses transfer learning from pre-trained ResNet.
    Falls back to rule-based classification (based on image properties)
    when PyTorch is not available.
    """

    def __init__(self, model_path: str = None, num_classes: int = 6):
        self.num_classes = num_classes
        self.model = None
        self.transform = None
        self.device = "cpu"
        self.is_loaded = False

        if HAS_TORCH:
            if torch.cuda.is_available():
                self.device = "cuda"

            self.transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                ),
            ])

            if model_path:
                self.load_model(model_path)
            else:
                self._initialize_model()

        logger.info(f"FigureClassifier initialized | device={self.device} | torch={HAS_TORCH}")

    def _initialize_model(self):
        """Initialize a pre-trained ResNet model for classification."""
        if not HAS_TORCH:
            return

        try:
            # Use ResNet-50 as the backbone (paper uses ResNet-66/custom)
            self.model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
            
            # Replace the final fully connected layer
            num_features = self.model.fc.in_features
            self.model.fc = nn.Sequential(
                nn.Dropout(0.3),
                nn.Linear(num_features, 256),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(256, self.num_classes),
            )

            self.model.to(self.device)
            self.model.eval()
            self.is_loaded = True
            logger.info("ResNet model initialized with default weights")

        except Exception as e:
            logger.error(f"Failed to initialize model: {e}")

    def load_model(self, model_path: str):
        """Load a fine-tuned model from checkpoint."""
        if not HAS_TORCH:
            logger.warning("PyTorch not available. Cannot load model.")
            return

        try:
            self._initialize_model()
            state_dict = torch.load(model_path, map_location=self.device)
            self.model.load_state_dict(state_dict)
            self.model.eval()
            self.is_loaded = True
            logger.info(f"Loaded fine-tuned model from {model_path}")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")

    def classify(self, image_path: str) -> ClassificationResult:
        """
        Classify a single figure image.
        
        Args:
            image_path: Path to the figure image.
            
        Returns:
            ClassificationResult with predicted class and confidence.
        """
        image_path = Path(image_path)
        if not image_path.exists():
            return ClassificationResult(
                figure_id=image_path.stem,
                image_path=str(image_path),
                predicted_class="error",
                confidence=0.0,
                all_scores={},
            )

        if self.is_loaded and self.model is not None:
            return self._classify_with_model(image_path)
        else:
            return self._classify_heuristic(image_path)

    def _classify_with_model(self, image_path: Path) -> ClassificationResult:
        """Classify using the trained CNN model."""
        try:
            img = Image.open(image_path).convert("RGB")
            img_tensor = self.transform(img).unsqueeze(0).to(self.device)

            with torch.no_grad():
                outputs = self.model(img_tensor)
                probs = torch.softmax(outputs, dim=-1)
                confidence, predicted_idx = torch.max(probs, dim=-1)

            predicted_class = FIGURE_CLASSES[predicted_idx.item()]
            all_scores = {
                FIGURE_CLASSES[i]: round(probs[0][i].item(), 4)
                for i in range(self.num_classes)
            }

            return ClassificationResult(
                figure_id=image_path.stem,
                image_path=str(image_path),
                predicted_class=predicted_class,
                confidence=round(confidence.item(), 4),
                all_scores=all_scores,
            )

        except Exception as e:
            logger.warning(f"Model classification failed for {image_path.name}: {e}")
            return self._classify_heuristic(image_path)

    def _classify_heuristic(self, image_path: Path) -> ClassificationResult:
        """
        Heuristic-based classification using image properties.
        
        Analyzes aspect ratio, color distribution, and content patterns
        to make a best-guess classification.
        """
        try:
            img = Image.open(image_path)
            width, height = img.size
            aspect_ratio = width / height if height > 0 else 1.0

            # Simple heuristics based on image properties
            scores = {cls: 0.1 for cls in FIGURE_CLASSES}

            # Plot-like images tend to have certain aspect ratios
            if 0.8 <= aspect_ratio <= 1.5:
                scores["S-N_curve"] += 0.3
                scores["epsilon-N_curve"] += 0.3
                scores["da_dN-DeltaK_curve"] += 0.3
            
            # Microstructure images are often square-ish
            if 0.9 <= aspect_ratio <= 1.1:
                scores["microstructure"] += 0.2
            
            # Specimen geometry images tend to be wider
            if aspect_ratio > 1.5:
                scores["specimen_geometry"] += 0.3

            # Check color distribution
            if img.mode == "RGB":
                import numpy as np
                pixels = np.array(img)
                mean_color = np.mean(pixels, axis=(0, 1))
                
                # Grayscale-ish images are more likely microstructure
                color_variance = np.var(mean_color)
                if color_variance < 100:
                    scores["microstructure"] += 0.2

            best_class = max(scores, key=scores.get)
            max_score = scores[best_class]
            total = sum(scores.values())
            confidence = max_score / total if total > 0 else 0.0

            return ClassificationResult(
                figure_id=image_path.stem,
                image_path=str(image_path),
                predicted_class=best_class,
                confidence=round(confidence, 4),
                all_scores={k: round(v / total, 4) for k, v in scores.items()},
            )

        except Exception as e:
            logger.warning(f"Heuristic classification failed: {e}")
            return ClassificationResult(
                figure_id=image_path.stem,
                image_path=str(image_path),
                predicted_class="other",
                confidence=0.0,
                all_scores={},
            )

    def classify_batch(self, image_paths: list) -> list:
        """
        Classify a batch of figure images.
        
        Args:
            image_paths: List of paths to figure images.
            
        Returns:
            List of ClassificationResult objects.
        """
        results = []
        for path in image_paths:
            result = self.classify(path)
            results.append(result)

        class_counts = {}
        for r in results:
            class_counts[r.predicted_class] = class_counts.get(r.predicted_class, 0) + 1
        logger.info(f"Figure classification results: {class_counts}")

        return results

    def save_results(self, results: list, output_path: str):
        """Save classification results to JSON."""
        data = [asdict(r) for r in results]
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        logger.info(f"Classification results saved to {output_path}")
