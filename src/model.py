
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image


CLASS_NAMES = [
    "Atelectasis",
    "Effusion",
    "Pneumothorax",
    "Cardiomegaly",
    "Pneumonia"
]

# Optimized thresholds obtained from validation data
OPTIMAL_THRESHOLDS = [
    0.68,
    0.70,
    0.79,
    0.78,
    0.89
]


def get_device():
    return torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )


def build_model():
    model = models.densenet121(weights=None)

    model.classifier = nn.Linear(
        model.classifier.in_features,
        len(CLASS_NAMES)
    )

    return model


def load_model(checkpoint_path):
    device = get_device()

    model = build_model()

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(device)
    model.eval()

    return model, device


def get_transform():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])


def preprocess_image(image):
    if image.mode != "RGB":
        image = image.convert("RGB")

    transform = get_transform()

    return transform(image).unsqueeze(0)


def predict_image(model, image, device):
    input_tensor = preprocess_image(image).to(device)

    with torch.no_grad():
        logits = model(input_tensor)
        probabilities = torch.sigmoid(logits)

    scores = probabilities.squeeze(0).cpu().numpy()

    results = []

    for name, score, threshold in zip(
        CLASS_NAMES,
        scores,
        OPTIMAL_THRESHOLDS
    ):
        results.append({
            "Disease": name,
            "Prediction Score": float(score),
            "Threshold": threshold,
            "Prediction Status": (
                "Positive" if score >= threshold else "Negative"
            )
        })

    return results, input_tensor
