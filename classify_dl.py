import os
import torch
import torch.nn as nn
from torchvision.models import resnet34
from flowers_data import to_tensor, CLASS_NAMES

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = resnet34(weights=None)
model.fc = nn.Sequential(
    nn.Dropout(0.3),
    nn.Linear(model.fc.in_features, 102)
)

weights_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "best_resnet.pth")
model.load_state_dict(torch.load(weights_path, map_location=device))
model = model.to(device)
model.eval()


def classify_dl(image):
    x = to_tensor(image)
    if x.ndim == 3:
        x = x.unsqueeze(0)
    x = x.to(device)

    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1).squeeze(0)

    class_id = int(probs.argmax().item())

    return {
        "class_id": class_id,
        "label": CLASS_NAMES[class_id],
        "confidence": float(probs[class_id].item()),
        "probs": probs.cpu().tolist()
    }
