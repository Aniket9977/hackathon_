import torch
import torchvision
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
import numpy as np
from PIL import Image
import gradio as gr
import io

# Device setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Model setup
num_classes = 4  # Change to match your current desired classes
model = fasterrcnn_resnet50_fpn(weights=None)
in_features = model.roi_heads.box_predictor.cls_score.in_features
model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

# Load checkpoint safely
checkpoint = torch.load("fasterrcnn_epoch2.pth", map_location=device)
model_state = checkpoint.get("model_state", checkpoint)
model_state = {k: v for k, v in model_state.items() if not k.startswith("roi_heads.box_predictor")}
model.load_state_dict(model_state, strict=False)

model.to(device)
model.eval()

# Prediction function
def predict_image(image):
    try:
        # Ensure PIL Image
        if isinstance(image, np.ndarray):  # From Gradio camera/upload
            image = Image.fromarray(image).convert("RGB")
        elif isinstance(image, bytes):  # From Gradio file upload
            image = Image.open(io.BytesIO(image)).convert("RGB")

        transform = torchvision.transforms.ToTensor()
        img_tensor = transform(image).to(device)

        with torch.no_grad():
            prediction = model([img_tensor])

        labels = prediction[0]['labels'].cpu().numpy()
        scores = prediction[0]['scores'].cpu().numpy()
        boxes = prediction[0]['boxes'].cpu().numpy()

        results = []
        for lbl, score, box in zip(labels, scores, boxes):
            if score >= 0.5:
                results.append(f"Class: {lbl}, Score: {score:.2f}, Box: {box.tolist()}")

        return "\n".join(results) if results else "No objects detected."

    except Exception as e:
        return f"Error during prediction: {str(e)}"

# Gradio UI
iface = gr.Interface(
    fn=predict_image,
    inputs=gr.Image(type="numpy"),  # Ensures consistent input type
    outputs="text",
    title="Vehicle Detection"
)

if __name__ == "__main__":
    iface.launch()
