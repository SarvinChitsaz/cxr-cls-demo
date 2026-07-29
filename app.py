import os
import cv2
import numpy as np
import torch
torch.set_num_threads(1)
import torch.nn as nn
import gradio as gr
from torchvision import models, transforms

DEVICE = torch.device("cpu")
CKPT_PATH = "xray_resnet18_small.ckpt"

# ---- Load checkpoint ----
checkpoint = torch.load(CKPT_PATH, map_location=DEVICE, weights_only=False)
CLASS_NAMES = checkpoint["class_names"]

model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))
state_dict = {
    k: (v.float() if v.is_floating_point() else v)
    for k, v in checkpoint["model_state_dict"].items()
}
model.load_state_dict(state_dict)
model.to(DEVICE)
model.eval()

# Freeze everything: we never train, and this keeps autograd bookkeeping minimal.
for p in model.parameters():
    p.requires_grad_(False)
# Only layer4 + fc need requires_grad so we can backprop just the last block for Grad-CAM.
for p in model.layer4.parameters():
    p.requires_grad_(True)
for p in model.fc.parameters():
    p.requires_grad_(True)

# ---- Preprocessing (must match training) ----
preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def forward_backbone(x):
    """conv1 through layer3 — run once with no autograd graph (cheap)."""
    x = model.conv1(x)
    x = model.bn1(x)
    x = model.relu(x)
    x = model.maxpool(x)
    x = model.layer1(x)
    x = model.layer2(x)
    x = model.layer3(x)
    return x


def predict(image):
    if image is None:
        return None, "Please upload a chest X-ray image."

    pil_img = image.convert("RGB")
    input_tensor = preprocess(pil_img).unsqueeze(0).to(DEVICE)

    # Stage 1: backbone (conv1..layer3) — no grad needed, this is most of the compute.
    with torch.no_grad():
        feat3 = forward_backbone(input_tensor)

    # Stage 2: only layer4 + avgpool + fc need gradients (for Grad-CAM), so
    # backward only has to traverse the last block instead of the full network.
    out4 = model.layer4(feat3)
    pooled = model.avgpool(out4)
    pooled = torch.flatten(pooled, 1)
    logits = model.fc(pooled)

    probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
    pred_idx = int(np.argmax(probs))

    loss = logits[0, pred_idx]
    grad_out4 = torch.autograd.grad(loss, out4, retain_graph=False)[0]

    activations = out4.detach().cpu().numpy()[0]
    gradients = grad_out4.detach().cpu().numpy()[0]
    weights = np.mean(gradients, axis=(1, 2))

    cam = np.zeros(activations.shape[1:], dtype=np.float32)
    for i, w in enumerate(weights):
        cam += w * activations[i]
    cam = np.maximum(cam, 0)
    cam -= cam.min()
    if cam.max() != 0:
        cam /= cam.max()
    cam = cv2.resize(cam, (224, 224))

    # Build overlay
    img_np = np.array(pil_img.resize((224, 224))).astype(np.float32) / 255.0
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    overlay = heatmap * 0.4 + img_np
    overlay = overlay / overlay.max()
    overlay_img = (overlay * 255).astype(np.uint8)

    confidences = {CLASS_NAMES[i]: float(probs[i]) for i in range(len(CLASS_NAMES))}
    return overlay_img, confidences


DESCRIPTION = """
# Chest X-ray Classifier (CXR-CLS)

ResNet18-based classifier distinguishing **COVID-19**, **Pneumonia**, and **Normal** chest X-rays,
with Grad-CAM interpretability. Achieves **98.7% test accuracy** and **99.94% ROC-AUC**.

Upload a chest X-ray image to see the model's prediction and the region it focused on.

*Research / educational demo only — not for clinical use.*

[GitHub Repository](https://github.com/SarvinChitsaz/CXR-CLS)
"""

with gr.Blocks(title="CXR-CLS Demo") as demo:
    gr.Markdown(DESCRIPTION)
    with gr.Row():
        with gr.Column():
            img_input = gr.Image(type="pil", label="Upload Chest X-ray")
            btn = gr.Button("Analyze", variant="primary")
        with gr.Column():
            img_output = gr.Image(label="Grad-CAM Visualization")
            label_output = gr.Label(label="Prediction Confidence", num_top_classes=3)

    btn.click(fn=predict, inputs=img_input, outputs=[img_output, label_output])

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    demo.launch(server_name="0.0.0.0", server_port=port)
