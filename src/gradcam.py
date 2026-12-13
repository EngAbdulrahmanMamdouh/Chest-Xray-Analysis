
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt


def generate_gradcam(model, input_tensor, target_class, device):
    model.eval()

    activations = {}
    gradients = {}

    target_layer = model.features.denseblock4

    def forward_hook(module, inputs, output):
        activations["value"] = output

    def backward_hook(module, grad_input, grad_output):
        gradients["value"] = grad_output[0]

    forward_handle = target_layer.register_forward_hook(
        forward_hook
    )

    backward_handle = target_layer.register_full_backward_hook(
        backward_hook
    )

    try:
        model.zero_grad()

        input_tensor = input_tensor.clone().detach().to(device)
        input_tensor.requires_grad_(True)

        logits = model(input_tensor)

        target_score = logits[0, target_class]
        target_score.backward()

        feature_maps = activations["value"]
        grads = gradients["value"]

        weights = torch.mean(
            grads,
            dim=(2, 3),
            keepdim=True
        )

        cam = torch.sum(
            weights * feature_maps,
            dim=1
        )

        cam = F.relu(cam)

        cam = F.interpolate(
            cam.unsqueeze(1),
            size=(224, 224),
            mode="bilinear",
            align_corners=False
        )

        cam = cam.squeeze().detach().cpu().numpy()

        cam_min = cam.min()
        cam_max = cam.max()

        if cam_max > cam_min:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        return cam

    finally:
        forward_handle.remove()
        backward_handle.remove()


def plot_gradcam(image, heatmap, alpha=0.4):
    image = image.convert("RGB").resize((224, 224))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].imshow(image)
    axes[0].set_title("Original X-ray")
    axes[0].axis("off")

    axes[1].imshow(image)
    axes[1].imshow(
        heatmap,
        cmap="jet",
        alpha=alpha
    )
    axes[1].set_title("Grad-CAM")
    axes[1].axis("off")

    plt.tight_layout()

    return fig
