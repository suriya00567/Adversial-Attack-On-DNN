
import torch
import torchvision.transforms as transforms
from PIL import Image
import gradio as gr

from model import load_model
from attack import fgsm_attack

# Load model
model, device = load_model()

# Preprocessing for ResNet
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
])

# Load ImageNet labels
with open("imagenet_labels.txt") as f:
    idx2label = [line.strip() for line in f.readlines()]

def predict_and_attack(img, epsilon):
    # Convert to tensor
    image = transform(img).unsqueeze(0).to(device)
    image.requires_grad = True

    # Forward pass
    output = model(image)
    init_pred = output.max(1, keepdim=True)[1]

    # Calculate loss & gradients
    loss = torch.nn.functional.nll_loss(torch.nn.functional.log_softmax(output, dim=1), init_pred.view(-1))
    model.zero_grad()
    loss.backward()

    # FGSM attack
    data_grad = image.grad.data
    perturbed_image = fgsm_attack(image, epsilon, data_grad)

    # Predict again on perturbed image
    output_adv = model(perturbed_image)
    final_pred = output_adv.max(1, keepdim=True)[1]

    # Map to human-readable labels
    return {
        "Original Prediction": idx2label[init_pred.item()],
        "Adversarial Prediction": idx2label[final_pred.item()]
    }

# Gradio Interface
demo = gr.Interface(
    fn=predict_and_attack,
    inputs=[gr.Image(type="pil"), gr.Slider(0, 0.1, value=0.02, label="Epsilon")],
    outputs="label",
    title="Adversarial Attack on DNN (FGSM)",
    description="Upload an image and see how a small perturbation fools ResNet18."
)

demo.launch(share=True)

