from fastapi import FastAPI, UploadFile, File
import io
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms
import torch.nn.functional as F

app = FastAPI()

# -----------------------------
# Model Initialization
# -----------------------------

# Recreate the model architecture (must be the same as during training)
model = models.resnet18(pretrained=False)  # pretrained=False since we load our own weights
num_features = model.fc.in_features
model.fc = nn.Linear(num_features, 2)

# Load the saved state dictionary
# Use map_location for CPU if you don't have a GPU available
model.load_state_dict(torch.load("cataract_model.pth", map_location=torch.device("cpu")))
model.eval()  # Set the model to evaluation mode

# -----------------------------
# Define Image Transform
# -----------------------------

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])


# -----------------------------
# Define the Prediction Endpoint
# -----------------------------

@app.get("/")
async def root():
    return {"message": "Hello World"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # Read the uploaded file as bytes and open it as an image
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")

    # Apply the same transformation as used during training
    image = transform(image)
    image = image.unsqueeze(0)  # Add a batch dimension

    # Move image and model to the appropriate device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    image = image.to(device)
    model.to(device)

    # Perform inference
    with torch.no_grad():
        outputs = model(image)
        probabilities = F.softmax(outputs, dim=1)
        _, predicted = torch.max(probabilities, 1)

    # Map the prediction index to a human-readable label
    result = "Normal" if predicted.item() == 1 else "Cataract"
    return {"prediction": result}

# -----------------------------
# Running the Server
# -----------------------------
# Run the server with: uvicorn main:app --reload
