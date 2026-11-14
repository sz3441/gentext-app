from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from threading import Lock

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field
from torchvision.transforms.functional import to_pil_image
from torchvision.utils import make_grid

from energy import EnergyModel, generate_samples
from diffusion import DiffusionModel,UNet,offset_cosine_diffusion_schedule



BASE_DIR = Path(__file__).resolve().parent
CHECKPOINT_DIR = BASE_DIR / "checkpoints"

device = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cpu"
)

INFERENCE_LOCK = Lock()
print(f"Using device: {device}")





class EnergyRequest(BaseModel):
    num_images: int=Field(default=2, ge=1, le=4)
    steps: int=Field(default=30, ge=1, le=200)
    step_size: float=Field(default=10.0, gt=0, le=50)
    noise_std: float=Field(default=0.005, ge=0, le=1)

class DiffusionRequest(BaseModel):
    num_images: int=Field(default=2, ge=1, le=4)
    steps: int=Field(default=30, ge=1, le=100)




def load_energy_model():
    checkpoint_path = (CHECKPOINT_DIR / "energy_cifar10.pth")
    if not checkpoint_path.is_file():
        return None, "Energy checkpoint not found"

    try:
        model = EnergyModel()
        weights = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True
        )

        model.load_state_dict(weights)
        model = model.to(device)
        model.eval()

        print("Energy Model Loaded successfully")

        return model, None


    except Exception as e:
        return None, str(e)



def load_diffusion_model():
    checkpoint_path = (CHECKPOINT_DIR / "diffusion_best.pth")

    if not checkpoint_path.is_file():
        candidates = sorted(CHECKPOINT_DIR.glob("diffusion_epoch_*.pth"))

        if not candidates:
            return None, "Diffusion checkpoint not found"

        checkpoint_path = candidates[-1]

    try:
        unet = UNet(
            image_size=32,
            num_channels=3,
            embedding_dim=32
        )

        model = DiffusionModel(
            model=unet,
            schedule_fn=offset_cosine_diffusion_schedule,
            ema_decay=0.99
        )

        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model.network.load_state_dict(checkpoint["model_state_dict"])
        model.ema_network.load_state_dict(checkpoint["ema_model_state_dict"])

        model.set_normalizer(checkpoint.get("normalizer_mean", 0.5), checkpoint.get("normalizer_std", 0.5))

        model = model.to(device)
        model.eval()

        print("Diffusion Model loaded successfully")
        return model, None

    except Exception as e:
        return None, str(e)




@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.energy_model, app.state.energy_error = (load_energy_model())
    app.state.diffusion_model, app.state.diffusion_error = (load_diffusion_model())

    yield


app = FastAPI(
    title="CIFAR-10 Generative AI API",
    description="Energy-Based and Diffusion Models",
    version="1.0",
    lifespan=lifespan
)



def png_response(images):
    images=images.detach().float().cpu()
    images=images.clamp(0, 1)

    grid=make_grid(images, nrow=min(4, images.shape[0]))

    output = BytesIO()

    to_pil_image(grid).save(output, format = "PNG")

    return Response(
        content = output.getvalue(),
        media_type="image/png"
    )



@app.get("/")
def home():
    return {
        "message": "CIFAR-10 Generative Models API",
        "device": str(device),
        "energy_ready": (app.state.energy_model is not None),
        "diffusion_ready": (app.state.diffusion_model is not None),
        "energy_issue": app.state.energy_error,
        "diffusion_issue": app.state.diffusion_error,
    }

@app.post(
    "/generate/energy",
    responses={200: {"content": {"image/png": {}}}}
)
def generate_energy(request: EnergyRequest):
    model=app.state.energy_model

    if model is None:
        raise HTTPException(status_code=503, detail=app.state.energy_error)
    with INFERENCE_LOCK:
        initial_images = torch.rand((request.num_images, 3, 32, 32), device=device) * 2 - 1
        generated_images = generate_samples(
            nn_energy_model=model,
            inp_imgs=initial_images,
            steps=request.steps,
            step_size=request.step_size,
            noise_std=request.noise_std
        )


    generated_images = (
        generated_images + 1
    ) / 2

    return png_response(generated_images)


@app.post(
    "/generate/diffusion",
    responses={200: {"content": {"image/png": {}}}}
)
def generate_diffusion(request: DiffusionRequest):
    model=app.state.diffusion_model

    if model is None:
        raise HTTPException(status_code = 503, detail=app.state.diffusion_error)

    with INFERENCE_LOCK:
        generated_images=model.generate(num_images=request.num_images, diffusion_steps=request.steps)


    return png_response(generated_images)