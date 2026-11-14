import numpy as np
import math
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
import torch.nn.functional as F
import copy
from tqdm import tqdm
import os
from diffusion import DiffusionModel, UNet, offset_cosine_diffusion_schedule

TEST_MODE = True
BATCH_SIZE = 4 if TEST_MODE else 8
EPOCHS = 1 if TEST_MODE else 20

MAX_TRAIN_BATCHES = 2 if TEST_MODE else None
MAX_VAL_BATCHES = 1 if TEST_MODE else None

LEARNING_RATE = 1e-4


device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

print(f"Using device: {device}")



transform = transforms.Compose([transforms.ToTensor()])

train_dataset = datasets.CIFAR10(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

train_subset, val_subset = random_split(train_dataset, [45000, 5000], generator=torch.Generator().manual_seed(42))

train_loader = DataLoader(
    train_subset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_subset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)




def train_diffusion(model, train_loader, val_loader, optimizer, loss_fn, epochs=50, device='cuda', checkpoint_dir='checkpoints'):
    # Create checkpoint directory
    os.makedirs(checkpoint_dir, exist_ok=True)

    model.to(device)
    best_val_loss = float('inf')

    for epoch in range(epochs):
        model.train()
        train_losses = []
        loader_with_progress = tqdm(train_loader, ncols=120, desc=f'Epoch {epoch+1}/{epochs} [Train]')
        for batch_idx, (images, _) in enumerate(loader_with_progress):
            images = images.to(device)
            loss = model.train_step(images, optimizer, loss_fn)
            train_losses.append(loss)
            loader_with_progress.set_postfix(loss=f'{loss:.4f}')

            if (MAX_TRAIN_BATCHES is not None and batch_idx + 1 >= MAX_TRAIN_BATCHES):
                break

        avg_train_loss = sum(train_losses) / len(train_losses)

        model.eval()
        os.makedirs("samples", exist_ok=True)

        generated_images = model.generate(num_images=4, diffusion_steps=4 if TEST_MODE else 20)
        torchvision.utils.save_image(
            generated_images.cpu(),
            f"samples/diffusion_epoch_{epoch + 1:03d}.png",
            nrow=2
        )

        val_losses = []
        for batch_idx, (images, _) in enumerate(tqdm(val_loader, desc=f"Epoch {epoch+1} [Val]")):
            images = images.to(device)
            loss = model.test_step(images, loss_fn)
            val_losses.append(loss)

            if (MAX_VAL_BATCHES is not None and batch_idx + 1 >= MAX_VAL_BATCHES):
                break

        avg_val_loss = sum(val_losses) / len(val_losses)

        # Save checkpoint every epoch
        checkpoint = {
            'epoch': epoch + 1,
            'model_state_dict': model.network.state_dict(),
            'ema_model_state_dict': model.ema_network.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'train_loss': avg_train_loss,
            'val_loss': avg_val_loss,
            'normalizer_mean': model.normalizer_mean,
            'normalizer_std': model.normalizer_std
        }

        # Save latest checkpoint
        checkpoint_path = os.path.join(checkpoint_dir, f'diffusion_epoch_{epoch+1:03d}.pth')
        torch.save(checkpoint, checkpoint_path)

        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_checkpoint_path = os.path.join(checkpoint_dir, 'diffusion_best.pth')
            torch.save(checkpoint, best_checkpoint_path)
            print(f"New best model saved at epoch {epoch+1} with val_loss: {avg_val_loss:.4f}")

        print(f"Epoch {epoch+1} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")
        print(f"Checkpoint saved: {checkpoint_path}")

def load_checkpoint(model, optimizer, checkpoint_path, device='cuda'):
    """
    Load a saved checkpoint and restore model, EMA, and optimizer states
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)

    model.network.load_state_dict(checkpoint['model_state_dict'])
    model.ema_network.load_state_dict(checkpoint['ema_model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    # Restore normalizer settings
    model.normalizer_mean = checkpoint['normalizer_mean']
    model.normalizer_std = checkpoint['normalizer_std']

    print(f"Loaded checkpoint from epoch {checkpoint['epoch']}")
    print(f"Train Loss: {checkpoint['train_loss']:.4f}, Val Loss: {checkpoint['val_loss']:.4f}")

    return checkpoint['epoch']



NOISE_EMBEDDING_SIZE = 64
NUM_CHANNELS = 3
IMAGE_SIZE = 32
unet = UNet(image_size=32, num_channels=3, embedding_dim=32)
diffusion_model = DiffusionModel(unet, offset_cosine_diffusion_schedule, 0.99).to(device)
diffusion_model.set_normalizer(mean=0.5, std=0.5)

optimizer = torch.optim.AdamW(diffusion_model.network.parameters(), lr=1e-4, weight_decay=1e-4)
loss_fn = nn.MSELoss()

train_diffusion(
    model=diffusion_model, 
    train_loader=train_loader, 
    val_loader=val_loader, 
    optimizer=optimizer, 
    loss_fn=loss_fn, 
    epochs=EPOCHS,
    device=device
)