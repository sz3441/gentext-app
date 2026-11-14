import numpy as np
import math
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import torch.nn.functional as F
import copy




def linear_diffusion_schedule(diffusion_times, min_rate=1e-4, max_rate=0.02, num_steps=1000):
    t = diffusion_times.clamp(0.0, 1.0)
    betas = torch.linspace(min_rate, max_rate, num_steps, device=t.device, dtype=t.dtype)
    alphas = 1.0 - betas
    alpha_bars = torch.cumprod(alphas, dim=0)
    indices = (t * (num_steps - 1)).long()
    selected = alpha_bars[indices]

    signal_rates = selected.sqrt()
    noise_rates = (1.0 - selected).clamp_min(0.0).sqrt()
    return noise_rates, signal_rates


def cosine_diffusion_schedule(diffusion_times):
    # diffusion_times: Tensor of shape [T] or [B] with values in [0, 1]
    t = diffusion_times.clamp(0.0, 1.0)
    signal_rates = torch.cos(t * math.pi / 2).clamp_min(1e-4)
    noise_rates = torch.sin(t * math.pi / 2)
    return noise_rates, signal_rates



def offset_cosine_diffusion_schedule(diffusion_times, min_signal_rate=0.02, max_signal_rate=0.95):
    t = diffusion_times.clamp(0.0, 1.0)

    start_angle = torch.acos(t.new_tensor(max_signal_rate))
    end_angle = torch.acos(t.new_tensor(min_signal_rate))

    # Linearly interpolate angles
    diffusion_angles = start_angle + t * (end_angle - start_angle)

    # Compute signal and noise rates
    signal_rates = torch.cos(diffusion_angles)
    noise_rates = torch.sin(diffusion_angles)

    return noise_rates, signal_rates





class SinusoidalEmbedding(nn.Module):
    def __init__(self, num_frequencies=16):
        super().__init__()
        frequencies = torch.exp(torch.linspace(math.log(1.0), math.log(1000.0), num_frequencies))
        self.register_buffer("angular_speeds", 2.0 * math.pi * frequencies.view(1, 1, 1, -1))

    def forward(self, x):
        angles = self.angular_speeds * x
        sin_part = torch.sin(angles)
        cos_part = torch.cos(angles)
        return torch.cat([sin_part, cos_part], dim=-1)         


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.proj = (nn.Conv2d(in_channels, out_channels, kernel_size=1) if in_channels != out_channels else nn.Identity())
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)

    def forward(self, x):
        residual = self.proj(x)
        # x = self.norm(x)
        x = F.silu(self.conv1(x))
        x = self.conv2(x)
        return x + residual


class DownBlock(nn.Module):
    def __init__(self, width, block_depth, in_channels):
        super().__init__()
        self.blocks = nn.ModuleList()
        for i in range(block_depth):
            self.blocks.append(ResidualBlock(in_channels, width))
            in_channels = width
        self.pool = nn.AvgPool2d(kernel_size=2)

    def forward(self, x, skips):
        for block in self.blocks:
            x = block(x)
            skips.append(x)
        return self.pool(x)


class UpBlock(nn.Module):
    def __init__(self, width, block_depth, in_channels):
        super().__init__()
        self.blocks = nn.ModuleList()
        for _ in range(block_depth):
            self.blocks.append(ResidualBlock(in_channels + width, width))
            in_channels = width

    def forward(self, x, skips):
        x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        for block in self.blocks:
            skip = skips.pop()
            x = torch.cat([x, skip], dim=1)
            x = block(x)
        return x




class UNet(nn.Module):
    def __init__(self, image_size=32, num_channels=3, embedding_dim=32):
        super().__init__()

        if embedding_dim % 2 != 0:
            raise ValueError("embedding_dim must be even")

        self.image_size = image_size
        self.num_channels = num_channels

        self.initial = nn.Conv2d(num_channels, 32, kernel_size=1)
        self.embedding = SinusoidalEmbedding(num_frequencies=embedding_dim // 2)

        self.down1 = DownBlock(32, block_depth=2, in_channels=32 + embedding_dim)
        self.down2 = DownBlock(64, block_depth=2, in_channels=32)
        self.down3 = DownBlock(96, block_depth=2, in_channels=64)

        self.mid1 = ResidualBlock(96, 128)
        self.mid2 = ResidualBlock(128, 128)

        self.up1 = UpBlock(96, block_depth=2, in_channels=128)
        self.up2 = UpBlock(64, block_depth=2, in_channels=96)
        self.up3 = UpBlock(32, block_depth=2, in_channels=64)

        self.final = nn.Conv2d(32, num_channels, kernel_size=1)

        nn.init.zeros_(self.final.weight)
        nn.init.zeros_(self.final.bias)

    def forward(self, noisy_images, noise_variances):
        skips = []
        x = self.initial(noisy_images)

        noise_emb = self.embedding(noise_variances)
        noise_emb = noise_emb.permute(0, 3, 1, 2)
        noise_emb = F.interpolate(noise_emb, size=noisy_images.shape[-2:], mode="nearest")

        x = torch.cat([x, noise_emb], dim=1)

        x = self.down1(x, skips)
        x = self.down2(x, skips)
        x = self.down3(x, skips)

        x = self.mid1(x)
        x = self.mid2(x)

        x = self.up1(x, skips)
        x = self.up2(x, skips)
        x = self.up3(x, skips)

        return self.final(x)



class DiffusionModel(nn.Module):
    def __init__(self, model, schedule_fn=offset_cosine_diffusion_schedule, ema_decay=0.8):
        super().__init__()
        self.network = model
        self.ema_network = copy.deepcopy(model)
        self.ema_network.requires_grad_(False)
        self.ema_network.eval()
        self.ema_decay = ema_decay
        self.schedule_fn = schedule_fn
        self.normalizer_mean = 0.5
        self.normalizer_std = 0.5


    def set_normalizer(self, mean, std):
        self.normalizer_mean = mean
        self.normalizer_std = std

    def denormalize(self, x):
        x = (x * self.normalizer_std + self.normalizer_mean)
        return x.clamp(0.0, 1.0)

    def denoise(self, noisy_images, noise_rates, signal_rates, training):
        # Use EMA network for inference, main network for training
        if training:
            network = self.network
            network.train()
        else:
            network = self.ema_network
            network.eval()

        pred_noises = network(noisy_images, noise_rates ** 2)
        pred_images = (noisy_images - noise_rates * pred_noises) / signal_rates.clamp_min(1e-5)
        return pred_noises, pred_images

    @torch.no_grad()
    def reverse_diffusion(self, initial_noise, diffusion_steps):
        if diffusion_steps <= 0:
            raise ValueError("diffusion_steps must be positive")
        current_images = initial_noise
        step_size = 1.0 / diffusion_steps
        for step in range(diffusion_steps):
            t = torch.full((initial_noise.shape[0], 1, 1, 1), 1.0 - step * step_size, device=initial_noise.device)
            noise_rates, signal_rates = self.schedule_fn(t)
            pred_noises, pred_images = self.denoise(current_images, noise_rates, signal_rates, training=False)

            next_diffusion_times = (t - step_size).clamp_min(0.0)
            next_noise_rates, next_signal_rates = self.schedule_fn(next_diffusion_times)
            current_images = next_signal_rates * pred_images + next_noise_rates * pred_noises
        return pred_images

    @torch.no_grad()
    def generate(self, num_images, diffusion_steps=20, image_size=None, initial_noise=None):
        if image_size is None:
            image_size = self.network.image_size

        if image_size != self.network.image_size:
            raise ValueError("image_size must match UNet image_size")

        device = next(self.network.parameters()).device

        if initial_noise is None:
            initial_noise = torch.randn(
                (
                num_images,
                self.network.num_channels,
                image_size,
                image_size
                ),
                device=device
            )
        else:
            initial_noise = initial_noise.to(device)

        generated_images = self.reverse_diffusion(initial_noise, diffusion_steps)
        return self.denormalize(generated_images)

    def train_step(self, images, optimizer, loss_fn):
        device = next(self.network.parameters()).device
        images = images.to(device)
        images = (images - self.normalizer_mean) / self.normalizer_std
        noises = torch.randn_like(images)

        diffusion_times = torch.rand((images.size(0), 1, 1, 1), device=device)
        noise_rates, signal_rates = self.schedule_fn(diffusion_times)
        noisy_images = signal_rates * images + noise_rates * noises

        pred_noises, _ = self.denoise(noisy_images, noise_rates, signal_rates, training=True)
        loss = loss_fn(pred_noises, noises)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        
# Update EMA network after optimizer step
        with torch.no_grad():
            for ema_param, param in zip(self.ema_network.parameters(), self.network.parameters()):
                ema_param.lerp_(param, 1.0 - self.ema_decay)

            for ema_buffer, buffer in zip(self.ema_network.buffers(), self.network.buffers()):
                ema_buffer.copy_(buffer)
        return loss.item()

    @torch.no_grad()
    def test_step(self, images, loss_fn):
        device = next(self.network.parameters()).device
        images = images.to(device)
        images = (images - self.normalizer_mean) / self.normalizer_std
        noises = torch.randn_like(images)

        diffusion_times = torch.rand((images.size(0), 1, 1, 1), device=device)
        noise_rates, signal_rates = self.schedule_fn(diffusion_times)
        noisy_images = signal_rates * images + noise_rates * noises

        pred_noises, _ = self.denoise(noisy_images, noise_rates, signal_rates, training=False)
        loss = loss_fn(pred_noises, noises)

        return loss.item()

    def plot_images(self, epoch=None, logs=None, num_rows=3, num_cols=6):
        # plot random generated images for visual evaluation of generation quality
        generated_images = self.generate(
            num_images=num_rows * num_cols,
            diffusion_steps=20,
        ).cpu()

        grid = torchvision.utils.make_grid(generated_images, nrow=num_cols)
        fig, ax = plt.subplots(figsize = (12, 7))
        ax.imshow(grid.permute(1, 2, 0).numpy())
        ax.axis("off")

        if epoch is not None:
            ax.set_title(f"Epoch {epoch}")

        plt.show()
        return fig    