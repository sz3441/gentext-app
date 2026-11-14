import torch
import random
import torch.nn as nn
import torch.optim as optim
import torchvision
import numpy as np
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from energy import generate_samples
from collections import defaultdict
from pathlib import Path
from energy import EnergyModel




device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

print(f"Using device: {device}")





transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        (0.5, 0.5, 0.5),
        (0.5, 0.5, 0.5)
    )
])

train_dataset = datasets.CIFAR10(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True,
    num_workers=0
)





class Buffer:
    def __init__(self, model, device, batch_size=32):
        super().__init__()
        self.model = model
        self.device = device
        self.batch_size = batch_size

        self.examples = [torch.rand((1, 3, 32, 32), device=self.device) * 2 - 1 for _ in range(batch_size)]

    def sample_new_exmps(self, steps, step_size, noise):
        n_new = np.random.binomial(self.batch_size, 0.05)

        # Generate new random images for around 5% of the inputs
        new_rand_imgs = torch.rand((n_new, 3, 32, 32), device=self.device) * 2 - 1


        # Sample old images from the buffer for the rest
        old_imgs = torch.cat(random.choices(self.examples, k=self.batch_size - n_new), dim=0)

        inp_imgs = torch.cat([new_rand_imgs, old_imgs], dim=0)

        # Run Langevin dynamics
        new_imgs = generate_samples(self.model, inp_imgs, steps, step_size, noise)

        # Update buffer
        self.examples = list(torch.split(new_imgs, 1, dim=0)) + self.examples
        self.examples = self.examples[:8192]

        return new_imgs






class Metric:
    def __init__(self):
        self.reset()

    def update(self, val):
        self.total += val.item()
        self.count += 1

    def result(self):
        return self.total / self.count if self.count > 0 else 0.0

    def reset(self):
        self.total = 0.0
        self.count = 0

class EBM(nn.Module):
    def __init__(self, model, alpha, steps, step_size, noise, device):
        super().__init__()
        self.device = device
        # define the nn energy model 
        self.model = model

        self.buffer = Buffer(self.model, device=device)

        # define the hyperparameters
        self.alpha = alpha
        self.steps = steps
        self.step_size = step_size
        self.noise = noise

        self.loss_metric = Metric()
        self.reg_loss_metric = Metric()
        self.cdiv_loss_metric = Metric()
        self.real_out_metric = Metric()
        self.fake_out_metric = Metric()

    def metrics(self):
        return {
            "loss": self.loss_metric.result(),
            "reg": self.reg_loss_metric.result(),
            "cdiv": self.cdiv_loss_metric.result(),
            "real": self.real_out_metric.result(),
            "fake": self.fake_out_metric.result()
        }

    def reset_metrics(self):
        for m in [self.loss_metric, self.reg_loss_metric, self.cdiv_loss_metric,
                  self.real_out_metric, self.fake_out_metric]:
            m.reset()

    def train_step(self, real_imgs, optimizer):
        real_imgs = real_imgs.to(self.device)

        real_imgs = real_imgs + torch.randn_like(real_imgs) * self.noise
        real_imgs = torch.clamp(real_imgs, -1.0, 1.0)


        fake_imgs = self.buffer.sample_new_exmps(
            steps=self.steps, step_size=self.step_size, noise=self.noise)

        inp_imgs = torch.cat([real_imgs, fake_imgs], dim=0)
        inp_imgs = inp_imgs.clone().detach().to(self.device)

        out_scores = self.model(inp_imgs)

        real_out, fake_out = torch.split(out_scores, [real_imgs.size(0), fake_imgs.size(0)], dim=0)

        cdiv_loss = real_out.mean() - fake_out.mean() 
        reg_loss = self.alpha * (real_out.pow(2).mean() + fake_out.pow(2).mean())
        loss = cdiv_loss + reg_loss 

        optimizer.zero_grad()
        loss.backward()

        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=0.1)

        optimizer.step()

        self.loss_metric.update(loss)
        self.reg_loss_metric.update(reg_loss)
        self.cdiv_loss_metric.update(cdiv_loss)
        self.real_out_metric.update(real_out.mean())
        self.fake_out_metric.update(fake_out.mean())

        return self.metrics()

    def test_step(self, real_imgs):
        real_imgs = real_imgs.to(self.device)
        batch_size = real_imgs.shape[0]
        fake_imgs = torch.rand((batch_size, 3, 32, 32), device=self.device) * 2 - 1
        inp_imgs = torch.cat([real_imgs, fake_imgs], dim=0)

        with torch.no_grad():
            out_scores = self.model(inp_imgs)
            real_out, fake_out = torch.split(out_scores, batch_size, dim=0)
            cdiv = real_out.mean() - fake_out.mean()

        self.cdiv_loss_metric.update(cdiv)
        self.real_out_metric.update(real_out.mean())
        self.fake_out_metric.update(fake_out.mean())

        return {
            "cdiv": self.cdiv_loss_metric.result(),
            "real": self.real_out_metric.result(),
            "fake": self.fake_out_metric.result()
        }







if __name__ == "__main__":

    # Initialize model
    model = EnergyModel().to(device)

    ebm = EBM(
        model=model,
        alpha=0.1,
        steps=10,
        step_size=10.0,
        noise=0.005,
        device=device
    )

    optimizer = optim.Adam(
        model.parameters(),
        lr=1e-4
    )

    # Short test run
    num_epochs = 1
    max_batches = 10

    for epoch in range(num_epochs):
        ebm.reset_metrics()
        model.train()

        for batch_idx, (images, labels) in enumerate(train_loader):

            results = ebm.train_step(
                images,
                optimizer
            )

            print(
                f"Epoch {epoch+1}, "
                f"Batch {batch_idx+1}, "
                f"Loss: {results['loss']:.4f}"
            )

            if batch_idx + 1 >= max_batches:
                break

    # Save checkpoint
    Path("checkpoints").mkdir(exist_ok=True)

    torch.save(
        model.state_dict(),
        "checkpoints/energy_cifar10.pth"
    )

    print("Model saved successfully!")
