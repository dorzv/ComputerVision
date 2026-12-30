from pathlib import Path
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
from tqdm import tqdm
from transformers import CLIPTextModel, CLIPTokenizer

from lora.injection import inject_lora
from training.dataset import SksRobotDataset
from lora.checkpoint import save_lora_checkpoint


@dataclass(frozen=True)
class TrainingComponents:
    tokenizer: CLIPTokenizer
    text_encoder: CLIPTextModel
    vae: AutoencoderKL
    unet: UNet2DConditionModel
    noise_scheduler: DDPMScheduler
    device: torch.device
    dtype: torch.dtype


MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")

    if torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


def get_weight_dtype(device: torch.device) -> torch.dtype:
    return torch.float16 if device.type == "cuda" else torch.float32


def load_models(model_id: str = MODEL_ID):
    device = get_device()
    dtype = get_weight_dtype(device)

    tokenizer = CLIPTokenizer.from_pretrained(
        model_id,
        subfolder="tokenizer",
    )

    text_encoder = CLIPTextModel.from_pretrained(
        model_id,
        subfolder="text_encoder",
        torch_dtype=dtype,
    )

    vae = AutoencoderKL.from_pretrained(
        model_id,
        subfolder="vae",
        torch_dtype=dtype,
    )

    unet = UNet2DConditionModel.from_pretrained(
        model_id,
        subfolder="unet",
        torch_dtype=dtype,
    )

    noise_scheduler = DDPMScheduler.from_pretrained(
        model_id,
        subfolder="scheduler",
    )

    text_encoder.to(device)
    vae.to(device)
    unet.to(device)

    return TrainingComponents(
        tokenizer=tokenizer,
        text_encoder=text_encoder,
        vae=vae,
        unet=unet,
        noise_scheduler=noise_scheduler,
        device=device,
        dtype=dtype,
    )


def prepare_unet(
    components: TrainingComponents,
    rank: int = 32,
    alpha: float = 32.0,
    dropout: float = 0.0,
) -> list[str]:

    components.vae.requires_grad_(False)
    components.text_encoder.requires_grad_(False)

    components.vae.eval()
    components.text_encoder.eval()

    injected_modules = inject_lora(
        model=components.unet,
        rank=rank,
        alpha=alpha,
        dropout=dropout,
    )

    components.unet.train()

    trainable_parameters = [
        parameter
        for parameter in components.unet.parameters()
        if parameter.requires_grad
    ]

    if not trainable_parameters:
        raise RuntimeError("No trainable LoRA parameters found.")

    trainable_count = sum(p.numel() for p in trainable_parameters)
    total_count = sum(p.numel() for p in components.unet.parameters())

    print(f"Injected LoRA into {len(injected_modules)} modules.")
    print(f"Trainable parameters: {trainable_count:,}")
    print(f"Total UNet parameters: {total_count:,}")
    print(f"Trainable percentage: {100 * trainable_count / total_count:.4f}%")

    return injected_modules


def prepare_dataloader(
    components: TrainingComponents,
    data_dir: str = "data/sksrobot",
    batch_size: int = 1,
    num_workers: int = 2,
) -> DataLoader:

    dataset = SksRobotDataset(
        data_dir=data_dir,
        tokenizer=components.tokenizer,
        resolution=512,
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=components.device.type == "cuda",
    )


def train_step(
    batch: dict[str, torch.Tensor],
    components: TrainingComponents,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None = None,
) -> torch.Tensor:

    device = components.device

    pixel_values = batch["pixel_values"].to(
        device=device,
        dtype=components.dtype,
    )
    input_ids = batch["input_ids"].to(device)

    with torch.no_grad():
        # Encode images into latent space
        latents = components.vae.encode(pixel_values).latent_dist.sample()
        latents = latents * components.vae.config.scaling_factor

        # Encode text captions
        encoder_hidden_states = components.text_encoder(input_ids)[0]

    # Sample noise and diffusion timesteps
    noise = torch.randn_like(latents)

    timesteps = torch.randint(
        0,
        components.noise_scheduler.config.num_train_timesteps,
        (latents.shape[0],),
        device=device,
    ).long()

    # Add noise to the latents
    noisy_latents = components.noise_scheduler.add_noise(
        latents,
        noise,
        timesteps,
    )

    # Predict the training target
    noise_pred = components.unet(
        noisy_latents,
        timesteps,
        encoder_hidden_states=encoder_hidden_states,
    ).sample

    prediction_type = components.noise_scheduler.config.prediction_type

    if prediction_type == "epsilon":
        target = noise
    elif prediction_type == "v_prediction":
        target = components.noise_scheduler.get_velocity(
            latents,
            noise,
            timesteps,
        )
    elif prediction_type == "sample":
        target = latents
    else:
        raise ValueError(f"Unsupported prediction type: {prediction_type}")

    loss = F.mse_loss(noise_pred.float(), target.float())

    optimizer.zero_grad(set_to_none=True)

    if scaler is not None and scaler.is_enabled():
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
    else:
        loss.backward()
        optimizer.step()

    return loss.detach()


def prepare_optimizer(
    components: TrainingComponents,
    learning_rate: float = 1e-4,
) -> torch.optim.Optimizer:

    trainable_parameters = [
        parameter
        for parameter in components.unet.parameters()
        if parameter.requires_grad
    ]

    return torch.optim.AdamW(
        trainable_parameters,
        lr=learning_rate,
    )


def train(
    components: TrainingComponents,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    num_epochs: int = 10,
    output_dir: str = "checkpoints",
    log_every: int = 10,
) -> None:

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(
            components.device.type == "cuda" and components.dtype == torch.float16
        ),
    )

    for epoch in range(num_epochs):
        total_loss = 0.0

        for step, batch in tqdm(
            enumerate(dataloader), total=len(dataloader), desc=f"Epoch {epoch + 1}"
        ):
            loss = train_step(
                batch=batch,
                components=components,
                optimizer=optimizer,
                scaler=scaler,
            )

            total_loss += loss.item()

            if (step + 1) % log_every == 0:
                print(
                    f"Epoch [{epoch + 1}/{num_epochs}] "
                    f"Step [{step + 1}/{len(dataloader)}] "
                    f"Loss: {loss.item():.4f}"
                )

        average_loss = total_loss / len(dataloader)

        print(
            "\n"
            f"Epoch [{epoch + 1}/{num_epochs}] "
            f"Average loss: {average_loss:.4f}\n"
            "---------\n\n"
        )

        checkpoint_path = output_dir / f"lora_epoch_{epoch + 1}.pt"

        save_lora_checkpoint(
            model=components.unet,
            path=checkpoint_path,
            metadata={
                "epoch": epoch + 1,
                "average_loss": average_loss,
                "model_id": MODEL_ID,
            },
        )

        print(f"Checkpoint saved: {checkpoint_path}")


def main():
    print("Loading models...")
    components = load_models()
    print("Preparing UNet...")
    prepare_unet(components, rank=32, alpha=32)

    dataloader = prepare_dataloader(components, batch_size=1)
    optimizer = prepare_optimizer(components)

    print("Start training...")
    train(
        components=components,
        dataloader=dataloader,
        optimizer=optimizer,
        num_epochs=100,
    )


if __name__ == "__main__":
    main()
