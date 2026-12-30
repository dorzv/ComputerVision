import torch
from diffusers import DPMSolverMultistepScheduler
from tqdm import tqdm

from training.train import load_models, MODEL_ID
from lora.checkpoint import load_lora_checkpoint


@torch.no_grad()
def generate(
    prompt: str,
    checkpoint_path: str,
    negative_prompt: str = "",
    num_inference_steps: int = 30,
    guidance_scale: float = 7.5,
    lora_scale: float = 1.0,
    seed: int = None,
):
    # Load pretrained components
    components = load_models()

    tokenizer = components.tokenizer
    text_encoder = components.text_encoder
    vae = components.vae
    unet = components.unet
    device = components.device
    dtype = components.dtype

    # Load trained LoRA into the UNet
    load_lora_checkpoint(unet, checkpoint_path, lora_scale=lora_scale)

    # Set evaluation mode
    text_encoder.eval()
    vae.eval()
    unet.eval()

    # Encode prompts
    prompts = [negative_prompt, prompt]

    text_inputs = tokenizer(
        prompts,
        padding="max_length",
        max_length=tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )

    text_embeddings = text_encoder(text_inputs.input_ids.to(device))[0]

    # Initialize scheduler
    scheduler = DPMSolverMultistepScheduler.from_pretrained(
        MODEL_ID,
        subfolder="scheduler",
    )
    scheduler.set_timesteps(num_inference_steps, device=device)

    # Initialize latent noise
    generator = None
    if seed is not None:
        generator = torch.Generator(device=device).manual_seed(seed)

    latent_channels = unet.config.in_channels
    height = 512
    width = 512

    latents = torch.randn(
        (1, latent_channels, height // 8, width // 8),
        generator=generator,
        device=device,
        dtype=dtype,
    )

    latents = latents * scheduler.init_noise_sigma

    # Denoising loop
    for timestep in tqdm(scheduler.timesteps, unit="steps"):

        latent_model_input = torch.cat([latents] * 2)

        latent_model_input = scheduler.scale_model_input(latent_model_input, timestep)

        # Predict noise
        noise_pred = unet(
            latent_model_input,
            timestep,
            encoder_hidden_states=text_embeddings,
        ).sample

        # Classifier-free guidance
        noise_uncond, noise_text = noise_pred.chunk(2)

        noise_pred = noise_uncond + guidance_scale * (noise_text - noise_uncond)

        # Scheduler update
        latents = scheduler.step(noise_pred, timestep, latents).prev_sample

    # Decode latent into image
    latents = latents / vae.config.scaling_factor

    image = vae.decode(latents).sample

    image = (image / 2 + 0.5).clamp(0, 1)

    image = image.cpu().permute(0, 2, 3, 1).numpy()[0]

    return image
