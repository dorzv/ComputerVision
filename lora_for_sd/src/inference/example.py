from PIL import Image
import numpy as np

from inference.generate import generate

for scale in [1]:
    image = generate(
        prompt="sksrobot stands in the middle of time square in the night, a lot of neon lights around",
        checkpoint_path="checkpoints/lora_epoch_92.pt",
        lora_scale=scale,
        # seed=3,
    )

    Image.fromarray((image * 255).astype(np.uint8)).save(f"generated_{scale}.png")
