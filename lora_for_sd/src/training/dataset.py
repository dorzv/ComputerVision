from pathlib import Path

import torch
from torch.utils.data import Dataset
from PIL import Image

from torchvision.transforms import v2
from torchvision.transforms import InterpolationMode


class SksRobotDataset(Dataset):
    """
    Dataset for training a Stable Diffusion LoRA on the sksrobot concept.

    Expected directory structure:

        data_dir/
        ├── images/
        │   ├── 001.jpeg
        │   └── ...
        └── captions/
            ├── 001.txt
            └── ...
    """

    IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}

    def __init__(
        self,
        data_dir: str | Path,
        tokenizer,
        resolution: int = 512,
    ):
        self.data_dir = Path(data_dir)
        self.image_dir = self.data_dir / "images"
        self.caption_dir = self.data_dir / "captions"
        self.tokenizer = tokenizer
        self.resolution = resolution

        # Validate directories
        if not self.image_dir.is_dir():
            raise FileNotFoundError(f"Image directory not found: {self.image_dir}")

        if not self.caption_dir.is_dir():
            raise FileNotFoundError(f"Caption directory not found: {self.caption_dir}")

        # Collect image files
        image_paths = sorted(
            path
            for path in self.image_dir.iterdir()
            if path.is_file() and path.suffix.lower() in self.IMAGE_EXTENSIONS
        )

        if not image_paths:
            raise RuntimeError(f"No images found in {self.image_dir}")

        # Match images with their corresponding captions
        self.samples = []

        for image_path in image_paths:
            caption_path = self.caption_dir / f"{image_path.stem}.txt"

            if not caption_path.is_file():
                raise FileNotFoundError(
                    f"Caption not found for image {image_path.name}: " f"{caption_path}"
                )

            self.samples.append((image_path, caption_path))

        # Image preprocessing
        transform_list = [
            v2.ToImage(),
            v2.Resize(
                resolution,
                interpolation=InterpolationMode.BICUBIC,
            ),
            v2.CenterCrop(resolution),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(
                mean=[0.5, 0.5, 0.5],
                std=[0.5, 0.5, 0.5],
            ),
        ]

        self.image_transforms = v2.Compose(transform_list)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_path, caption_path = self.samples[index]

        # Load image
        image = Image.open(image_path).convert("RGB")

        # Preprocess image
        pixel_values = self.image_transforms(image)

        # Load caption
        with open(caption_path, "r", encoding="utf-8") as f:
            caption = f.read().strip()

        if not caption:
            raise ValueError(f"Empty caption: {caption_path}")

        # Tokenize caption
        tokens = self.tokenizer(
            caption,
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )

        input_ids = tokens.input_ids.squeeze(0)

        return {
            "pixel_values": pixel_values,
            "input_ids": input_ids,
        }
