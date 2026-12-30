from pathlib import Path

import torch
import torch.nn as nn

from .layers import LoRALinear
from .injection import inject_lora, DEFAULT_TARGET_MODULES


def _get_lora_layers(model: nn.Module) -> dict[str, LoRALinear]:
    """Return all LoRA layers in the model, indexed by their module names."""

    return {
        name: module
        for name, module in model.named_modules()
        if isinstance(module, LoRALinear)
    }


def save_lora_checkpoint(
    model: nn.Module,
    path: str | Path,
    metadata: dict | None = None,
    target_modules: tuple = DEFAULT_TARGET_MODULES,
) -> None:
    """
    Save LoRA adapters and their configuration.

    The pretrained model weights are not saved.
    """

    lora_layers = _get_lora_layers(model)

    if not lora_layers:
        raise ValueError("No LoRA adapters found in the model.")

    # For simplicity, we assume all LoRA adapters share the same configuration
    # and use the first adapter to retrieve it.
    first_layer = next(iter(lora_layers.values()))

    config = {
        "rank": first_layer.rank,
        "alpha": first_layer.alpha,
        "dropout": first_layer.dropout.p,
        "target_modules": list(target_modules),
    }

    state_dict = {
        name: {
            "A": layer.A.detach().cpu().clone(),
            "B": layer.B.detach().cpu().clone(),
        }
        for name, layer in lora_layers.items()
    }

    checkpoint = {
        "config": config,
        "state_dict": state_dict,
        "metadata": metadata or {},
    }

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(checkpoint, path)


def load_lora_checkpoint(
    model: nn.Module,
    path: str | Path,
    lora_scale: float = 1.0,
    map_location: str | torch.device = "cpu",
) -> nn.Module:
    """
    Load LoRA adapters into an unmodified pretrained model.

    The pretrained model weights must already be loaded.
    """

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    checkpoint = torch.load(
        path,
        map_location=map_location,
        weights_only=True,
    )

    required_keys = {"config", "state_dict", "metadata"}

    if not isinstance(checkpoint, dict) or not required_keys.issubset(checkpoint):
        raise ValueError("Invalid LoRA checkpoint structure.")

    config = checkpoint["config"]
    required_config = {"rank", "alpha", "dropout", "target_modules"}

    if not isinstance(config, dict) or not required_config.issubset(config):
        raise ValueError("Checkpoint is missing required configuration.")

    if _get_lora_layers(model):
        raise ValueError(
            "Model already contains LoRA adapters. "
            "Load into an unmodified pretrained model."
        )

    inject_lora(
        model=model,
        rank=config["rank"],
        alpha=config["alpha"],
        dropout=config["dropout"],
        target_modules=tuple(config["target_modules"]),
    )

    lora_layers = _get_lora_layers(model)

    saved_state_dict = checkpoint["state_dict"]

    expected_modules = set(saved_state_dict)
    actual_modules = set(lora_layers)

    if expected_modules != actual_modules:
        raise ValueError(
            "LoRA module mismatch.\n"
            f"Missing: {expected_modules - actual_modules}\n"
            f"Unexpected: {actual_modules - expected_modules}"
        )

    for name, layer in lora_layers.items():

        saved_parameters = saved_state_dict[name]

        if not isinstance(saved_parameters, dict) or not {"A", "B"}.issubset(
            saved_parameters
        ):
            raise ValueError(f"Invalid parameter data in module: {name}")

        if (
            layer.A.shape != saved_parameters["A"].shape
            or layer.B.shape != saved_parameters["B"].shape
        ):
            raise ValueError(f"Parameter shape mismatch in module: {name}")

        with torch.no_grad():
            layer.A.copy_(saved_parameters["A"])
            layer.B.copy_(saved_parameters["B"])
            layer.scale = lora_scale

    return model
