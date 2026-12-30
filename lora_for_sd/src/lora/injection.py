import torch.nn as nn

from .layers import LoRALinear

DEFAULT_TARGET_MODULES = (
    "to_q",
    "to_k",
    "to_v",
    "to_out.0",
)


def is_target_module(
    name: str,
    module: nn.Module,
    target_modules: tuple,
) -> bool:
    """Check whether a module is a target for LoRA injection."""

    if not isinstance(module, nn.Linear):
        return False

    return any(
        name == target or name.endswith("." + target) for target in target_modules
    )


def _inject_recursive(
    parent: nn.Module,
    prefix: str,
    rank: int,
    alpha: float,
    dropout: float,
    target_modules: tuple,
) -> list[str]:
    """Recursively traverse the model and inject LoRA adapters."""

    injected_modules = []

    for name, child in list(parent.named_children()):

        full_name = f"{prefix}.{name}" if prefix else name

        if is_target_module(full_name, child, target_modules):

            setattr(
                parent,
                name,
                LoRALinear(
                    base_layer=child,
                    rank=rank,
                    alpha=alpha,
                    dropout=dropout,
                ),
            )

            injected_modules.append(full_name)

        else:
            injected_modules.extend(
                _inject_recursive(
                    parent=child,
                    prefix=full_name,
                    rank=rank,
                    alpha=alpha,
                    dropout=dropout,
                    target_modules=target_modules,
                )
            )

    return injected_modules


def inject_lora(
    model: nn.Module,
    rank: int = 32,
    alpha: float = 32.0,
    dropout: float = 0.0,
    target_modules: tuple = DEFAULT_TARGET_MODULES,
) -> list[str]:
    """
    Inject LoRA adapters into selected nn.Linear modules.

    The original model parameters are frozen, while the injected
    LoRA parameters remain trainable.

    Returns:
        Names of the modules that received LoRA adapters.
    """

    # Freeze all original model parameters
    model.requires_grad_(False)

    injected_modules = _inject_recursive(
        parent=model,
        prefix="",
        rank=rank,
        alpha=alpha,
        dropout=dropout,
        target_modules=target_modules,
    )

    if not injected_modules:
        raise ValueError(
            "No matching nn.Linear modules found. "
            "Check the target module names and model architecture."
        )

    return injected_modules
