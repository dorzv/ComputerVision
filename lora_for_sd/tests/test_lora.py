
import torch
import torch.nn as nn

from lora.layers import LoRALinear


def test_initial_output_matches_base():

    torch.manual_seed(42)

    base = nn.Linear(64, 32)

    x = torch.randn(8, 64)

    expected = base(x)

    lora = LoRALinear(
        base,
        rank=4,
        alpha=4,
    )

    actual = lora(x)

    assert torch.allclose(expected, actual)


def test_base_weights_are_frozen():

    base = nn.Linear(64, 32)

    lora = LoRALinear(base, rank=4)

    assert not lora.base_layer.weight.requires_grad

    if lora.base_layer.bias is not None:
        assert not lora.base_layer.bias.requires_grad

    assert lora.A.requires_grad
    assert lora.B.requires_grad


def test_gradient_flow():

    base = nn.Linear(64, 32)

    lora = LoRALinear(base, rank=4)

    x = torch.randn(8, 64)

    output = lora(x)
    loss = output.square().mean()

    loss.backward()

    assert lora.A.grad is not None
    assert lora.B.grad is not None

    assert lora.B.grad.abs().sum() > 0
    assert lora.A.grad.abs().sum() == 0


if __name__ == "__main__":
    test_initial_output_matches_base()
    test_base_weights_are_frozen()
    test_gradient_flow()

    print("All tests passed!")
