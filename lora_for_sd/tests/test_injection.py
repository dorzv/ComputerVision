
import torch
import torch.nn as nn

from lora.injection import inject_lora
from lora.layers import LoRALinear


class ToyAttention(nn.Module):
    def __init__(self, dim=64):
        super().__init__()

        self.to_q = nn.Linear(dim, dim)
        self.to_k = nn.Linear(dim, dim)
        self.to_v = nn.Linear(dim, dim)

        self.to_out = nn.Sequential(
            nn.Linear(dim, dim),
            nn.Dropout(0.0),
        )

    def forward(self, x):
        q = self.to_q(x)
        k = self.to_k(x)
        v = self.to_v(x)

        return self.to_out(q + k + v)


class ToyUNet(nn.Module):
    def __init__(self):
        super().__init__()

        self.attn1 = ToyAttention()
        self.attn2 = ToyAttention()

        self.ff = nn.Linear(64, 64)

    def forward(self, x):
        x = self.attn1(x)
        x = self.attn2(x)
        return self.ff(x)


def test_injection():

    torch.manual_seed(42)

    model = ToyUNet()
    model.eval()

    x = torch.randn(2, 10, 64)

    # Reference output before injection
    expected = model(x)

    injected = inject_lora(
        model,
        rank=4,
        alpha=4,
    )

    actual = model(x)

    # Verify initial numerical equivalence
    assert torch.allclose(expected, actual, atol=1e-6)

    # Two attention modules, four projections each
    assert len(injected) == 8

    # Verify that all intended modules were replaced
    for name in injected:
        module = model.get_submodule(name)
        assert isinstance(module, LoRALinear)

    # Verify that the feed-forward layer was untouched
    assert isinstance(model.ff, nn.Linear)

    print(f"Successfully injected {len(injected)} LoRA adapters.")


if __name__ == "__main__":
    test_injection()
