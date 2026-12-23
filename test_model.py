"""Run with: python -m pytest test_model.py -v"""
import torch

from model import BurstNet


def inputs(size=64):
    torch.manual_seed(0)
    return torch.rand(2, 4, 3, size, size), torch.tensor([[0.01, 0.01], [0.05, 0.02]])


def test_output_shape_at_any_size():
    net = BurstNet()
    for size in (64, 128):
        assert net(*inputs(size)).shape == (2, 3, size, size)


def test_starts_as_reference_frame():
    """The last layer starts at zero, so an untrained net returns frame 0."""
    burst, noise = inputs()
    assert torch.allclose(BurstNet()(burst, noise), burst[:, 0])


def test_every_layer_and_skip_is_used():
    net = BurstNet()
    torch.nn.init.normal_(net.out.weight)
    features = {}
    for name in ("enc1", "enc2", "enc3"):
        getattr(net, name).register_forward_hook(
            lambda m, i, o, name=name: features.__setitem__(name, o))
    decoder_inputs = {}
    for name in ("dec1", "dec2", "dec3"):
        getattr(net, name).register_forward_hook(
            lambda m, i, o, name=name: decoder_inputs.__setitem__(name, i[0]))
    net(*inputs()).sum().backward()
    unused = [n for n, p in net.named_parameters() if p.grad is None]
    assert not unused, f"never used in forward: {unused}"
    for level in "123":
        e, d = features["enc" + level], decoder_inputs["dec" + level]
        c = e.shape[1]
        assert torch.equal(d[:, :c], e) or torch.equal(d[:, -c:], e), \
            f"dec{level} is missing its skip connection from enc{level}"
