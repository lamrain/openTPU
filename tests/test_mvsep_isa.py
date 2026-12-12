from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from opentpu.mvsep.isa import ISAConv2d, ISAConvTranspose2d, ISALinear, adapt_model
from opentpu.mvsep.tfc_tdf_v3 import TFC_TDF_net


@pytest.mark.parametrize("bias", [True, False])
def test_isa_linear_matches_cpu_and_reuses_programs(bias):
    torch.manual_seed(7)
    linear = torch.nn.Linear(13, 17, bias=bias).eval()
    adapted = ISALinear(linear).eval()
    x = torch.randn(9, 26)[:, ::2]
    assert not x.is_contiguous()
    with torch.inference_mode():
        expected = linear(x)
        actual = adapted(x)
        again = adapted(x * 0.5)
        expected_again = linear(x * 0.5)
    assert actual.shape == expected.shape
    assert torch.linalg.vector_norm(actual - expected) / torch.linalg.vector_norm(expected) < 0.03
    assert torch.linalg.vector_norm(again - expected_again) / torch.linalg.vector_norm(expected_again) < 0.03
    assert set(adapted._programs) == {1, 4}


def test_isa_linear_rejects_unsupported_inputs():
    adapted = ISALinear(torch.nn.Linear(13, 17))
    with pytest.raises(ValueError, match="inference only"):
        adapted(torch.randn(1, 13, requires_grad=True))
    with pytest.raises(ValueError, match="float32"):
        adapted(torch.randn(1, 13, dtype=torch.float64))
    with pytest.raises(ValueError, match="last dimension"):
        adapted(torch.randn(1, 12))
    assert adapted(torch.empty(0, 13)).shape == (0, 17)


@pytest.mark.parametrize("transpose", [False, True])
def test_isa_convolutions_match_cpu(transpose):
    torch.manual_seed(9)
    if transpose:
        layer = torch.nn.ConvTranspose2d(3, 4, 3, stride=2, padding=1, output_padding=1)
        adapted = ISAConvTranspose2d(layer).eval()
    else:
        layer = torch.nn.Conv2d(3, 4, 3, stride=2, padding=1)
        adapted = ISAConv2d(layer).eval()
    x = torch.randn(1, 3, 4, 5)
    with torch.inference_mode():
        expected = layer(x)
        actual = adapted(x)
    assert actual.shape == expected.shape
    assert torch.linalg.vector_norm(actual - expected) / torch.linalg.vector_norm(expected) < 0.03


def test_tfc_tdf_hybrid_waveform_matches_cpu():
    torch.manual_seed(7)
    config = SimpleNamespace(
        audio=SimpleNamespace(n_fft=32, hop_length=8, dim_f=16, num_channels=2),
        model=SimpleNamespace(norm="BatchNorm", act="relu", num_subbands=2, num_scales=1,
                              scale=(2, 2), num_blocks_per_scale=1, num_channels=2,
                              growth=2, bottleneck_factor=2),
        training=SimpleNamespace(target_instrument="vocals", instruments=["vocals"]),
    )
    model = TFC_TDF_net(config).eval()
    adapted = adapt_model(model)
    mapping = {torch.nn.Linear: ISALinear, torch.nn.Conv2d: ISAConv2d,
               torch.nn.ConvTranspose2d: ISAConvTranspose2d}
    layers = [adapted.get_submodule(name) for name, module in model.named_modules()
              if type(module) in mapping]
    assert len(layers) > 6
    for name, module in model.named_modules():
        if type(module) in mapping:
            assert isinstance(adapted.get_submodule(name), mapping[type(module)])
    audio = torch.randn(1, 2, 56)
    with torch.inference_mode():
        expected = model(audio)
        actual = adapted(audio)
    assert actual.shape == expected.shape == (1, 2, 56)
    assert torch.isfinite(actual).all()
    assert torch.linalg.vector_norm(actual - expected) / torch.linalg.vector_norm(expected) < 0.03
    assert all((layer._programs if isinstance(layer, ISALinear) else layer.linear._programs)
               for layer in layers)


def test_adapter_requires_eval_mode():
    with pytest.raises(ValueError, match="model.eval"):
        adapt_model(torch.nn.Sequential(torch.nn.Linear(8, 8)))