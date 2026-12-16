"""Greedy translation tests that do not require a SentencePiece model file."""
from __future__ import annotations

import torch

from qvac_nmt import MarianSSRU
from qvac_nmt.translator import Translator


class _FakeSentencePiece:
    """Minimal SentencePiece-compatible stub for deterministic decoder tests."""

    def EncodeAsIds(self, _text: str) -> list[int]:
        return [3, 4]

    def DecodeIds(self, ids: list[int]) -> str:
        return "/".join(str(token) for token in ids)


def test_translator_prepares_cross_attention_once_per_layer(tiny_cfg) -> None:
    """Greedy decoding must reuse static encoder K/V across target steps."""
    torch.manual_seed(0)
    model = MarianSSRU(tiny_cfg).eval()
    with torch.no_grad():
        # Make greedy decoding deterministic and avoid EOS until max_len.
        model.embed.weight.zero_()
        model.out_bias.zero_()
        model.out_bias[1] = 1.0

    translator = Translator.__new__(Translator)
    translator.model = model
    translator.sp = _FakeSentencePiece()
    translator.eos_id = tiny_cfg.eos_id
    translator.max_len = 4

    calls = [
        {"key": 0, "value": 0} for _ in range(tiny_cfg.dec_layers)
    ]
    hooks = []
    for i, layer in enumerate(model.decoder.layers):
        hooks.append(
            layer.cross_attn.k.register_forward_hook(
                lambda _module, _inputs, _output, i=i: calls[i].__setitem__(
                    "key", calls[i]["key"] + 1
                )
            )
        )
        hooks.append(
            layer.cross_attn.v.register_forward_hook(
                lambda _module, _inputs, _output, i=i: calls[i].__setitem__(
                    "value", calls[i]["value"] + 1
                )
            )
        )
    try:
        assert translator.translate("test") == "1/1/1/1"
    finally:
        for hook in hooks:
            hook.remove()

    assert calls == [{"key": 1, "value": 1} for _ in model.decoder.layers]
