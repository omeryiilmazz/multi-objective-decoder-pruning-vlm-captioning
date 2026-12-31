"""Tiny random-weight model tests. No gated files or image downloads required."""
import unittest
import torch
from transformers import (Blip2Config, Blip2ForConditionalGeneration, InstructBlipConfig,
                          InstructBlipForConditionalGeneration, PaliGemmaConfig,
                          PaliGemmaForConditionalGeneration)
from adapters import generate, masked


class FixtureProcessor:
    def __init__(self, name):
        self.name = name

    def __call__(self, images, **kwargs):
        inputs = dict(pixel_values=torch.stack(images))
        if self.name == "instructblip":
            inputs["input_ids"] = torch.tensor([[39,39,4,5]]*len(images))
            inputs["qformer_input_ids"] = torch.tensor([[8,9]]*len(images))
        if self.name == "paligemma":
            ids = torch.tensor([[39]*4+[2,5]]*len(images))
            inputs.update(input_ids=ids, attention_mask=torch.ones_like(ids))
        return inputs

    def batch_decode(self, ids, **kwargs):
        return [str(row.tolist()) for row in ids]


def fixtures():
    vision = dict(image_size=8, patch_size=4, num_channels=3, hidden_size=16, intermediate_size=32,
                  num_hidden_layers=1, num_attention_heads=2)
    q = dict(vocab_size=40, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
             num_attention_heads=2)
    common = dict(vision_config=vision, qformer_config=q, num_query_tokens=2, image_token_index=39)
    opt = dict(model_type="opt", vocab_size=40, hidden_size=16, ffn_dim=32, num_hidden_layers=4,
               num_attention_heads=2)
    t5 = dict(model_type="t5", vocab_size=40, d_model=16, d_kv=8, d_ff=32,
              num_layers=1, num_decoder_layers=4, num_heads=2, decoder_start_token_id=0)
    gemma = dict(model_type="gemma", vocab_size=40, hidden_size=16, intermediate_size=32,
                 num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=1, head_dim=8)
    yield "blip2", Blip2ForConditionalGeneration(Blip2Config(**common, text_config=opt))
    yield "instructblip", InstructBlipForConditionalGeneration(InstructBlipConfig(**common, text_config=t5))
    yield "paligemma", PaliGemmaForConditionalGeneration(PaliGemmaConfig(
        text_config=gemma, vision_config=dict(vision, vision_use_head=False),
        projection_dim=16, hidden_size=16, image_token_index=39, vocab_size=40, pad_token_id=0))


class TinyMultimodalTests(unittest.TestCase):
    def test_generation_path(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        images = [torch.randn(3, 8, 8) for _ in range(2)]
        for name, model in fixtures():
            with self.subTest(name=name):
                model.eval()
                def run():
                    return generate(model, FixtureProcessor(name), name, images)
                before = run()
                with masked(model, name, [True]*4):
                    self.assertEqual(before, run())
                with masked(model, name, [False, True, False, True]):
                    self.assertEqual(len(run()), len(images))
                self.assertEqual(before, run())
