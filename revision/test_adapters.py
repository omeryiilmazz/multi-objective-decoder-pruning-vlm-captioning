"""Exercise actual tiny decoder implementations with cache enabled on CPU."""
import unittest
import torch
from torch import nn
from transformers import (OPTConfig, OPTForCausalLM, GemmaConfig, GemmaForCausalLM,
                          T5Config, T5ForConditionalGeneration)
from adapters import MODELS, masked, size


class DecoderTests(unittest.TestCase):
    @torch.inference_mode()
    def test_real_decoders(self):
        torch.manual_seed(123)
        torch.set_num_threads(1)
        for name, language in [
            ("blip2", OPTForCausalLM(OPTConfig(vocab_size=40, hidden_size=16, ffn_dim=32,
                       num_attention_heads=2, num_hidden_layers=4))),
            ("instructblip", T5ForConditionalGeneration(T5Config(vocab_size=40, d_model=16,
                       num_layers=1, num_decoder_layers=4, num_heads=2, d_kv=8, d_ff=32,
                       decoder_start_token_id=0))),
            ("paligemma", GemmaForCausalLM(GemmaConfig(vocab_size=40, hidden_size=16,
                       intermediate_size=32, num_hidden_layers=4, head_dim=8,
                       num_attention_heads=2, num_key_value_heads=1)))]:
            with self.subTest(name=name):
                model = nn.Module()
                model.language_model = language
                model.eval()
                def generate():
                    return language.generate(input_ids=torch.tensor([[4,5,6]]),
                                             do_sample=False, max_new_tokens=4,
                                             min_new_tokens=4, use_cache=True)
                baseline = generate()
                params = size(model)
                ids = [id(p) for p in model.parameters()]
                with masked(model, name, [True]*4) as record:
                    self.assertEqual(record["parameter_drop"], 0)
                    self.assertTrue(torch.equal(baseline, generate()))
                with self.assertRaisesRegex(RuntimeError, "simulated"):
                    with masked(model, name, [False, True, False, True]) as record:
                        self.assertLess(size(model), params)
                        self.assertEqual(record["depth_drop"], .5)
                        self.assertEqual(baseline.shape, generate().shape)
                        raise RuntimeError("simulated")
                self.assertEqual(ids, [id(p) for p in model.parameters()])
                self.assertTrue(torch.equal(baseline, generate()))
                for invalid in ([False]*3+[True], [True]*3, [1]*4):
                    with self.assertRaises(ValueError), masked(model, name, invalid):
                        pass

    def test_pilot_masks(self):
        for spec in MODELS.values():
            self.assertTrue(all(0 <= i < spec.depth for i in spec.low))
            self.assertTrue(0 < len(set(spec.low)) == len(spec.low) <= spec.depth//2)
    def test_no_model_default_override(self):
        from adapters import config, OPTIONS
        from transformers import GenerationConfig
        m = OPTForCausalLM(OPTConfig(vocab_size=40, hidden_size=16, ffn_dim=32,
                          num_attention_heads=2, num_hidden_layers=2))
        m.generation_config = GenerationConfig(num_beams=3, early_stopping=True, no_repeat_ngram_size=3)
        cfg, unused = m._prepare_generation_config(config(m, "paligemma"), use_model_defaults=False, **OPTIONS)
        for key, value in OPTIONS.items():
            self.assertEqual(getattr(cfg,key),value)
        self.assertEqual(m.generation_config.num_beams,3)

    def test_caption_metric(self):
        from run_search import tokenize, cider
        refs = tokenize({10:["a dog plays outside", "a small brown dog"], 20:["blue car on road"]})
        pred = [dict(image_id=10, caption="a dog plays outside"),dict(image_id=20, caption="blue car on road")]
        self.assertGreater(cider(refs, pred), 0)
        with self.assertRaises(ValueError):
            cider(refs, [pred[0],pred[0]])
