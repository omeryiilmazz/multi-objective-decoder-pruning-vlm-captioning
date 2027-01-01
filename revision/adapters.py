"""Checkpoint-specific model loading, reversible block removal and captioning."""
from contextlib import contextmanager
from dataclasses import dataclass
from copy import deepcopy
import torch
from torch import nn


@dataclass(frozen=True)
class Spec:
    repo: str
    revision: str
    depth: int
    decoder: str
    blocks: str
    prompt: str
    low: tuple


MODELS = {
    "blip2": Spec("Salesforce/blip2-opt-2.7b", "59a1ef6c1e5117b3f65523d1c6066825bcf315e3",
                  32, "language_model.model.decoder", "layers", "", (3, 9, 10, 18, 21)),
    "instructblip": Spec("Salesforce/instructblip-flan-t5-xl", "bf9bd58cb3bb06e88c03b80f9cc346b90094bc6d",
                         24, "language_model.decoder", "block", "A short image caption.", (11, 20)),
    "florence2": Spec("microsoft/Florence-2-large", "21a599d414c4d928c9032694c424fb94458e3594",
                      12, "language_model.model.decoder", "layers", "<CAPTION>", (2, 8)),
    "paligemma": Spec("google/paligemma-3b-ft-cococap-448", "cb5ff322983f2ebcd916c3394ffcef78ed4e9a9b",
                      18, "language_model.model", "layers", "caption en", (3, 8)),
}

# Fixed within each model across baseline, search and evaluation.
FLORENCE_BEAMS = 3
OPTIONS = dict(num_beams=1, do_sample=False, max_new_tokens=32, min_new_tokens=0,
               num_return_sequences=1, early_stopping=False, use_cache=True,
               repetition_penalty=1.0, no_repeat_ngram_size=0, length_penalty=1.0)


def florence_snapshot(spec):
    """Resolve the pinned processor, custom code and weights before AutoConfig."""
    import json
    from pathlib import Path
    from huggingface_hub import snapshot_download
    from huggingface_hub.constants import HF_HOME

    folder = Path(HF_HOME) / ("florence_" + spec.revision)
    snapshot_download(repo_id=spec.repo, revision=spec.revision, local_dir=str(folder),
                      allow_patterns=["*.json", "*.py", "*.txt", "*.model", "*.safetensors"],
                      max_workers=2)
    config = json.loads((folder / "config.json").read_text())
    if "AutoConfig" not in config.get("auto_map", {}):
        raise ValueError("Florence snapshot lacks the custom AutoConfig mapping")
    if not any(folder.glob("*.safetensors")):
        raise FileNotFoundError("Missing Florence safetensors weights")
    return str(folder)


def load(name, device, dtype, local=None):
    from transformers import (AutoProcessor, AutoModelForCausalLM, Blip2ForConditionalGeneration,
                              InstructBlipForConditionalGeneration, PaliGemmaForConditionalGeneration)
    spec = MODELS[name]
    cls = dict(blip2=Blip2ForConditionalGeneration, instructblip=InstructBlipForConditionalGeneration,
               florence2=AutoModelForCausalLM, paligemma=PaliGemmaForConditionalGeneration)[name]
    if name == "florence2" and local is None:
        local = florence_snapshot(spec)
    opts = dict(local_files_only=True) if local else dict(revision=spec.revision)
    if name == "florence2":
        opts["trust_remote_code"] = True
    processor = AutoProcessor.from_pretrained(local or spec.repo, use_fast=(name == "florence2"), **opts)
    model = cls.from_pretrained(local or spec.repo, torch_dtype=dtype, low_cpu_mem_usage=True,
                               attn_implementation="eager", use_safetensors=True, **opts)
    model.to(device).eval()
    decoder = model.get_submodule(spec.decoder)
    if len(getattr(decoder, spec.blocks)) != spec.depth:
        raise RuntimeError("Checkpoint has unexpected decoder depth")
    return model, processor


def size(module):
    return sum(p.numel() for p in module.parameters())


@contextmanager
def masked(model, name, mask):
    """Change only the decoder stack. Restore modules and cache indices even on errors."""
    spec = MODELS[name]
    decoder = model.get_submodule(spec.decoder)
    original = getattr(decoder, spec.blocks)
    mask = tuple(mask)
    if (len(mask) != len(original) or not all(type(v) is bool for v in mask)
            or mask.count(False) > len(mask)//2):
        raise ValueError("Expected one Boolean per block and at most 50% removal")
    if model.training:
        raise ValueError("Use eval mode")
    total, dec = size(model), size(decoder)
    kept = nn.ModuleList(b for b, keep in zip(original, mask) if keep)
    kept.eval()
    changes = []

    def patch(obj, attr, value):
        changes.append((obj, attr, getattr(obj, attr, None), hasattr(obj, attr)))
        setattr(obj, attr, value)
    try:
        # T5 shares a position bias table across layers. Keep it even if block 0 is removed.
        if name == "instructblip" and not mask[0]:
            first = kept[0].layer[0].SelfAttention
            patch(first, "relative_attention_bias", original[0].layer[0].SelfAttention.relative_attention_bias)
            patch(first, "has_relative_attention_bias", True)
        for index, block in enumerate(kept):
            for mod in block.modules():
                if hasattr(mod, "layer_idx"):
                    patch(mod, "layer_idx", index)
        key = {"instructblip": "num_layers", "florence2": "decoder_layers"}.get(name, "num_hidden_layers")
        patch(decoder.config, key, len(kept))
        patch(decoder, spec.blocks, kept)
        remaining = size(model)
        if (remaining == total) != all(mask):
            raise RuntimeError("Mask and parameter counts disagree")
        yield dict(whole_before=total, whole_after=remaining, decoder_before=dec,
                   decoder_after=size(decoder), blocks_before=len(original), blocks_after=len(kept),
                   parameter_drop=(total-remaining)/total, decoder_drop=(dec-size(decoder))/dec,
                   depth_drop=mask.count(False)/len(mask))
    finally:
        for obj, attr, prior, existed in reversed(changes):
            if existed:
                setattr(obj, attr, prior)
            else:
                delattr(obj, attr)


def generation_options(name):
    return dict(OPTIONS, num_beams=FLORENCE_BEAMS if name == "florence2" else 1)


def config(model, name):
    target = model if name == "paligemma" else model.language_model
    cfg = deepcopy(target.generation_config)
    cfg.update(**generation_options(name))
    return cfg


@torch.inference_mode()
def generate(model, processor, name, images):
    spec = MODELS[name]
    kwargs = dict(images=images, return_tensors="pt", padding=True)
    if spec.prompt:
        kwargs["text"] = [spec.prompt] * len(images)
    batch = processor(**kwargs)
    device, dtype = model.device, model.dtype
    inputs = {k: v.to(device=device, dtype=dtype if v.is_floating_point() else v.dtype)
              for k, v in batch.items()}
    if name == "florence2":
        inputs = {k: inputs[k] for k in ("pixel_values", "input_ids")}
    ids = model.generate(**inputs, generation_config=config(model, name), use_model_defaults=False, **generation_options(name))
    if name == "paligemma":
        ids = ids[:, inputs["input_ids"].shape[1]:]
    ids = ids.detach().cpu()
    if name != "florence2":
        captions = processor.batch_decode(ids, skip_special_tokens=True)
        return [(tokens, text.strip()) for tokens, text in zip(ids.tolist(), captions, strict=True)]
    return decode_captions(processor, ids.tolist())


def decode_captions(processor, sequences):
    """Plain captioning only. Preserve raw token IDs for identity checks."""
    texts = processor.batch_decode(sequences, skip_special_tokens=True)
    return [(tokens, text.strip()) for tokens, text in zip(sequences, texts, strict=True)]
