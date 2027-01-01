"""Evaluate unique masks against development data only, after a matching pilot."""
import argparse
import json
from pathlib import Path
import torch
from pycocoevalcap.cider.cider import Cider
from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer

from adapters import MODELS, masked, load
from pilot import manifest, metadata, run_batches
from prepare import digest, save, check
from search import search


def tokenize(groups):
    raw = {key: [{"caption": s.replace("\r", " ").replace("\n", " ") or "."} for s in texts]
           for key, texts in groups.items()}
    tokens = PTBTokenizer().tokenize(raw)
    check(set(tokens) == set(raw) and all(len(tokens[k]) == len(v) for k,v in raw.items()),
          "PTB reference count mismatch")
    return tokens


def cider(references, predictions):
    mapping = {r["image_id"]: [r["caption"]] for r in predictions}
    check(len(mapping) == len(predictions) and mapping.keys() == references.keys(), "Invalid prediction IDs")
    return float(Cider().compute_score(references, tokenize(mapping))[0])


def run(model, processor, name, root, output, pilot_path, batch, group, method, budget, seed, balanced=False):
    rows = manifest(root, group)
    info = metadata(model, processor, name, batch)
    passed = json.loads((pilot_path / "passed.json").read_text())
    check(passed["images"] == 32 and passed["settings"] == json.loads(json.dumps(dict(info, images=32)))
          and passed["pilot_manifest"] == digest(root/"manifests/pilot.json"), "Repeat the matching pilot")
    for stage in ("keep_all", "restored"):
        check(json.loads((pilot_path/(stage+".json")).read_text())["records"] ==
              json.loads((pilot_path/"baseline.json").read_text())["records"], "Pilot identity mismatch")
    spec = MODELS[name]
    decoder = getattr(model.get_submodule(spec.decoder), spec.blocks)
    counts = {}
    unexpected = []
    for param_name, param in decoder.named_parameters():
        key = str(param.dtype)
        counts[key] = counts.get(key, 0) + param.numel()
        if param.dtype != torch.float16 and not (
                name=="instructblip" and param.dtype==torch.float32 and ".wo." in param_name):
            unexpected.append(param_name)
    print("PRECISION requested=torch.float16 model=", info["dtype"], "decoder counts=",counts,flush=True)
    check(not unexpected and counts.get("torch.float16",0)>0,
          f"Unexpected decoder precision, inspect before search: {unexpected[:4]}")
    info["decoder_parameter_dtypes"] = counts
    refs = tokenize({r["id"]:r["captions"] for r in rows})
    def evaluate(mask):
        bits = "".join("1" if b else "0" for b in mask)
        with masked(model, name, mask) as sizes:
            result = run_batches(model, processor, name, root, rows, batch)
        value = cider(refs, result["records"])
        save(output/"candidates"/(bits+".json"), dict(mask=bits, sizes=sizes, cider=value, **result))
        return sizes["parameter_drop"], value
    context = dict(checkpoint=spec.repo+"@"+spec.revision, generation=info,
                   scorer="pycocoevalcap 1.2 PTB CIDEr raw, no scaling",
                   proxy_sha256=digest(root/"manifests"/(group+".json")),
                   code_version=[digest(Path(__file__).with_name(f)) for f in ("search.py","run_search.py")])
    if balanced:
        context["code_version"].append(digest(Path(__file__).with_name("depth_sampling.py")))
    return search(evaluate, output, context=context, blocks=spec.depth, method=method, budget=budget, seed=seed, balanced=balanced)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path("/workspace/caption_data"))
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--group", choices=["proxy", "proxy_alt"], default="proxy")
    parser.add_argument("--method", choices=["random", "nsga2", "sensitivity"], required=True)
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--balanced", action="store_true", help="Use matched depth-stratified starts")
    args = parser.parse_args()
    check(args.batch > 0 and torch.cuda.is_available(), "Requires a positive batch size and CUDA")
    check((args.pilot/"passed.json").is_file(), "Complete the pilot first")
    manifest(args.root, args.group)
    model, processor = load(args.model, "cuda", torch.float16)
    result = run(model, processor, args.model, args.root, args.out, args.pilot,
                 args.batch, args.group, args.method, args.budget, args.seed, args.balanced)
    print(result["unique"], "unique masks evaluated")
