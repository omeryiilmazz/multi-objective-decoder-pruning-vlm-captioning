"""InstructBLIP search worker with a recorded extension for undecodable sequences.

Keep original generated IDs in candidate JSON. A sequence that would otherwise
abort decoding due to an unassigned T5 output ID counts as an empty prediction.
The same rule applies across masks, methods, seeds and proxies.
"""
import json


def install_decode_policy(processor, output_size):
    tokenizer = processor.tokenizer
    original = processor.batch_decode
    known = set(tokenizer.get_vocab().values()) | set(tokenizer.all_special_ids)
    piece_count = tokenizer.sp_model.get_piece_size()

    def decode(ids, **kwargs):
        try:
            return original(ids, **kwargs)
        except IndexError as exc:
            if "piece id is out of range" not in str(exc).lower():
                raise
        texts = []
        for i, row in enumerate(ids.tolist()):
            try:
                text, = original([row], **kwargs)
            except IndexError as exc:
                unknown = sorted(set(row) - known)
                if ("piece id is out of range" not in str(exc).lower() or not unknown
                        or any(t < piece_count or t >= output_size for t in unknown)
                        or any(t < 0 or t >= output_size for t in row)):
                    raise
                print("UNDECODABLE_T5", json.dumps(dict(batch_row=i, ids=unknown,
                      output_size=output_size, tokens=row)), flush=True)
                text = ""
            texts.append(text)
        return texts

    processor.batch_decode = decode


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    import torch
    from run_search import check, manifest, load, run
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["instructblip"])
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
    install_decode_policy(processor, model.language_model.get_output_embeddings().weight.shape[0])
    result = run(model, processor, args.model, args.root, args.out, args.pilot,
                 args.batch, args.group, args.method, args.budget, args.seed, args.balanced)
    print(result["unique"], "unique masks evaluated")
