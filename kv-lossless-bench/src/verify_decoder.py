"""Validate standalone GPU decoding against original saved BF16 KV bits."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from zipserv_encoder import encode
from zipserv_decoder import allocate, decode_out


def inputs(source, calibration, sample, layers, heads, tokens):
    if not (source / "COMPLETE").is_file():
        raise ValueError("Experiment A input is incomplete")
    meta = json.loads((source / sample / "sample.json").read_text())
    if meta["split"] != "evaluation":
        raise ValueError("Benchmark input must be from the evaluation split")
    starts = json.loads(calibration.read_text())
    cases = []
    for layer in layers:
        for kind in ("K", "V"):
            name = f"layer_{layer:02d}_{kind}"
            path = source / sample / f"{name}.npy"
            bits = np.load(path, mmap_mode="r")
            if bits.dtype != np.uint16 or bits.ndim != 3 or bits.shape[2] % 64:
                raise ValueError(f"Unsupported input: {path}")
            if bits.shape[1] != meta["prefill_tokens"] + meta["decode_tokens"]:
                raise ValueError(f"Token boundary does not match input: {path}")
            start = starts[name]
            if not isinstance(start, int) or not 0 <= start <= 249:
                raise ValueError(f"Invalid calibration interval: {name}")
            for head in heads:
                if not 0 <= head < bits.shape[0]:
                    raise ValueError(f"Invalid head: {head}")
                regions = [("prefill", 0, n) for n in tokens]
                regions.append(("decode_completed", meta["prefill_tokens"], meta["decode_tokens"]))
                for phase, begin, count in regions:
                    limit = meta["prefill_tokens"] if phase == "prefill" else bits.shape[1] - begin
                    if count <= 0 or count % 64 or count > limit:
                        raise ValueError(f"Unsupported region: {phase}, {count} tokens")
                    cases.append(dict(case_id=f"{sample}_{name}_h{head}_{phase}_{count}",
                        sample=sample, layer=layer, kind=kind, head=head, phase=phase,
                        tokens=count, head_dim=bits.shape[2], token_begin=begin,
                        start=start, path=str(path.resolve())))
    return cases


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--calibration", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True, help="New correctness JSON file")
    p.add_argument("--sample", default="eval_wiki_000")
    p.add_argument("--layers", type=int, nargs="+", default=list(range(32)))
    p.add_argument("--heads", type=int, nargs="+", default=[0])
    p.add_argument("--tokens", type=int, nargs="+", default=[64, 128, 512, 2048])
    args = p.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device unavailable; validation cannot be skipped")
    cases = inputs(args.input, args.calibration, args.sample, args.layers, args.heads, args.tokens)
    results = []
    for case in cases:
        disk = np.load(case["path"], mmap_mode="r")
        begin = case["token_begin"]
        bits = np.array(disk[case["head"], begin:begin+case["tokens"]], copy=True)
        compressed = encode(torch.from_numpy(bits).cuda(), case["start"])
        output = allocate(compressed, torch.uint16)
        decode_out(compressed, output)
        np.testing.assert_array_equal(output.cpu().numpy(), bits, err_msg=case["case_id"])
        results.append(dict(**case, verified=True, input_sha256=hashlib.sha256(bits.tobytes()).hexdigest()))
        print(f"PASS {case['case_id']}", flush=True)
    with args.output.open("x") as f:
        json.dump(dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
                       input=str(args.input.resolve()), calibration=str(args.calibration.resolve()),
                       cases=results), f, indent=2)
        f.write("\n")
    print(f"PASS: {len(results)} real KV cases, exact GPU encode/decode bit round trips", flush=True)


if __name__ == "__main__":
    main()
