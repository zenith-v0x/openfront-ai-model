"""openfront-ai CLI: export | harness | play (delegates play to the
headless client's own CLI with --strategy onnx-ai injected)."""
from __future__ import annotations

import argparse
import sys


def main(argv=None):
    ap = argparse.ArgumentParser(prog="openfront-ai")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("export", help="download HF safetensors and export ONNX (needs .[export])")
    p.add_argument("--out", default=None, help="output dir (default ~/.cache/openfront-ai-model/onnx)")
    p.add_argument("--policy-repo", default=None)
    p.add_argument("--ae-repo", default=None)
    p.add_argument("--verify", action="store_true", help="torch vs onnxruntime parity check")

    p = sub.add_parser("harness", help="feed a recorded/synthetic obs through the full pipeline")
    p.add_argument("--model-path", required=True, help="dir with the 3 ONNX files")
    p.add_argument("--obs-json", default=None, help="rl_obs dict JSON (default: sidecar dev game)")
    p.add_argument("--decisions", type=int, default=20)
    p.add_argument("--greedy", action="store_true")

    sub.add_parser("play", help="all args passed to openfront_client.cli with --strategy onnx-ai")

    args = ap.parse_args(argv)
    if args.cmd == "export":
        from .download import cache_root
        from .policy_onnx import export_all, load_ae_encoder, load_policy, verify_parity
        from .config import AE_COARSE_FILE, AE_FINE_FILE, AE_REPO, POLICY_FILE, POLICY_REPO

        try:
            from huggingface_hub import hf_hub_download
        except ImportError:
            print("huggingface_hub missing: pip install -e '.[export]'", file=sys.stderr)
            return 2
        root = cache_root()
        cache = str(root / "hf-cache")
        policy = hf_hub_download(args.policy_repo or POLICY_REPO, POLICY_FILE, cache_dir=cache)
        ae_f = hf_hub_download(args.ae_repo or AE_REPO, AE_FINE_FILE, cache_dir=cache)
        ae_c = hf_hub_download(args.ae_repo or AE_REPO, AE_COARSE_FILE, cache_dir=cache)
        out = args.out or str(root / "onnx")
        paths = export_all(policy, ae_f, ae_c, out)
        print(paths)
        if args.verify:
            pol = load_policy(policy)
            a8 = load_ae_encoder(ae_f, 8)
            a16 = load_ae_encoder(ae_c, 16)
            res = verify_parity(pol, a8, a16, out)
            for k, v in res.items():
                print(f"{k}: max abs diff {v:.2e}")
            bad = {k: v for k, v in res.items() if v >= 1e-3}
            if bad:
                print(f"PARITY FAILED: {bad}", file=sys.stderr)
                return 1
            print("parity OK (<1e-3)")
        return 0

    if args.cmd == "harness":
        from .harness import run_harness
        return run_harness(args)

    if args.cmd == "play":
        rest = list(sys.argv[sys.argv.index("play") + 1:]) if argv is None else list(argv[1:])
        from openfront_client.cli import main as client_main
        return _play(rest, client_main)
    return 2


def _play(rest, client_main):
    # caller supplies the real subcommand as first arg (join/create ...)
    if not rest or rest[0] not in ("join", "create"):
        print("usage: openfront-ai play {join|create} ... (flags forwarded)", file=sys.stderr)
        return 2
    return client_main([rest[0], "--strategy", "onnx-ai", *rest[1:]])


if __name__ == "__main__":
    raise SystemExit(main())
