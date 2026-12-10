"""Export ppo_v11 safetensors -> ONNX (policy + AE fine/coarse encoders).

Needs the [export] extra (torch, safetensors). Weights download from HF
unless local paths are given.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default=None, help="local latest.safetensors (default: HF download)")
    ap.add_argument("--ae-fine", default=None)
    ap.add_argument("--ae-coarse", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()

    from openfront_ai.config import AE_COARSE_FILE, AE_FINE_FILE, AE_REPO, POLICY_FILE, POLICY_REPO
    from openfront_ai.download import cache_root
    from openfront_ai.policy_onnx import export_all

    if not args.policy:
        from huggingface_hub import hf_hub_download
        cache = str(cache_root() / "hf-cache")
        args.policy = hf_hub_download(POLICY_REPO, POLICY_FILE, cache_dir=cache)
        args.ae_fine = args.ae_fine or hf_hub_download(AE_REPO, AE_FINE_FILE, cache_dir=cache)
        args.ae_coarse = args.ae_coarse or hf_hub_download(AE_REPO, AE_COARSE_FILE, cache_dir=cache)
    paths = export_all(args.policy, args.ae_fine, args.ae_coarse, args.out)
    print(paths)
    if args.verify:
        from openfront_ai.policy_onnx import load_ae_encoder, load_policy, verify_parity
        res = verify_parity(load_policy(args.policy), load_ae_encoder(args.ae_fine, 8),
                            load_ae_encoder(args.ae_coarse, 16), args.out)
        for k, v in res.items():
            print(f"{k}: max abs diff {v:.2e}")
        assert max(res.values()) < 1e-3, res
        print("parity OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
