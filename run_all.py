"""Run the whole experiment: learning-rate search first, then the final runs.

If it stops, run the same command again. Finished runs are not repeated.
"""

import argparse
from functools import partial

import torch

from experiment import SEEDS, SIZES, STEPS, estimate_hours, run_grid
from train import load_eurosat, train_model


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data", help="where EuroSAT is stored")
    parser.add_argument("--out-dir", help="default: results, or results_smoke with --smoke")
    parser.add_argument("--device", default="cuda", help="cuda, cuda:1, or cpu")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--steps", type=int, default=STEPS, help="training steps per run")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--no-amp", action="store_true", help="turn off mixed precision")
    parser.add_argument("--smoke", action="store_true", help="tiny version, to test the code")
    return parser.parse_args()


def select_device(name):
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit(
            f"PyTorch {torch.__version__} cannot use the GPU. On Windows, a plain "
            "'pip install torch' installs a CPU-only version. Get the CUDA install "
            "command from https://pytorch.org/get-started/locally/"
        )
    return torch.device(name)


def main():
    args = parse_args()
    device = select_device(args.device)
    torch.backends.cudnn.benchmark = True

    sizes, seeds, steps = SIZES, args.seeds, args.steps
    eval_every = max(1, steps // 20)
    if args.smoke:
        sizes, seeds, steps, eval_every = (10, 50), [0], 50, 25
    out_dir = args.out_dir or ("results_smoke" if args.smoke else "results")
    settings = {
        "steps": steps,
        "eval_every": eval_every,
        "batch_size": args.batch_size,
        "image_size": args.image_size,
        "amp": device.type == "cuda" and not args.no_amp,
    }

    dataset = load_eurosat(args.data_dir)
    train_fn = partial(train_model, dataset=dataset, device=device)
    results = run_grid(train_fn, settings, sizes, seeds, out_dir)

    diverged = sum(result["diverged"] for result in results)
    print(f"\nAll {len(results)} runs are finished. Diverged: {diverged}.")
    if args.smoke:
        print(f"Rough training time for the full experiment: {estimate_hours(results):.1f} hours")
    print(f"Next: python analyze.py --out-dir {out_dir}")


if __name__ == "__main__":
    main()
