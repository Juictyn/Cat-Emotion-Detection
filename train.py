"""Compatibility entry point for python train.py."""

from scripts.train import parse_args, run_training


if __name__ == "__main__":
    run_training(parse_args())
