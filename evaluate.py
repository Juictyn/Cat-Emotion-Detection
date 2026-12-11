"""Entry point for evaluating a saved checkpoint on the test split."""

from scripts.evaluate import parse_args, run_evaluation


if __name__ == "__main__":
    run_evaluation(parse_args())
