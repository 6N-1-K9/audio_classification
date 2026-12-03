"""Оценка CRNN на val и test — та же схема, что у 2D CNN (evaluate_cnn2d.py).

Отличается только моделью и путями по умолчанию.

Запуск: evaluate_crnn.py [--checkpoint crnn_baseline.pt] [--output rnn/baseline]
"""

import argparse
from pathlib import Path

from evaluate_cnn2d import evaluate
from model_crnn import DroneCRNN


HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=HERE / "crnn_baseline.pt")
    parser.add_argument("--output", type=Path, default=HERE / "rnn" / "baseline")
    args = parser.parse_args()
    evaluate(args.checkpoint, args.output, model_class=DroneCRNN)


if __name__ == "__main__":
    main()
