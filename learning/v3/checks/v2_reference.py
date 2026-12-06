"""Эталон для сверки движка v3: обучение и оценка кодом learning/v2 без правок.

Запускается только из checks.py. Каталог v2 ставится первым в sys.path, поэтому
имена data / features / models / metrics разрешаются в модули v2, а не v3.
"""

import sys
from pathlib import Path


V2 = Path(__file__).resolve().parents[2] / "v2"
sys.path.insert(0, str(V2))

import evaluate as v2_evaluate  # noqa: E402
import train as v2_train  # noqa: E402


def main(arch, out_dir, seed):
    out_dir = Path(out_dir)
    splits, _, balance_info = v2_train.balanced_rows(arch, True)
    v2_train.train_one(arch, v2_train.ARCHS[arch], splits, seed, v2_train.DEFAULT_EPOCHS,
                       out_dir, balance_info)
    seed_dir = out_dir / f"seed{seed}"
    summary = v2_evaluate.evaluate_model(arch, v2_train.ARCHS[arch],
                                         seed_dir / "model.pt", seed_dir)
    print(f"v2 {arch} seed {seed}: порог {summary['operating_threshold']}, "
          f"F1 val/test {summary['val']['f1']:.6f}/{summary['test']['f1']:.6f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
