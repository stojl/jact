"""Regenerate the numerical split fixture with xgboost-cpu==3.4.1."""

import json
from pathlib import Path

import numpy as np
import xgboost as xgb


def fit(rounds=2):
    rng = np.random.default_rng(42)
    rows = rng.uniform(0, 3, (2048, 3)).astype(np.float32)
    rows[::11, 0] = np.nan
    score, duration, age = rows.T
    policy = score > 1
    late = duration > 1.5
    mature = age > 2
    params = dict(
        objective="reg:squarederror",
        base_score=0,
        tree_method="hist",
        max_depth=2,
        learning_rate=1.2 / rounds,
        seed=7,
        nthread=1,
    )
    model = None
    # Fit successive rounds on distinct subsets of the three features.
    # The final rounds require interactions across all three sampling axes.
    for columns, target in [
        ([0], 0.4 * policy),
        ([1], -0.3 * late),
        ([2], 0.2 * mature),
        ([0, 1, 2], 0.5 * (policy ^ late) - 0.4 * (mature & late)),
    ]:
        data = np.full_like(rows, np.nan)
        data[:, columns] = rows[:, columns]
        batch = xgb.DMatrix(data, label=target, nthread=1)
        model = xgb.train(params, batch, num_boost_round=rounds, xgb_model=model)

    assert model is not None
    probes = rows[:16].tolist()

    def encode(node):
        if "leaf" in node:
            return node["leaf"]
        feature = int(node["split"][1:])
        split = np.float32(node["split_condition"])
        for value in (
            np.nextafter(split, -np.inf, dtype=np.float32),
            split,
            np.nextafter(split, np.inf, dtype=np.float32),
            np.nan,
        ):
            row = [1.0, 1.0, 1.0]
            row[feature] = float(value)
            probes.append(row)
        yes, no = node["children"]
        assert (yes["nodeid"], no["nodeid"]) == (node["yes"], node["no"])
        return [
            feature,
            float(split),
            node["missing"] == node["yes"],
            encode(yes),
            encode(no),
        ]

    trees = [encode(json.loads(s)) for s in model.get_dump(dump_format="json")]
    scores = model.inplace_predict(np.asarray(probes, dtype=np.float32))
    return dict(
        version=xgb.__version__,
        trees=trees,
        probes=[
            [[None if np.isnan(v) else v for v in row], float(score)]
            for row, score in zip(probes, scores, strict=True)
        ],
    )


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[1] / "tests/data/trees.json"
    path.write_text(json.dumps(fit(), allow_nan=False) + "\n")
    path.with_name("trees80.json").write_text(
        json.dumps(fit(20), allow_nan=False) + "\n"
    )
