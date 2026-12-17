"""Compare the deployed JavaScript engine to private notebook outputs, without network access."""
import json
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lung_tda.data import LABELS
from lung_tda.paper_study import read_rows
from lung_tda.preprocessing import read_image


def verify_samples(audit):
    """Check public examples against the private split without exporting the manifest."""
    from hashlib import sha256

    folder = ROOT / "docs/samples"
    assert {p.name for p in folder.iterdir()} == {f"{label}.jpg" for label in LABELS}
    for label in LABELS:
        pixels = read_image(folder / f"{label}.jpg")
        assert pixels.shape == (512, 512)
        digest = sha256(pixels.tobytes()).hexdigest()
        matches = [row for row in audit if row["pixel_hash"] == digest]
        assert matches and all(row["label"] == label and row["status"] == "accepted"
                               and row["split"] == "test" for row in matches), label


def verify():
    out = ROOT / "runs/paper_comparison"
    audit = read_rows(out / "audit.csv")
    verify_samples(audit)
    rows = [r for r in audit if r["status"] == "accepted" and r["split"] == "test"]
    expected = {}
    for r in read_rows(out / "holdout_predictions.csv") + read_rows(out / "entropy_predictions.csv"):
        key = r["method"] + "|" + r["classifier"]
        expected.setdefault(key, []).append(r)
    assert len(expected) == 38 and rows
    assert all(len(group) == len(rows) for group in expected.values())
    worst = 0
    engine = Path(__file__).with_name("predict.cjs")
    with subprocess.Popen(["node", str(engine)], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as node:
        try:
            for i, row in enumerate(rows):
                gray = read_image(row["path"])
                node.stdin.write(struct.pack("<II", gray.shape[1], gray.shape[0]))
                node.stdin.write(gray.tobytes())
                node.stdin.flush()
                values = json.loads(node.stdout.readline())
                assert values.keys() == expected.keys()
                for key, prob in values.items():
                    r = expected[key][i]
                    assert r["pixel_hash"] == row["pixel_hash"] and r["image"] == Path(row["path"]).name
                    reference = np.array([float(r[c]) for c in LABELS])
                    assert np.argmax(prob) == reference.argmax(), (i, key)
                    np.testing.assert_allclose(prob, reference, atol=1e-5, rtol=0, err_msg=f"{i}, {key}")
                    worst = max(worst, np.max(np.abs(reference - prob)))
                if (i + 1) % 10 == 0:
                    print(f"Checked {i+1}/{len(rows)} images", flush=True)
        finally:
            node.stdin.close()
        assert node.wait() == 0
    print(f"Matched {len(rows) * len(expected)} labels. Largest probability difference {worst:.8g}")


if __name__ == "__main__":
    verify()
