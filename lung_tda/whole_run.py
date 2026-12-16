"""Create lossless copies of the normalized grayscale inputs and a screening audit."""
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image

from .data import image_hash, write_csv
from .preprocessing import read_image
from .segmentation import ScanRejected
from .whole import whole_input


def export_whole_images(rows, output):
    records = []
    for row in rows:
        source = Path(row["path"])
        if image_hash(source) != row["content_sha256"]:
            raise ValueError(f"Source changed since indexing: {source}")
        image = read_image(source)
        record = {"path": str(source), "label": row["label"], "split": row["split"],
                  "width": image.shape[1], "height": image.shape[0], "status": "accepted",
                  "route": "whole_slice", "output": "", "pixel_hash": ""}
        try:
            values = whole_input(image)
        except ScanRejected as exc:
            record.update(status=exc.status, route="excluded")
        else:
            # 8-bit preview of the normalized floating-point feature input.
            pixels = np.rint(255 * values).astype(np.uint8)
            dest = output / "images" / row["split"] / row["label"] / (row["content_sha256"] + ".png")
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                Image.fromarray(pixels).save(dest)
            if not np.array_equal(read_image(dest), pixels):
                raise ValueError(f"Preview verification failed at {dest}")
            record.update(output=dest.relative_to(output).as_posix(),
                          pixel_hash=hashlib.sha256(pixels.tobytes()).hexdigest())
        records.append(record)
    write_csv(output / "quality_audit.csv", records)
    return records
