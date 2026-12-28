"""Classical reconstruction and analytical state metrics for an image directory."""
import argparse
import csv
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from jqpie.analysis import fidelities
from jqpie.classical import ORDER, blocks, grayscale, pixels, reconstruct, transform
from jqpie.metrics import psnr, ssim

EXTENSIONS = {".png", ".tif", ".tiff", ".jpg", ".jpeg", ".bmp"}
LEVELS = (2, 3, 4, 5)


def save(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def identify(path, name):
    return dict(file=name, sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def evaluate(path, name, scratch):
    import jpeglib

    a = grayscale(path)
    h, w = a.shape
    padded = np.pad(a, ((0, -h % 8), (0, -w % 8)), mode="edge")
    Image.fromarray(padded).save(scratch, format="JPEG", quality=50,
                                 progressive=False, optimize=False)
    with Image.open(scratch) as decoded:
        jpeg = np.array(decoded)[:h, :w]
        table = decoded.quantization[0]
    # Count the actual luminance coefficients stored by the JPEG encoder.
    quantized = jpeglib.read_dct(str(scratch)).Y.reshape(-1, 64)
    if quantized.size != padded.size:
        raise ValueError(f"Unexpected JPEG block count for {name}")
    counts = np.count_nonzero(quantized, axis=0)[ORDER]
    nq = int(counts.sum())
    freq = dict(file=name, blocks=len(quantized),
                **{f"k{i}": c/len(quantized) for i, c in enumerate(counts)})
    jp, js = psnr(a, jpeg), ssim(a, jpeg)
    z = transform(blocks(a))
    scores = fidelities(z)
    rows = []
    for r in LEVELS:
        kept = z[:, :2**r]
        nr = int(np.count_nonzero(np.abs(kept) > 1e-10))
        image = pixels(reconstruct(kept), a.shape)
        p, s = psnr(a, image), ssim(a, image)
        dp = p-jp if np.isfinite(p) or np.isfinite(jp) else np.nan
        ds = s-js
        discarded = z[:, 2**r:]
        loss = np.sum(discarded**2) / np.sum(z**2)
        np.testing.assert_allclose(scores[r], 1-loss, atol=1e-10, rtol=0)
        rows.append(dict(dataset=Path(name).parent.name, file=name, height=h, width=w,
                         r=r, K=2**r, N_B=padded.size, N_Q=nq, positions=kept.size,
                         N_r=nr, CR_JPEG=padded.size/nq if nq else np.nan,
                         CR_JQPIE=64/(2**r), jpeg_nonzero_fraction=nq/padded.size,
                         jqpie_to_jpeg_nonzero_ratio=nr/nq if nq else np.nan,
                         JPEG_PSNR=jp, JPEG_SSIM=js, JQPIE_PSNR=p, JQPIE_SSIM=s,
                         delta_PSNR=dp, delta_SSIM=ds, fidelity=scores[r],
                         infidelity=loss, trace_distance=np.sqrt(loss),
                         within_tolerance=bool(dp >= -0.5 and ds >= -0.01),
                         both_nonworse=bool(dp >= 0 and ds >= 0)))
    return rows, freq, table


def run(root, out, names=None):
    reference = Path(__file__).resolve().parents[1]/"results"/"reference"
    if out.resolve().is_relative_to(reference):
        raise ValueError("Choose an output folder outside results/reference")
    if names is None:
        names = sorted(p.relative_to(root).as_posix() for p in root.rglob("*")
                       if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if not names:
        raise ValueError(f"No images found under {root}")
    out.mkdir(exist_ok=True, parents=True)
    records, distributions = [], []
    with TemporaryDirectory() as tmp:
        for i, name in enumerate(names, 1):
            rows, freq, table = evaluate(root/name, name, Path(tmp)/"baseline.jpg")
            records.extend(rows)
            distributions.append(freq)
            if i % 10 == 0 or i == len(names):
                print(f"Evaluated {i}/{len(names)} images", flush=True)
    save(out/"per_image.csv", records)
    save(out/"nonzero_frequency.csv", distributions)
    return records, table


if __name__ == "__main__":
    from reports import report
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("results/sample"))
    args = parser.parse_args()
    records, table = run(args.data, args.out)
    report(records, table, args.out)
