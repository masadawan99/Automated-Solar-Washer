"""Resize sample rooftop test images into assets/demo_rooftop/ (< 1 MB total)."""

from __future__ import annotations

import argparse
import io
import zipfile
from pathlib import Path

from PIL import Image, ImageOps

ALLOWED_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def _save_resized_jpeg(img: Image.Image, dest: Path, max_px: int = 640, quality: int = 82) -> None:
    rgb = ImageOps.exif_transpose(img).convert("RGB")
    rgb.thumbnail((max_px, max_px), Image.Resampling.LANCZOS)
    rgb.save(dest, format="JPEG", quality=quality, optimize=True)


def build_demo_pack(
    out_dir: Path,
    zip_path: Path | None = None,
    src_dir: Path | None = None,
    max_px: int = 640,
    max_total_kb: int = 1024,
) -> list[Path]:
    """Populate out_dir with resized demo JPEG images under max_total_kb."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    if zip_path is not None and zip_path.exists():
        with zipfile.ZipFile(zip_path, "r") as zf:
            for info in sorted(zf.infolist(), key=lambda x: x.filename):
                if info.is_dir() or Path(info.filename).suffix.lower() not in ALLOWED_EXTS:
                    continue
                if Path(info.filename).name.startswith(".") or "__MACOSX" in info.filename:
                    continue
                with Image.open(io.BytesIO(zf.read(info))) as im:
                    dest = out_dir / (Path(info.filename).stem + ".jpg")
                    _save_resized_jpeg(im, dest, max_px=max_px)
                    written.append(dest)
    elif src_dir is not None and src_dir.exists():
        for src in sorted(src_dir.rglob("*")):
            if src.is_file() and src.suffix.lower() in ALLOWED_EXTS:
                with Image.open(src) as im:
                    dest = out_dir / f"{src.stem}.jpg"
                    _save_resized_jpeg(im, dest, max_px=max_px)
                    written.append(dest)
    else:
        raise FileNotFoundError("Provide an existing --zip or --src-dir path.")

    total_kb = sum(p.stat().st_size for p in written) / 1024.0
    print(f"Wrote {len(written)} demo images to {out_dir} ({total_kb:.1f} KB total).")
    if total_kb > max_total_kb:
        raise RuntimeError(f"Demo pack exceeded {max_total_kb} KB limit ({total_kb:.1f} KB).")
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, default=Path("models/demo_rooftop.zip"))
    parser.add_argument("--src-dir", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=Path("assets/demo_rooftop"))
    args = parser.parse_args()
    build_demo_pack(out_dir=args.out, zip_path=args.zip, src_dir=args.src_dir)


if __name__ == "__main__":
    main()
