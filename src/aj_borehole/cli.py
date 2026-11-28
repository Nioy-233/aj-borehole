"""Command-line reconstruction of a decoded AJ video segment."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep

import cv2
import numpy as np

from . import __version__
from .pipeline import DEFAULT_SELECTION, SUPPORTED_VARIANTS, decode_section, encode_png, reconstruct_frames


def file_hash(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def code_hashes():
    package = Path(__file__).resolve().parent
    return {path.name: file_hash(path) for path in sorted(package.glob("*.py"))}


_LOADED_CODE = code_hashes()


def json_value(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Unexpected report value {type(value)!r}")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False, default=json_value) + "\n",
                    encoding="utf-8")


def contents(path):
    return {item.relative_to(path): file_hash(item) for item in path.rglob("*") if item.is_file()}


def publish(stage, target):
    """Keep published versions immutable and the manifest last during recovery."""
    expected = contents(stage)
    for delay in (0, 0.1, 0.3, 0.6, 1.2):
        if delay:
            sleep(delay)
        if target.exists():
            break
        try:
            stage.rename(target)
            return
        except (FileExistsError, PermissionError):
            continue
    manifest = Path("reconstruction.json")
    target.mkdir(exist_ok=True)
    prior = contents(target)
    if prior == expected:
        return
    if manifest in prior or any(expected.get(key) != value for key, value in prior.items()):
        raise FileExistsError(f"Existing result has different contents: {target}")
    for relative in sorted(expected, key=lambda key: (key == manifest, key)):
        if relative in prior:
            continue
        path = target / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with path.open("xb") as destination:
                destination.write((stage / relative).read_bytes())
        except FileExistsError:
            if file_hash(path) != expected[relative]:
                raise
    if contents(target) != expected:
        raise OSError(f"Result verification failed: {target}")


def run_section(video, out, variants=("FULL",), *, name=None, selection=DEFAULT_SELECTION, save_strips=False):
    video, out = Path(video), Path(out)
    if code_hashes() != _LOADED_CODE:
        raise RuntimeError("Code changed after this process started. Restart the reconstruction.")
    if name is not None and (name in {".", ".."} or Path(name).name != name):
        raise ValueError("The output name must be a single directory component.")
    provenance = dict(version=__version__, selection=selection, source=video.name,
                      source_sha256=file_hash(video), variants=list(variants),
                      opencv=cv2.__version__, numpy=np.__version__, source_code=_LOADED_CODE,
                      save_strips=save_strips)
    fingerprint = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
    root = out / (name or video.stem)
    root.mkdir(parents=True, exist_ok=True)
    target = root / fingerprint[:16]
    fps, frames = decode_section(video)
    if not np.isfinite(fps) or fps <= 0:
        raise OSError(f"Cannot read the frame rate of {video}")
    if file_hash(video) != provenance["source_sha256"]:
        raise OSError(f"Source changed during decoding: {video}")
    evidence, blocks = reconstruct_frames(frames, variants, selection=selection)
    if code_hashes() != _LOADED_CODE:
        raise RuntimeError("Code changed during reconstruction. Restart to produce a verifiable result.")
    report = dict(provenance, fps=fps, frame_count=len(frames), frame_assessments=evidence,
                  status="observed" if blocks else "no_observed_wall", blocks=[])
    with TemporaryDirectory(dir=root) as temporary:
        stage = Path(temporary) / "result"
        stage.mkdir()
        for block in blocks:
            start, end = block["frame_span"]
            path = f"frames_{start:06d}_{end:06d}"
            block_record = dict(path=path, frame_span=[start, end], frames=block["frames"],
                                radius_bounds=block["radius_bounds"], keyframes=block["keyframes"], methods={})
            report["blocks"].append(block_record)
            for variant, result in block["methods"].items():
                directory = stage / path / variant
                directory.mkdir(parents=True)
                encode_png(directory / "pano.png", result["pano"])
                encode_png(directory / "mask.png", (result["pmask"] > 0.5).astype(np.uint8) * 255)
                block_record["methods"][variant] = result["stats"]
                write_json(directory / "seams.json", result["seams"])
            if save_strips:
                np.savez_compressed(stage / path / "strips.npz",
                                    frames=np.asarray(block["frames"]), strips=np.stack(block["strips"]),
                                    masks=np.stack(block["masks"]))
        write_json(stage / "reconstruction.json", report)
        publish(stage, target)
    return target


def main(argv=None):
    parser = argparse.ArgumentParser(description="Purely visual cylindrical borehole reconstruction")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    reconstruction = commands.add_parser("reconstruct", help="Run the pipeline on one video segment")
    reconstruction.add_argument("video", type=Path)
    reconstruction.add_argument("--out", required=True, type=Path, help="Root directory for the run")
    reconstruction.add_argument("--variants", default="FULL",
                                help="Comma-separated variants: " + ", ".join(SUPPORTED_VARIANTS))
    reconstruction.add_argument("--selection", choices=["common", "pairwise"], default=DEFAULT_SELECTION,
                                help="Selection algorithm (default: common)")
    reconstruction.add_argument("--save-strips", action="store_true", help="Also save sampled strips and masks")
    args = parser.parse_args(argv)
    variants = tuple(name.strip() for name in args.variants.split(","))
    if len(variants) != len(set(variants)) or any(name not in SUPPORTED_VARIANTS for name in variants):
        reconstruction.error("Supply distinct supported variants.")
    if "X26" in variants and args.selection != "pairwise":
        reconstruction.error("X26 is available with --selection pairwise.")
    cv2.setNumThreads(1)
    target = run_section(args.video, args.out, variants, selection=args.selection, save_strips=args.save_strips)
    print(target)
    return 0
