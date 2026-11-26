"""List or download hpBRDF material files from Hugging Face.

    python download_hpbrdf.py --list
    python download_hpbrdf.py --material "Red rough plastic"                      # v2, inpainted (13 GB)
    python download_hpbrdf.py --material "Red rough plastic" --variant measured   # v2, measured bins only
    python download_hpbrdf.py --material "Red rough plastic" --version v1         # the 2025 release

Layout of the dataset repository (files are stored locally under the same paths, in ``--output-dir``):

    v2/inpainted/<Material>.hpbrdf    corrected calibration, gaps filled (render with these)
    v2/measured/<Material>.hpbrdf     corrected calibration, measured bins only (NaN elsewhere)
    v1/<Material>.hpbrdf              the tables released with the paper in 2025
"""
import argparse
import sys
from pathlib import Path, PurePosixPath
from typing import Sequence

from huggingface_hub import HfApi, hf_hub_download, snapshot_download

DATASET_REPO_ID = "yunseongmoon/Hyperspectral-Polarimetric-BRDF"
DATASET_REPO_TYPE = "dataset"
MATERIAL_SUFFIX = ".hpbrdf"
DEFAULT_OUTPUT_DIR = Path("data")
VARIANTS = {"v1": (None,), "v2": ("inpainted", "measured")}


def remote_folder(version: str, variant: str | None) -> PurePosixPath:
    if version == "v1":
        if variant not in (None, "inpainted"):
            raise ValueError("v1 has no measured-only tables; they are new in v2")
        return PurePosixPath("v1")
    return PurePosixPath(version) / (variant or "inpainted")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="List or download hyperspectral polarimetric BRDF materials from Hugging Face.")
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--list", action="store_true", help="List remote .hpbrdf materials without downloading.")
    selection.add_argument("--all", action="store_true", help="Download every material of the chosen version and variant (~182 GB).")
    selection.add_argument("--material", action="extend", nargs="+", metavar="NAME",
                           help="Download one or more materials by filename or basename. Pass multiple names after one flag or repeat the flag.")
    parser.add_argument("--version", choices=sorted(VARIANTS), default="v2", help="Dataset version. Default: %(default)s")
    parser.add_argument("--variant", choices=("inpainted", "measured"), default=None,
                        help="v2 only: 'inpainted' (default, for rendering) or 'measured' (measured bins only, NaN elsewhere).")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Directory where downloaded files will be stored. Default: %(default)s")
    return parser


def fetch_available_materials(folder: PurePosixPath) -> list[str]:
    repo_files = HfApi().list_repo_files(repo_id=DATASET_REPO_ID, repo_type=DATASET_REPO_TYPE)
    return sorted(
        (PurePosixPath(p).name for p in repo_files if PurePosixPath(p).parent == folder and PurePosixPath(p).suffix.casefold() == MATERIAL_SUFFIX),
        key=str.casefold,
    )


def resolve_folder(version: str, variant: str | None) -> tuple[PurePosixPath, list[str]]:
    """Folder of the chosen tables in the dataset repository and the materials in it."""
    folder = remote_folder(version, variant)
    materials = fetch_available_materials(folder)
    if not materials and version == "v1":                 # the 2025 release was first published at the top of the repository
        folder = PurePosixPath(".")
        materials = fetch_available_materials(folder)
    if not materials:
        raise ValueError(f"No {MATERIAL_SUFFIX} files found in {DATASET_REPO_ID}/{remote_folder(version, variant)}")
    return folder, materials


def normalize_material_names(requested: Sequence[str], available: Sequence[str]) -> list[str]:
    available_by_name = {name.casefold(): name for name in available}
    normalized: list[str] = []
    missing: list[str] = []
    for item in requested:
        candidate = item.strip()
        if not candidate:
            continue
        if not candidate.casefold().endswith(MATERIAL_SUFFIX):
            candidate = f"{candidate}{MATERIAL_SUFFIX}"
        resolved = available_by_name.get(candidate.casefold())
        if resolved is None:
            missing.append(item)
        elif resolved not in normalized:
            normalized.append(resolved)
    if missing:
        available_text = "\n".join(f"  - {name}" for name in available)
        raise ValueError(f"Unknown material name(s): {', '.join(missing)}\nAvailable materials:\n{available_text}")
    return normalized


def download_selected_materials(folder: PurePosixPath, materials: Sequence[str], output_dir: Path) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    downloaded: list[Path] = []
    for material in materials:
        print(f"Downloading {folder / material}...")
        local_path = Path(hf_hub_download(repo_id=DATASET_REPO_ID, filename=(folder / material).as_posix(), repo_type=DATASET_REPO_TYPE, local_dir=output_dir))
        downloaded.append(local_path)
        print(f"Saved to {local_path}")
    return downloaded


def download_full_dataset(folder: PurePosixPath, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    snapshot_path = Path(snapshot_download(repo_id=DATASET_REPO_ID, repo_type=DATASET_REPO_TYPE, local_dir=output_dir,
                                           allow_patterns=[f"*{MATERIAL_SUFFIX}" if str(folder) == "." else f"{folder.as_posix()}/*{MATERIAL_SUFFIX}"]))
    print(f"Downloaded {folder} to {snapshot_path}")
    return snapshot_path


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        folder, available = resolve_folder(args.version, args.variant)
        if args.list:
            print(f"Available materials in {DATASET_REPO_ID if str(folder) == '.' else f'{DATASET_REPO_ID}/{folder}'}:")
            print("\n".join(f"{index}. {material}" for index, material in enumerate(available, start=1)))
            return 0
        if args.all:
            download_full_dataset(folder, args.output_dir)
            return 0
        selected = normalize_material_names(args.material or [], available)
        download_selected_materials(folder, selected, args.output_dir)
        return 0
    except ValueError as exc:
        parser.error(str(exc))
    except OSError as exc:
        print(f"Download failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
