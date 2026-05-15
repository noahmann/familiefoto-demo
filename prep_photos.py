"""
prep_photos.py — Check (en optioneel fix) input foto's vóór ze de API in gaan.

Gebruik:
    python prep_photos.py --set test-foto-sets/set-1-koppel
    python prep_photos.py --all                    # alle set-* folders
    python prep_photos.py --all --fix              # check + apply fixes

Checks:
- Bestandsformaat (PNG/JPG/JPEG/WEBP)
- Resolutie (> 512px shortest side, < 4096px longest side)
- EXIF-oriëntatie (telefoonfoto's slaan rotatie vaak in metadata op)
- Bestandsgrootte (< 25 MB)
- Extreme aspect ratio's

Met --fix:
- EXIF-rotatie wordt op de pixels zelf toegepast (rotatie-tag verwijderd)
- Foto's > 2048px langste zijde worden naar 2048 herschaald (bespaart kosten)
- Originelen worden vervangen; back-up komt in _backup/ submap
- Bestaande _backup/ wordt niet overschreven (eerste run is bewaard)
"""

import argparse
import shutil
import sys
from pathlib import Path

from PIL import Image, ImageOps

SUPPORTED_EXT = {".png", ".jpg", ".jpeg", ".webp"}
MIN_SHORTEST_SIDE = 512
MAX_LONGEST_SIDE_BEFORE_RESIZE = 2048
HARD_MAX_LONGEST_SIDE = 4096
MAX_FILE_SIZE_BYTES = 25 * 1024 * 1024
SETS_ROOT = Path("test-foto-sets")
SET_PREFIX = "set-"
EXIF_ORIENTATION_TAG = 0x0112


def check_photo(path: Path) -> dict:
    """Diagnose één foto. Returnt dict met info, issues (blokkerend), warnings."""
    info = {
        "path": str(path),
        "filename": path.name,
        "size_mb": round(path.stat().st_size / 1024 / 1024, 2),
        "issues": [],
        "warnings": [],
    }

    if path.suffix.lower() not in SUPPORTED_EXT:
        info["issues"].append(f"Niet-ondersteund formaat: {path.suffix}")
        return info

    if path.stat().st_size > MAX_FILE_SIZE_BYTES:
        info["issues"].append(f"Bestand te groot ({info['size_mb']} MB, max 25 MB)")

    try:
        with Image.open(path) as img:
            info["format"] = img.format
            exif = img.getexif()
            orientation = exif.get(EXIF_ORIENTATION_TAG, 1)
            info["exif_orientation"] = orientation
            info["needs_rotation"] = orientation not in (1, None)

            display_img = ImageOps.exif_transpose(img)
            w, h = display_img.size
            info["width"] = w
            info["height"] = h
            shortest = min(w, h)
            longest = max(w, h)
            info["aspect_ratio"] = round(w / h, 2) if h else 0

            if shortest < MIN_SHORTEST_SIDE:
                info["warnings"].append(
                    f"Lage resolutie ({shortest}px shortest, < {MIN_SHORTEST_SIDE})"
                )
            if longest > HARD_MAX_LONGEST_SIDE:
                info["warnings"].append(
                    f"Erg groot ({longest}px), API kapt mogelijk af"
                )
            elif longest > MAX_LONGEST_SIDE_BEFORE_RESIZE:
                info["warnings"].append(
                    f"Groot ({longest}px), resize bespaart kosten"
                )

            ar = w / h if h else 1
            if ar > 2.5 or ar < 0.4:
                info["warnings"].append(
                    f"Extreme aspect ratio ({info['aspect_ratio']}:1)"
                )

            if info["needs_rotation"]:
                info["warnings"].append(
                    f"EXIF-rotatie aanwezig (orientation={orientation})"
                )

    except Exception as e:
        info["issues"].append(f"Kan niet openen: {e}")

    return info


def fix_photo(path: Path, info: dict, backup_dir: Path) -> tuple[bool, str]:
    """Pas rotatie + resize toe. Backup origineel. Returns (changed, beschrijving)."""
    needs_rotate = info.get("needs_rotation", False)
    longest = max(info.get("width", 0), info.get("height", 0))
    needs_resize = longest > MAX_LONGEST_SIDE_BEFORE_RESIZE

    if not (needs_rotate or needs_resize):
        return False, "geen wijzigingen nodig"

    backup_dir.mkdir(parents=True, exist_ok=True)
    backup_path = backup_dir / path.name
    if not backup_path.exists():
        shutil.copy2(path, backup_path)

    actions = []
    with Image.open(path) as img:
        out = ImageOps.exif_transpose(img)
        if needs_rotate:
            actions.append("rotation applied")

        if max(out.size) > MAX_LONGEST_SIDE_BEFORE_RESIZE:
            scale = MAX_LONGEST_SIDE_BEFORE_RESIZE / max(out.size)
            new_size = (int(out.size[0] * scale), int(out.size[1] * scale))
            out = out.resize(new_size, Image.Resampling.LANCZOS)
            actions.append(f"resized to {new_size[0]}x{new_size[1]}")

        # Strip EXIF on save zodat geen client de oude rotatie herinterpreteert
        if path.suffix.lower() in (".jpg", ".jpeg"):
            out.convert("RGB").save(path, "JPEG", quality=92)
        elif path.suffix.lower() == ".webp":
            out.save(path, "WEBP", quality=92)
        else:
            out.save(path, "PNG")

    return True, ", ".join(actions)


def process_folder(folder: Path, fix: bool) -> dict:
    if not folder.is_dir():
        print(f"  Map bestaat niet: {folder}")
        return {"total": 0, "issues": 0, "warnings": 0, "fixed": 0}

    photos = sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXT
    )
    if not photos:
        print(f"\n  {folder.name}: (leeg)")
        return {"total": 0, "issues": 0, "warnings": 0, "fixed": 0}

    print(f"\n  {folder.name}  ({len(photos)} foto's)")
    print(f"  {'-' * 70}")

    summary = {"total": len(photos), "issues": 0, "warnings": 0, "fixed": 0}
    backup_dir = folder / "_backup"

    for p in photos:
        info = check_photo(p)
        w, h = info.get("width", "?"), info.get("height", "?")
        size_str = f"{w}x{h}"
        rot = " [ROT]" if info.get("needs_rotation") else ""
        line = f"  {p.name:<33} {size_str:>11}{rot:6}  {info['size_mb']:>5.2f} MB"

        if info["issues"]:
            print(f"X {line}")
            for x in info["issues"]:
                print(f"      ERROR: {x}")
            summary["issues"] += len(info["issues"])
        elif info["warnings"]:
            print(f"! {line}")
            for w_ in info["warnings"]:
                print(f"      warning: {w_}")
            summary["warnings"] += len(info["warnings"])
        else:
            print(f"  {line}  OK")

        if fix and not info["issues"]:
            changed, msg = fix_photo(p, info, backup_dir)
            if changed:
                print(f"      fixed: {msg}")
                summary["fixed"] += 1

    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Check (en optioneel fix) input foto's voor de demo."
    )
    grp = parser.add_mutually_exclusive_group(required=True)
    grp.add_argument("--set", dest="set_path",
                     help="Pad naar één set-folder")
    grp.add_argument("--all", action="store_true",
                     help="Alle test-foto-sets/set-* folders")
    parser.add_argument("--fix", action="store_true",
                        help="Pas rotatie + resize toe (origineel naar _backup/)")
    args = parser.parse_args()

    if args.set_path:
        folders = [Path(args.set_path)]
    else:
        if not SETS_ROOT.is_dir():
            print(f"FOUT: {SETS_ROOT} bestaat niet.", file=sys.stderr)
            sys.exit(1)
        folders = sorted(
            p for p in SETS_ROOT.iterdir()
            if p.is_dir() and p.name.startswith(SET_PREFIX)
        )

    grand = {"total": 0, "issues": 0, "warnings": 0, "fixed": 0}
    for folder in folders:
        s = process_folder(folder, fix=args.fix)
        for k in grand:
            grand[k] += s[k]

    print(f"\n{'=' * 70}")
    line = (f"  Totaal: {grand['total']} foto's   "
            f"errors: {grand['issues']}   warnings: {grand['warnings']}")
    if args.fix:
        line += f"   fixed: {grand['fixed']}"
    print(line)
    print(f"{'=' * 70}")

    if grand["issues"] > 0:
        sys.exit(2)


if __name__ == "__main__":
    main()
