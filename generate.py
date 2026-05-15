"""
generate.py — CLI entry point voor de family-photo generator.

Gebruik:
    # Eén portret + preset
    python generate.py --portrait foto.jpg --preset 80s_glam

    # Meerdere portretten via flag
    python generate.py --portrait p1.jpg --portrait p2.jpg --preset 80s_glam

    # Hele folder als portretten
    python generate.py --portraits-dir test-foto-sets/set-1-koppel --preset royal_oil

    # Met 1 of meerdere style references
    python generate.py --portrait p1.jpg --preset 80s_glam ^
        --style-ref refs/80s.jpg "use this lighting and color palette"

    # Custom prompt (geen preset)
    python generate.py --portrait p1.jpg --custom "make us look like astronauts on Mars"

    # 4 variaties tegelijk
    python generate.py --portrait p1.jpg --preset 80s_glam --n 4

    # Dry-run: toon de compiled prompt zonder API-call
    python generate.py --portrait p1.jpg --preset 80s_glam --dry-run
"""

import argparse
import sys
from pathlib import Path

from openai import OpenAIError

from pipeline import (
    analyze_portrait,
    analyze_style_reference,
    compile_master_prompt,
    generate_images,
    save_result,
)
from presets import PRESETS

SUPPORTED_EXT = {".jpg", ".jpeg", ".png", ".webp"}


def collect_portraits(args) -> list[str]:
    """Verzamel portret-paden uit --portrait en/of --portraits-dir."""
    paths: list[str] = list(args.portrait or [])
    if args.portraits_dir:
        d = Path(args.portraits_dir)
        if not d.is_dir():
            sys.exit(f"FOUT: portraits-dir bestaat niet: {d}")
        found = sorted(
            str(p) for p in d.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXT
            and p.name != ".gitkeep"
        )
        paths.extend(found)
    if not paths:
        sys.exit("FOUT: geen portretten opgegeven (--portrait of --portraits-dir)")
    return paths


def main():
    parser = argparse.ArgumentParser(
        description="Generate stylized group portrait via gpt-image-1.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--portrait", action="append",
                        help="Pad naar portretfoto (mag meerdere keren herhaald)")
    parser.add_argument("--portraits-dir", default=None,
                        help="Folder met portretfoto's (alternatief voor --portrait)")
    parser.add_argument("--preset", choices=list(PRESETS.keys()), default=None,
                        help=f"Style preset. Beschikbaar: {', '.join(PRESETS.keys())}")
    parser.add_argument("--custom", dest="custom_prompt", default=None,
                        help="Custom prompt (i.p.v. preset)")
    parser.add_argument("--style-ref", action="append", nargs=2,
                        metavar=("FILE", "ROLE"), default=[],
                        help="Style reference + rol (mag meerdere keren)")
    parser.add_argument("--quality", default="high",
                        choices=["low", "medium", "high"])
    parser.add_argument("--size", default="1536x1024",
                        choices=["1024x1024", "1536x1024", "1024x1536"])
    parser.add_argument("--input-fidelity", default="high",
                        choices=["low", "high"])
    parser.add_argument("--n", type=int, default=1,
                        help="Aantal variaties te genereren (1-4)")
    parser.add_argument("--no-analysis", action="store_true",
                        help="Skip vision analysis (debug / quick test)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print de compiled prompt, geen API-call")
    args = parser.parse_args()

    if not args.preset and not args.custom_prompt:
        sys.exit("FOUT: gebruik --preset OF --custom")
    if args.preset and args.custom_prompt:
        sys.exit("FOUT: niet beide --preset en --custom tegelijk")
    if args.n < 1 or args.n > 4:
        sys.exit("FOUT: --n moet tussen 1 en 4 zijn")

    portraits = collect_portraits(args)
    num_input_photos = len(portraits)
    style_refs: list[tuple[str, str]] = [tuple(s) for s in (args.style_ref or [])]

    # Validate paths exist
    for p in portraits:
        if not Path(p).is_file():
            sys.exit(f"FOUT: portretbestand niet gevonden: {p}")
    for path, _ in style_refs:
        if not Path(path).is_file():
            sys.exit(f"FOUT: style reference niet gevonden: {path}")

    total_imgs = num_input_photos + len(style_refs)
    if total_imgs > 16:
        sys.exit(f"FOUT: {total_imgs} totaal referenties (gpt-image-1 max = 16)")

    preset = PRESETS.get(args.preset) if args.preset else None

    print(f"[1/5] Inputs:")
    print(f"      {num_input_photos} portrait photo(s): "
          f"{', '.join(Path(p).name for p in portraits)}")
    if style_refs:
        print(f"      {len(style_refs)} style ref(s): "
              f"{', '.join(Path(p).name for p, _ in style_refs)}")
    print(f"      Preset:  {args.preset or '(custom prompt)'}")
    print(f"      Quality: {args.quality} | Size: {args.size} | "
          f"Fidelity: {args.input_fidelity} | n: {args.n}")

    # Vision analysis
    portrait_analyses: list[dict] = []
    style_analyses: list[dict] = []

    if args.dry_run:
        print(f"[2/5] (skipped — dry run, no vision API calls)")
        print(f"[3/5] (skipped — dry run)")
    elif args.no_analysis:
        print(f"[2/5] (skipped — --no-analysis)")
        print(f"[3/5] (skipped — --no-analysis)")
    else:
        print(f"[2/5] Analyzing {num_input_photos} portrait photo(s) via gpt-4o vision...")
        for i, p in enumerate(portraits, 1):
            a = analyze_portrait(p)
            portrait_analyses.append(a)
            fc = a.get("face_count", "?")
            subjects = (a or {}).get("subjects") or []
            faces_summary = []
            for j, subj in enumerate(subjects, 1):
                bits = []
                for k in ("approximate_age", "gender_presentation", "hair"):
                    if subj.get(k):
                        bits.append(f"{k.split('_')[0]}={subj[k][:20]}")
                faces_summary.append(f"face {j}: " + ", ".join(bits))
            face_str = " | ".join(faces_summary) if faces_summary else "(no faces)"
            print(f"      Photo {i} ({Path(p).name}): {fc} face(s) — {face_str}")

        if style_refs:
            print(f"[3/5] Analyzing {len(style_refs)} style ref(s) via gpt-4o vision...")
            for path, _ in style_refs:
                a = analyze_style_reference(path)
                style_analyses.append(a)
                summary = ", ".join(
                    f"{k}={str(v)[:25]}" for k, v in a.items() if v
                )[:120]
                print(f"      {Path(path).name}: {summary}")

    # Compile master prompt — returns (prompt, derived_total_people)
    print(f"[4/5] Compiling master prompt...")
    prompt, total_people = compile_master_prompt(
        portrait_paths=portraits,
        preset=preset,
        custom_prompt=args.custom_prompt,
        portrait_analyses=portrait_analyses,
        style_analyses=style_analyses,
        style_refs=style_refs,
    )
    print(f"      Total people in output: {total_people} "
          f"(across {num_input_photos} input photo(s))")

    if args.dry_run:
        print(f"\n--- COMPILED MASTER PROMPT ({len(prompt.split())} words) ---\n")
        print(prompt)
        return

    # Generate
    est = args.n * {"low": 0.011, "medium": 0.042, "high": 0.167}[args.quality]
    print(f"[5/5] Generating {args.n} image(s) via {IMAGE_MODEL_NAME_DISPLAY()}... "
          f"(est ~${est:.3f})")

    try:
        result = generate_images(
            portrait_paths=portraits,
            style_ref_paths=[p for p, _ in style_refs],
            prompt=prompt,
            quality=args.quality,
            size=args.size,
            input_fidelity=args.input_fidelity,
            n=args.n,
        )
    except OpenAIError as e:
        sys.exit(f"FOUT bij API-aanroep: {e}")

    saved = save_result(
        images=result["images"],
        portrait_paths=portraits,
        style_ref_paths=[p for p, _ in style_refs],
        preset_name=args.preset,
        preset=preset,
        custom_prompt=args.custom_prompt,
        portrait_analyses=portrait_analyses,
        style_analyses=style_analyses,
        prompt=prompt,
        quality=args.quality,
        size=args.size,
        input_fidelity=args.input_fidelity,
        cost_usd=result["cost_usd"],
        usage=result["usage"],
    )

    print(f"\n--- Done ---")
    print(f"Output dir: {saved['output_dir']}")
    for p in saved["output_paths"]:
        print(f"  - {p}")
    print(f"Cost: ${saved['cost_usd']:.4f}")


def IMAGE_MODEL_NAME_DISPLAY() -> str:
    from pipeline import IMAGE_MODEL
    return IMAGE_MODEL


if __name__ == "__main__":
    main()
