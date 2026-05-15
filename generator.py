"""
generator.py — Genereer een groepsfoto uit input portretten via OpenAI gpt-image-1.

Gebruik:
    python generator.py --set test-foto-sets/set-1-koppel --preset jaren_80
    python generator.py --set test-foto-sets/set-2-gezin --preset royal_portrait --notes "warm avondlicht"
    python generator.py --set test-foto-sets/set-3-vrienden --preset space_crew --num-people 5

Met template-referenties (extra foto's met een specifieke rol, bv. setting/pose/outfit):
    python generator.py --set test-foto-sets/set-1-koppel --preset jaren_80 ^
        --template templates/beach.jpg "use this beach setting and golden-hour lighting" ^
        --template templates/pose.jpg "follow this group pose and arrangement"

Dry-run (geen API-call, geen kosten — handig om pipeline + prompt te checken):
    python generator.py --set test-foto-sets/set-1-koppel --preset jaren_80 --dry-run
"""

import argparse
import base64
import csv
import json
import mimetypes
import sys
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI, OpenAIError

from presets import PRESETS, build_prompt, get_preset

# gpt-image-1 pricing (USD per token, begin 2026)
PRICE_INPUT_TEXT = 5 / 1_000_000
PRICE_INPUT_IMAGE = 10 / 1_000_000
PRICE_OUTPUT = 40 / 1_000_000
FLAT_FALLBACK_HIGH_QUALITY = 0.17  # gebruikt als usage-data ontbreekt

SUPPORTED_EXT = {".png", ".jpg", ".jpeg", ".webp"}
MAX_INPUT_IMAGES = 16


def load_input_photos(folder_path: str) -> list[dict]:
    """Lees alle ondersteunde foto's uit folder. Returns list[dict] met metadata."""
    folder = Path(folder_path)
    if not folder.is_dir():
        raise FileNotFoundError(f"Folder bestaat niet: {folder_path}")

    photos = []
    for path in sorted(folder.iterdir()):
        if path.name == ".gitkeep" or not path.is_file():
            continue
        if path.suffix.lower() not in SUPPORTED_EXT:
            continue

        mime, _ = mimetypes.guess_type(str(path))
        data = path.read_bytes()
        photos.append({
            "filename": path.name,
            "path": str(path),
            "base64_data": base64.b64encode(data).decode("ascii"),
            "mime_type": mime or "image/png",
            "size_bytes": len(data),
        })

    if not photos:
        raise ValueError(f"Geen ondersteunde foto's gevonden in {folder_path}")
    if len(photos) > MAX_INPUT_IMAGES:
        raise ValueError(
            f"Te veel input foto's ({len(photos)}); gpt-image-1 max is {MAX_INPUT_IMAGES}"
        )
    return photos


def build_full_prompt(
    preset_name: str,
    num_people: int,
    custom_notes: str,
    num_portraits: int,
    templates: list[tuple[str, str]],
    descriptions: list[str] = None,
) -> str:
    """Bouw de volledige prompt met optionele descriptions-block + templates-block.

    descriptions: textuele beschrijvingen per persoon (uit enhance.py vision call).
                  Worden bovenaan toegevoegd zodat het model identity zowel visueel
                  als tekstueel houvast heeft.
    """
    base = build_prompt(preset_name, num_people=num_people, custom_notes=custom_notes)
    descriptions = [d for d in (descriptions or []) if d.strip()]

    prefix_blocks: list[str] = []

    if descriptions:
        lines = ["PEOPLE IN THE PORTRAIT REFERENCES (key identifying features):"]
        for i, desc in enumerate(descriptions, 1):
            lines.append(f"  Person {i}: {desc}")
        lines.append("")
        lines.append(
            "Each person in the output MUST match both the description above AND be visually "
            "recognizable from their reference photo. Preserve unique facial features precisely."
        )
        prefix_blocks.append("\n".join(lines))

    if templates:
        lines = [
            "REFERENCE IMAGE STRUCTURE:",
            "",
            f"- The FIRST {num_portraits} reference image(s) are PORTRAITS. They show the people "
            "whose faces and identity MUST be preserved in the output.",
            "",
            "- The following reference image(s) are TEMPLATE references. Use them ONLY for the "
            "purpose specified below — NOT for any face or identity information. Do NOT include "
            "any people from the template references in the output:",
        ]
        for i, (path, role) in enumerate(templates, start=num_portraits + 1):
            lines.append(f"  * Image {i} ({Path(path).name}): {role}")
        lines.append("")
        lines.append(
            "Do not blend the people from the portraits with anyone visible in the template "
            "references."
        )
        prefix_blocks.append("\n".join(lines))

    if not prefix_blocks:
        return base
    return "\n\n".join(prefix_blocks) + "\n\n---\n\n" + base


def _calculate_cost(usage, quality: str) -> tuple[float, dict]:
    """Bereken kosten uit response.usage. Fallback op flat estimate."""
    if usage is None:
        return (FLAT_FALLBACK_HIGH_QUALITY if quality == "high" else 0.0,
                {"note": "geen usage-data, flat estimate"})

    details = getattr(usage, "input_tokens_details", None)
    in_text = getattr(details, "text_tokens", 0) if details else 0
    in_img = getattr(details, "image_tokens", 0) if details else 0
    out_tok = getattr(usage, "output_tokens", 0)

    cost = (in_text * PRICE_INPUT_TEXT
            + in_img * PRICE_INPUT_IMAGE
            + out_tok * PRICE_OUTPUT)
    breakdown = {
        "input_text_tokens": in_text,
        "input_image_tokens": in_img,
        "output_tokens": out_tok,
    }
    return cost, breakdown


def generate_group_photo(
    input_photos: list[dict],
    preset_name: str,
    num_people: int,
    custom_notes: str = "",
    quality: str = "high",
    size: str = "1024x1024",
    templates: list[tuple[str, str]] = None,
    input_fidelity: str = "high",
    enhance: bool = True,
) -> dict:
    """Roep gpt-image-1 aan met input foto's (+ optionele template-referenties) + preset prompt.

    enhance: bij True doet preprocessing voor ChatGPT-equivalent kwaliteit —
             face-cropping (MTCNN) + textuele descriptions (GPT-4o-mini vision).
             Adds ~5-10s en ~$0.003 per generatie.
    input_fidelity: 'low' (snel) of 'high' (sterker identity behouden — default).
    """
    load_dotenv()
    client = OpenAI()

    templates = templates or []
    descriptions: list[str] = []

    if enhance:
        from enhance import prepare_enhanced_inputs
        print("  [enhance] Face crop + vision descriptions...")
        input_photos, descriptions = prepare_enhanced_inputs(input_photos)
        for i, desc in enumerate(descriptions, 1):
            short = (desc[:80] + "...") if len(desc) > 80 else desc
            print(f"  [enhance] Person {i}: {short}")

    prompt = build_full_prompt(
        preset_name=preset_name,
        num_people=num_people,
        custom_notes=custom_notes,
        num_portraits=len(input_photos),
        templates=templates,
        descriptions=descriptions,
    )

    # Portretten eerst, dan templates — volgorde moet matchen met wat de prompt zegt
    portrait_handles = [open(p["path"], "rb") for p in input_photos]
    template_handles = [open(path, "rb") for path, _ in templates]
    all_handles = portrait_handles + template_handles

    try:
        response = client.images.edit(
            model="gpt-image-1",
            image=all_handles,
            prompt=prompt,
            quality=quality,
            size=size,
            input_fidelity=input_fidelity,
            n=1,
        )
    finally:
        for fh in all_handles:
            fh.close()

    image_b64 = response.data[0].b64_json
    image_bytes = base64.b64decode(image_b64)

    usage = getattr(response, "usage", None)
    cost, token_breakdown = _calculate_cost(usage, quality)

    raw_response = None
    if hasattr(response, "model_dump"):
        raw = response.model_dump()
        # b64_json eruit halen — die staat al als bestand opgeslagen
        if "data" in raw and isinstance(raw["data"], list):
            for item in raw["data"]:
                item.pop("b64_json", None)
        raw_response = raw

    return {
        "image_bytes": image_bytes,
        "prompt_used": prompt,
        "cost_estimate_usd": cost,
        "token_breakdown": token_breakdown,
        "raw_response": raw_response,
        "descriptions": descriptions,
        "enhanced_inputs": [p["filename"] for p in input_photos] if enhance else [],
    }


def save_result(
    generation: dict,
    input_photos: list[dict],
    preset_name: str,
    set_name: str,
    num_people: int,
    custom_notes: str,
    quality: str,
    size: str,
    templates: list[tuple[str, str]] = None,
    input_fidelity: str = "high",
) -> dict:
    """Sla output PNG, metadata.json en log.csv-rij op."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    generation_id = f"{timestamp}_{preset_name}_{set_name}"
    out_dir = Path("results") / generation_id
    out_dir.mkdir(parents=True, exist_ok=True)

    output_path = out_dir / "output.png"
    output_path.write_bytes(generation["image_bytes"])

    templates = templates or []
    metadata = {
        "generation_id": generation_id,
        "timestamp": timestamp,
        "preset": preset_name,
        "set": set_name,
        "num_people": num_people,
        "custom_notes": custom_notes,
        "quality": quality,
        "size": size,
        "input_fidelity": input_fidelity,
        "enhanced": bool(generation.get("descriptions")),
        "descriptions": generation.get("descriptions", []),
        "enhanced_inputs": generation.get("enhanced_inputs", []),
        "prompt_used": generation["prompt_used"],
        "input_photos": [
            {"filename": p["filename"], "size_bytes": p["size_bytes"]}
            for p in input_photos
        ],
        "templates": [{"path": p, "role": r} for p, r in templates],
        "cost_estimate_usd": generation["cost_estimate_usd"],
        "token_breakdown": generation["token_breakdown"],
        "raw_response": generation["raw_response"],
    }
    (out_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    log_path = Path("results") / "log.csv"
    log_exists = log_path.exists()
    fieldnames = [
        "generation_id", "timestamp", "preset", "set", "num_people",
        "num_input_photos", "num_templates", "custom_notes", "quality", "size",
        "input_fidelity", "cost_estimate_usd", "output_path",
    ]
    with open(log_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not log_exists:
            writer.writeheader()
        writer.writerow({
            "generation_id": generation_id,
            "timestamp": timestamp,
            "preset": preset_name,
            "set": set_name,
            "num_people": num_people,
            "num_input_photos": len(input_photos),
            "num_templates": len(templates),
            "custom_notes": custom_notes,
            "quality": quality,
            "size": size,
            "input_fidelity": input_fidelity,
            "cost_estimate_usd": f"{generation['cost_estimate_usd']:.4f}",
            "output_path": str(output_path),
        })

    return {
        "generation_id": generation_id,
        "output_path": str(output_path),
        "metadata_path": str(out_dir / "metadata.json"),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Genereer een themagroepsfoto uit losse portretten via gpt-image-1."
    )
    parser.add_argument("--set", required=True, dest="set_path",
                        help="Pad naar folder met input foto's (bv. test-foto-sets/set-1-koppel)")
    parser.add_argument("--preset", required=True, choices=list(PRESETS.keys()),
                        help="Welke stijl-preset")
    parser.add_argument("--num-people", type=int, default=None,
                        help="Aantal personen in output (default: aantal input foto's)")
    parser.add_argument("--notes", default="",
                        help="Extra prompt-notities, bv. 'warm avondlicht'")
    parser.add_argument("--quality", default="high",
                        choices=["low", "medium", "high"])
    parser.add_argument("--size", default="1024x1024",
                        choices=["1024x1024", "1536x1024", "1024x1536"])
    parser.add_argument("--input-fidelity", default="high",
                        choices=["low", "high"],
                        help="Hoe sterk het model input-foto's behoudt (default: high, "
                             "ChatGPT-equivalent gedrag voor identity preservation)")
    parser.add_argument("--no-enhance", action="store_true",
                        help="Zet face-crop + vision-descriptions preprocessing UIT "
                             "(default: aan voor ChatGPT-equivalent kwaliteit)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Test de pipeline en print de prompt zonder API-call (geen kosten)")
    parser.add_argument("--template", action="append", nargs=2,
                        metavar=("FILE", "ROLE"), default=[],
                        help='Extra template-referentie + rolomschrijving. Mag meerdere keren herhaald: '
                             '--template beach.jpg "use this setting" --template pose.jpg "use this pose"')
    args = parser.parse_args()

    # Templates valideren
    templates: list[tuple[str, str]] = [tuple(t) for t in (args.template or [])]
    for path, role in templates:
        if not Path(path).is_file():
            print(f"FOUT: template-bestand niet gevonden: {path}", file=sys.stderr)
            sys.exit(1)
        if not role.strip():
            print(f"FOUT: lege rolomschrijving voor template {path}", file=sys.stderr)
            sys.exit(1)

    set_name = Path(args.set_path).name

    print(f"[1/3] Inlezen foto's uit: {args.set_path}")
    photos = load_input_photos(args.set_path)
    print(f"      {len(photos)} portretten: {', '.join(p['filename'] for p in photos)}")

    if templates:
        print(f"      {len(templates)} template-referentie(s):")
        for path, role in templates:
            print(f"        - {Path(path).name}: {role}")

    total_images = len(photos) + len(templates)
    if total_images > MAX_INPUT_IMAGES:
        print(f"FOUT: {total_images} totale referentie-foto's (portretten + templates), "
              f"gpt-image-1 max is {MAX_INPUT_IMAGES}", file=sys.stderr)
        sys.exit(1)

    num_people = args.num_people if args.num_people is not None else len(photos)
    preset = get_preset(args.preset)

    print(f"[2/3] Preset: {args.preset} ({preset['naam']})")
    print(f"      Aantal personen: {num_people}")
    if args.notes:
        print(f"      Notes: {args.notes}")

    if args.dry_run:
        prompt = build_full_prompt(
            preset_name=args.preset,
            num_people=num_people,
            custom_notes=args.notes,
            num_portraits=len(photos),
            templates=templates,
        )
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        print("\n[DRY RUN] Geen API-call, geen kosten.\n")
        print(f"--- Volledige prompt ({len(prompt.split())} woorden) ---")
        print(prompt)
        print("\n--- Zou opgeslagen worden als ---")
        print(f"      results/{timestamp}_{args.preset}_{set_name}/output.png")
        print(f"      results/{timestamp}_{args.preset}_{set_name}/metadata.json")
        print("\n--- Geschatte kosten per echte run ---")
        print(f"      ~${FLAT_FALLBACK_HIGH_QUALITY:.2f} (high quality, vlakke schatting)")
        return

    enhance_on = not args.no_enhance
    print(f"      API call met quality={args.quality}, size={args.size}, "
          f"input_fidelity={args.input_fidelity}, enhance={enhance_on}...")

    try:
        generation = generate_group_photo(
            input_photos=photos,
            preset_name=args.preset,
            num_people=num_people,
            custom_notes=args.notes,
            quality=args.quality,
            size=args.size,
            templates=templates,
            input_fidelity=args.input_fidelity,
            enhance=enhance_on,
        )
    except OpenAIError as e:
        print(f"\nFOUT bij API-aanroep: {e}", file=sys.stderr)
        sys.exit(1)

    result = save_result(
        generation=generation,
        input_photos=photos,
        preset_name=args.preset,
        set_name=set_name,
        num_people=num_people,
        custom_notes=args.notes,
        quality=args.quality,
        size=args.size,
        templates=templates,
        input_fidelity=args.input_fidelity,
    )

    cost = generation["cost_estimate_usd"]
    print(f"\n[3/3] Klaar.")
    print(f"      Output:    {result['output_path']}")
    print(f"      Metadata:  {result['metadata_path']}")
    print(f"      Kosten:    ${cost:.4f}")
    print(f"      Log:       results/log.csv")


if __name__ == "__main__":
    main()
