"""
run_matrix.py — Draai de A1 baseline test-matrix in één commando.

Gebruik:
    python run_matrix.py                       # medium quality (~$1)
    python run_matrix.py --quality high        # high quality (~$4)
    python run_matrix.py --dry-run             # alleen plannen, geen API-calls
    python run_matrix.py --filter koppel       # alleen cellen waar 'koppel' in zit
    python run_matrix.py --start-from 12       # hervatten na crash bij cell 12

Na afloop:
    python similarity.py --all     # face-sim metingen
    python evaluate.py             # subjectief scoren
    python evaluate.py --summary   # rapport
"""

import argparse
import sys
import time
from pathlib import Path

from generator import (
    generate_group_photo,
    load_input_photos,
    save_result,
)

# A1 Baseline matrix — Variant A focus: 1-3 personen, 4-5 als stretch
# Format: (set_path, preset, num_people, attempts, label)
MATRIX = [
    # Sweet spot: 2 personen × 3 presets × set-1-koppel
    ("test-foto-sets/set-1-koppel",          "jaren_80",        2, 3, "koppel/80s"),
    ("test-foto-sets/set-1-koppel",          "royal_portrait",  2, 3, "koppel/royal"),
    ("test-foto-sets/set-1-koppel",          "space_crew",      2, 3, "koppel/space"),

    # Bovenkant scope: 3 personen × 3 presets × set-2-gezin
    ("test-foto-sets/set-2-gezin",           "jaren_80",        3, 3, "gezin/80s/3p"),
    ("test-foto-sets/set-2-gezin",           "royal_portrait",  3, 3, "gezin/royal/3p"),
    ("test-foto-sets/set-2-gezin",           "space_crew",      3, 3, "gezin/space/3p"),

    # Edge cases binnen scope
    ("test-foto-sets/set-4-familie-multigen", "royal_portrait", 3, 2, "multigen/royal/3p"),
    ("test-foto-sets/set-5-diversiteit",     "jaren_80",        3, 2, "diversiteit/80s/3p (bias check)"),

    # Stretch: kan scope later naar 4-5? (data points, geen volledige coverage)
    ("test-foto-sets/set-2-gezin",           "jaren_80",        4, 2, "gezin/80s/4p (stretch)"),
    ("test-foto-sets/set-3-vrienden",        "jaren_80",        5, 2, "vrienden/80s/5p (stretch)"),
]

# gpt-image-1 indicatieve kosten per high-quality 1024x1024 generation
COST_PER_QUALITY = {
    "low":    0.011,
    "medium": 0.042,
    "high":   0.167,
}


def expand_matrix() -> list[dict]:
    """Zet de matrix om in een platte lijst van cell-dicts."""
    cells = []
    for set_path, preset, num_p, attempts, label in MATRIX:
        for i in range(1, attempts + 1):
            cells.append({
                "set_path": set_path,
                "preset": preset,
                "num_people": num_p,
                "label": label,
                "attempt": i,
                "attempts_total": attempts,
            })
    return cells


def format_eta(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.0f}s"
    return f"{seconds / 60:.1f}min"


def main():
    parser = argparse.ArgumentParser(description="Draai de A1 test-matrix.")
    parser.add_argument("--quality", default="medium",
                        choices=["low", "medium", "high"],
                        help="Quality van alle generaties (default: medium)")
    parser.add_argument("--size", default="1024x1024",
                        choices=["1024x1024", "1536x1024", "1024x1536"])
    parser.add_argument("--input-fidelity", default="high",
                        choices=["low", "high"],
                        help="Identity preservation (default: high)")
    parser.add_argument("--no-enhance", action="store_true",
                        help="Zet face-crop + vision-descriptions UIT")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print het plan, geen API-calls (gratis)")
    parser.add_argument("--filter", default=None,
                        help="Alleen cellen waar deze substring in zit (case-insensitive)")
    parser.add_argument("--start-from", type=int, default=1,
                        help="Hervatten vanaf cell N (1-based) na een crash")
    parser.add_argument("--yes", action="store_true",
                        help="Skip confirmatie-prompt (handig in scripts)")
    args = parser.parse_args()

    cells = expand_matrix()

    if args.filter:
        f = args.filter.lower()
        cells = [c for c in cells if f in c["label"].lower()]
        if not cells:
            print(f"FOUT: geen cellen matchen filter '{args.filter}'", file=sys.stderr)
            sys.exit(1)

    total = len(cells)
    cost_per = COST_PER_QUALITY[args.quality]
    estimated_total = total * cost_per

    print(f"Matrix: {total} generaties, quality={args.quality}, size={args.size}")
    print(f"Geschatte kosten: ~${estimated_total:.2f}")
    print()

    if args.dry_run:
        print("--- Plan (dry-run, geen API-calls) ---")
        for i, c in enumerate(cells, 1):
            marker = "  " if i >= args.start_from else "[skip] "
            print(f"{marker}[{i:2}/{total}] {c['label']:<40} "
                  f"set={Path(c['set_path']).name:<25} preset={c['preset']:<15} "
                  f"pers={c['num_people']} att={c['attempt']}/{c['attempts_total']}")
        return

    # Bevestiging
    if not args.yes:
        if args.start_from > 1:
            print(f"Hervat vanaf cell {args.start_from} (eerste {args.start_from - 1} worden overgeslagen).")
        try:
            confirm = input(f"Druk Enter om te starten (~${estimated_total:.2f}) of Ctrl+C om af te breken: ")
        except KeyboardInterrupt:
            print("\nAfgebroken.")
            sys.exit(0)

    total_cost = 0.0
    successes = 0
    failures = 0
    start_time = time.time()

    for i, c in enumerate(cells, 1):
        if i < args.start_from:
            continue

        print(f"\n[{i:2}/{total}] {c['label']}  ({c['preset']} × {Path(c['set_path']).name}, "
              f"{c['num_people']} pers, attempt {c['attempt']}/{c['attempts_total']})")

        try:
            photos = load_input_photos(c["set_path"])
            generation = generate_group_photo(
                input_photos=photos,
                preset_name=c["preset"],
                num_people=c["num_people"],
                custom_notes="",
                quality=args.quality,
                size=args.size,
                templates=[],
                input_fidelity=args.input_fidelity,
                enhance=not args.no_enhance,
            )
            save_result(
                generation=generation,
                input_photos=photos,
                preset_name=c["preset"],
                set_name=Path(c["set_path"]).name,
                num_people=c["num_people"],
                custom_notes="",
                quality=args.quality,
                size=args.size,
                templates=[],
                input_fidelity=args.input_fidelity,
            )
            cost = generation["cost_estimate_usd"]
            total_cost += cost
            successes += 1

            elapsed = time.time() - start_time
            done_count = i - args.start_from + 1
            avg = elapsed / done_count
            remaining = total - i
            eta = avg * remaining

            print(f"        OK  cost=${cost:.4f}  running_total=${total_cost:.4f}  "
                  f"ETA={format_eta(eta)}")

        except KeyboardInterrupt:
            print("\nAfgebroken (Ctrl+C). Eerder voltooide generaties zijn opgeslagen.")
            print(f"Hervatten met:  python run_matrix.py --start-from {i} --quality {args.quality}")
            break
        except Exception as e:
            failures += 1
            print(f"        FOUT: {type(e).__name__}: {e}")
            try:
                choice = input("        Doorgaan met volgende cell? [y/n]: ").strip().lower()
            except KeyboardInterrupt:
                print("\nAfgebroken.")
                break
            if choice != "y":
                print(f"Hervatten met:  python run_matrix.py --start-from {i + 1} --quality {args.quality}")
                break

    elapsed = time.time() - start_time
    print(f"\n{'=' * 60}")
    print(f"Klaar. {successes} succes, {failures} fout, totaal in {format_eta(elapsed)}")
    print(f"Totale kosten: ${total_cost:.4f}")
    print(f"{'=' * 60}")
    print("\nVolgende stappen:")
    print("  python similarity.py --all     # face-sim meten")
    print("  python evaluate.py             # subjectief scoren")
    print("  python evaluate.py --summary   # rapport")


if __name__ == "__main__":
    main()
