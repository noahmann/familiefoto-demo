"""
evaluate.py — Scoor gegenereerde groepsfoto's en print een samenvatting.

Gebruik:
    python evaluate.py              # interactief scoren (skip al-gescoorde)
    python evaluate.py --redo       # ook al-gescoorde generaties opnieuw scoren
    python evaluate.py --summary    # samenvattingsrapport printen

Scoort 4 criteria op een 1-5 schaal:
    1 = slecht, 3 = oke, 5 = uitstekend
    - Herkenbaarheid: zou een familielid de personen herkennen?
    - Compositie: staan mensen logisch, geen rare ledematen?
    - Stijl-trouw: voelt het echt als de gekozen stijl?
    - Print-waardig: zou je dit aan de muur willen?
"""

import argparse
import csv
import json
import os
import sys
from datetime import datetime
from pathlib import Path

CRITERIA = [
    ("recognizability", "Herkenbaarheid", "zou een familielid deze personen herkennen?"),
    ("composition",     "Compositie",     "staan mensen logisch, geen rare ledematen?"),
    ("style_fidelity",  "Stijl-trouw",    "voelt het echt als de gekozen stijl?"),
    ("print_worthy",    "Print-waardig",  "zou je dit aan de muur willen?"),
]

LOG_FILE = Path("results/log.csv")
SCORES_FILE = Path("results/scores.csv")
SIM_FILE = Path("results/face_similarity.csv")
SCORES_FIELDS = [
    "generation_id", "recognizability", "composition",
    "style_fidelity", "print_worthy", "avg_score",
    "notes", "scored_at",
]


def load_log() -> list[dict]:
    if not LOG_FILE.exists():
        print(f"FOUT: {LOG_FILE} bestaat niet. Draai eerst generator.py.", file=sys.stderr)
        sys.exit(1)
    with open(LOG_FILE, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_scores() -> dict[str, dict]:
    if not SCORES_FILE.exists():
        return {}
    with open(SCORES_FILE, encoding="utf-8") as f:
        return {row["generation_id"]: row for row in csv.DictReader(f)}


def save_score(score: dict) -> None:
    """Schrijf scores.csv volledig opnieuw met deze score erin (overschrijft als generation_id al bestond)."""
    existing = load_scores()
    existing[score["generation_id"]] = score
    SCORES_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(SCORES_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SCORES_FIELDS)
        writer.writeheader()
        for row in existing.values():
            writer.writerow({k: row.get(k, "") for k in SCORES_FIELDS})


def prompt_int(label: str, lo: int = 1, hi: int = 5) -> int:
    while True:
        raw = input(f"  {label} ({lo}-{hi}): ").strip()
        if raw.lower() in ("q", "quit", "stop"):
            print("Afgebroken. Al gegeven scores zijn opgeslagen.")
            sys.exit(0)
        try:
            v = int(raw)
            if lo <= v <= hi:
                return v
        except ValueError:
            pass
        print(f"    Ongeldig. Geef een getal {lo}-{hi} (of 'q' om te stoppen).")


def open_image(path: str) -> None:
    """Probeer foto in standaard viewer te openen. Stille fallback."""
    try:
        if os.name == "nt":
            os.startfile(path)
        elif sys.platform == "darwin":
            os.system(f'open "{path}"')
        else:
            os.system(f'xdg-open "{path}"')
    except Exception:
        pass


def get_input_filenames(generation_id: str) -> list[str]:
    """Lees metadata.json om input-foto namen op te halen."""
    meta_path = Path("results") / generation_id / "metadata.json"
    if not meta_path.exists():
        return []
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return [p["filename"] for p in meta.get("input_photos", [])]
    except (json.JSONDecodeError, KeyError):
        return []


def score_one(row: dict, idx: int, total: int) -> dict:
    gen_id = row["generation_id"]
    print(f"\n{'=' * 64}")
    print(f"[{idx}/{total}]  {gen_id}")
    print(f"{'=' * 64}")
    print(f"  Preset:    {row.get('preset', '?')}")
    print(f"  Set:       {row.get('set', '?')}")
    print(f"  Personen:  {row.get('num_people', '?')}")
    if row.get("custom_notes"):
        print(f"  Notes:     {row['custom_notes']}")

    inputs = get_input_filenames(gen_id)
    if inputs:
        print(f"  Input:     {', '.join(inputs)}")

    img_path = row.get("output_path", "")
    print(f"  Output:    {img_path}")

    if img_path and Path(img_path).exists():
        open_image(img_path)
        print("  (Foto wordt geopend in je standaard viewer)\n")
    else:
        print("  (Output ontbreekt — kijk in results/ map)\n")

    score = {"generation_id": gen_id}
    for key, label, hint in CRITERIA:
        print(f"  > {label}: {hint}")
        score[key] = prompt_int(label)

    notes = input("  Notities (Enter = leeg): ").strip()
    score["notes"] = notes
    avg = sum(score[k] for k, _, _ in CRITERIA) / len(CRITERIA)
    score["avg_score"] = round(avg, 2)
    score["scored_at"] = datetime.now().isoformat(timespec="seconds")
    print(f"\n  Gemiddelde: {score['avg_score']}/5")
    return score


def interactive_scoring(redo: bool) -> None:
    log = load_log()
    if not log:
        print("Log is leeg. Eerst generator.py draaien.")
        return

    scored = load_scores()
    todo = [r for r in log if redo or r["generation_id"] not in scored]
    if not todo:
        print(f"Alle {len(log)} generaties zijn al gescoord.")
        print("Gebruik 'python evaluate.py --redo' om opnieuw te scoren.")
        return

    print(f"Te scoren: {len(todo)} van {len(log)} generaties.")
    if not redo and scored:
        print(f"({len(scored)} al gescoord, worden overgeslagen.)")
    print("Tip: typ 'q' bij een vraag om te stoppen. Eerder gegeven scores blijven bewaard.")

    for i, row in enumerate(todo, 1):
        try:
            score = score_one(row, i, len(todo))
            save_score(score)
            print("  [Opgeslagen in results/scores.csv]")
        except KeyboardInterrupt:
            print("\nAfgebroken (Ctrl+C).")
            return

    print(f"\nKlaar. {len(todo)} generaties gescoord.")
    print("Run 'python evaluate.py --summary' voor het rapport.")


def print_summary() -> None:
    if not SCORES_FILE.exists():
        print(f"Geen scores gevonden ({SCORES_FILE}).", file=sys.stderr)
        print("Eerst 'python evaluate.py' draaien om te scoren.", file=sys.stderr)
        sys.exit(1)

    import pandas as pd  # lazy import — pandas is traag, niet nodig bij interactief scoren

    scores_df = pd.read_csv(SCORES_FILE)
    if scores_df.empty:
        print("scores.csv is leeg.")
        return

    score_cols = ["recognizability", "composition", "style_fidelity",
                  "print_worthy", "avg_score"]
    for c in score_cols:
        scores_df[c] = pd.to_numeric(scores_df[c], errors="coerce")

    if LOG_FILE.exists():
        log_df = pd.read_csv(LOG_FILE)
        merged = scores_df.merge(log_df, on="generation_id", how="left",
                                 suffixes=("", "_log"))
    else:
        merged = scores_df

    # Face similarity: 1 rij per output-gezicht — aggregeren naar 1 rij per generatie
    sim_cols = []
    if SIM_FILE.exists():
        sim_df = pd.read_csv(SIM_FILE)
        sim_df["similarity"] = pd.to_numeric(sim_df["similarity"], errors="coerce")
        sim_df["is_match"] = (
            sim_df["is_match"].astype(str).str.lower().isin(["true", "1"])
        )
        # Negeer rijen waar geen gezicht gedetecteerd was (output_face_idx = -1)
        sim_valid = sim_df[sim_df["output_face_idx"].astype(str) != "-1"]
        if not sim_valid.empty:
            sim_agg = sim_valid.groupby("generation_id").agg(
                face_sim_avg=("similarity", "mean"),
                face_sim_min=("similarity", "min"),
                face_match_rate=("is_match", "mean"),
            ).round(3)
            merged = merged.merge(sim_agg, on="generation_id", how="left")
            sim_cols = ["face_sim_avg", "face_sim_min", "face_match_rate"]

    line = "=" * 64
    print(f"\n{line}")
    print(f" SAMENVATTING — {len(merged)} gescoorde generaties")
    print(f"{line}")

    grouped_cols = score_cols + sim_cols

    if "preset" in merged.columns:
        print("\n--- Gemiddelde scores per preset ---")
        print(merged.groupby("preset")[grouped_cols].mean().round(2).to_string())

    if "num_people" in merged.columns:
        print("\n--- Gemiddelde scores per aantal personen ---")
        print(merged.groupby("num_people")[grouped_cols].mean().round(2).to_string())

    if sim_cols:
        print(f"\n--- Face similarity ---")
        sim_avg = merged["face_sim_avg"].mean()
        sim_min = merged["face_sim_min"].mean()
        match_rate = merged["face_match_rate"].mean()
        print(f"Gemiddelde face_sim:    {sim_avg:.3f}  (cosine, 0-1; >=0.6 = match)")
        print(f"Gemiddelde minimum:     {sim_min:.3f}  (zwakste persoon per generatie)")
        print(f"Match rate:             {match_rate:.1%}  (% output-gezichten boven threshold)")

    show_cols = ["generation_id", "avg_score"]
    if "preset" in merged.columns:
        show_cols.insert(1, "preset")
    if "num_people" in merged.columns:
        show_cols.insert(-1, "num_people")

    print("\n--- Top 5 best gescoord ---")
    print(merged.nlargest(5, "avg_score")[show_cols].to_string(index=False))

    print("\n--- Bottom 5 slechtst gescoord ---")
    print(merged.nsmallest(5, "avg_score")[show_cols].to_string(index=False))

    print("\n--- Algemeen ---")
    print(f"Gemiddelde:  {merged['avg_score'].mean():.2f}/5")
    print(f"Mediaan:     {merged['avg_score'].median():.2f}/5")
    print(f"Min / max:   {merged['avg_score'].min():.2f} / {merged['avg_score'].max():.2f}")
    print()


def main():
    parser = argparse.ArgumentParser(
        description="Scoor gegenereerde foto's of print samenvatting."
    )
    parser.add_argument("--summary", action="store_true",
                        help="Print samenvattingsrapport in plaats van interactief scoren")
    parser.add_argument("--redo", action="store_true",
                        help="Ook al-gescoorde generaties opnieuw scoren")
    args = parser.parse_args()

    if args.summary:
        print_summary()
    else:
        interactive_scoring(redo=args.redo)


if __name__ == "__main__":
    main()
