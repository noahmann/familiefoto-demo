"""
similarity.py — Meet face-similarity tussen output en input-foto's.

Gebruik:
    python similarity.py --test foto1.png foto2.png   # ad-hoc compare (debug)
    python similarity.py --gen <generation_id>        # één generatie meten
    python similarity.py --all                        # alle uit log.csv
    python similarity.py --all --force                # opnieuw meten

Werkt met facenet-pytorch (MTCNN detector + InceptionResnetV1 op VGGFace2).
Eerste run downloadt ~110 MB model-gewichten (eenmalig, gecached).

Output: results/face_similarity.csv met per output-gezicht de beste match.
Threshold voor 'match': cosine similarity >= 0.6 (FaceNet/VGGFace2 conventie).
"""

# SSL-fix moet bovenaan, vóór andere imports die over het netwerk kunnen praten
import os
import certifi
os.environ.setdefault("SSL_CERT_FILE", certifi.where())
os.environ.setdefault("REQUESTS_CA_BUNDLE", certifi.where())

import argparse
import csv
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
from PIL import Image

warnings.filterwarnings("ignore", category=UserWarning)  # facenet-pytorch is wat luid

LOG_FILE = Path("results/log.csv")
SIM_FILE = Path("results/face_similarity.csv")
MATCH_THRESHOLD = 0.6  # cosine similarity, FaceNet/VGGFace2 conventie

SIM_FIELDS = [
    "generation_id", "output_face_idx", "output_face_bbox",
    "best_input_file", "best_input_face_idx", "similarity",
    "is_match", "all_input_files", "num_output_faces",
]

_models = None


def get_models():
    """Lazy load: MTCNN detector + InceptionResnetV1 embedder."""
    global _models
    if _models is None:
        from facenet_pytorch import MTCNN, InceptionResnetV1
        print("[facenet] Models laden (eerste keer ~110 MB download)...")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        mtcnn = MTCNN(image_size=160, margin=14, keep_all=True,
                      device=device, post_process=True, select_largest=False)
        resnet = InceptionResnetV1(pretrained="vggface2").eval().to(device)
        _models = (mtcnn, resnet, device)
        print(f"[facenet] Klaar (device={device}).")
    return _models


def detect_and_embed(path: str) -> list[dict]:
    """Detecteer alle gezichten en bereken L2-genormaliseerde embeddings."""
    img = Image.open(path).convert("RGB")
    mtcnn, resnet, device = get_models()

    boxes, probs = mtcnn.detect(img)
    faces = mtcnn(img)  # tensor [N, 3, 160, 160] of None

    if faces is None or boxes is None:
        return []

    with torch.no_grad():
        emb = resnet(faces.to(device)).cpu().numpy()  # [N, 512]
    # L2-normalize zodat dot-product = cosine similarity
    emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)

    return [
        {
            "bbox": [int(x) for x in box],
            "embedding": emb[i],
            "prob": float(probs[i]) if probs[i] is not None else 0.0,
        }
        for i, box in enumerate(boxes)
    ]


def cosine_sim(a, b) -> float:
    return float(np.dot(a, b))


def compare_generation(gen_id: str, log_row: dict) -> list[dict]:
    """Return rijen voor face_similarity.csv (één per output-gezicht)."""
    output_path = log_row.get("output_path")
    if not output_path or not Path(output_path).exists():
        print(f"  [skip] Output ontbreekt: {output_path}")
        return []

    meta_path = Path("results") / gen_id / "metadata.json"
    if not meta_path.exists():
        print(f"  [skip] Geen metadata.json voor {gen_id}")
        return []

    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    set_name = log_row.get("set", metadata.get("set", ""))
    set_folder = Path("test-foto-sets") / set_name
    input_filenames = [p["filename"] for p in metadata.get("input_photos", [])]

    output_faces = detect_and_embed(output_path)
    n_out = len(output_faces)

    if n_out == 0:
        print(f"  [warning] Geen gezichten in output van {gen_id}")
        return [{
            "generation_id": gen_id,
            "output_face_idx": -1,
            "output_face_bbox": "",
            "best_input_file": "",
            "best_input_face_idx": -1,
            "similarity": "",
            "is_match": False,
            "all_input_files": ",".join(input_filenames),
            "num_output_faces": 0,
        }]

    # Pool: list van (input_filename, face_idx_in_that_file, embedding)
    input_pool = []
    for fn in input_filenames:
        path = set_folder / fn
        if not path.exists():
            continue
        faces = detect_and_embed(str(path))
        for i, f in enumerate(faces):
            input_pool.append((fn, i, f["embedding"]))

    if not input_pool:
        print(f"  [warning] Geen gezichten in input voor {gen_id}")
        return []

    rows = []
    for out_idx, face in enumerate(output_faces):
        sims = [(fn, fi, cosine_sim(face["embedding"], emb))
                for fn, fi, emb in input_pool]
        best_fn, best_fi, best_sim = max(sims, key=lambda x: x[2])
        rows.append({
            "generation_id": gen_id,
            "output_face_idx": out_idx,
            "output_face_bbox": ",".join(str(x) for x in face["bbox"]),
            "best_input_file": best_fn,
            "best_input_face_idx": best_fi,
            "similarity": round(best_sim, 4),
            "is_match": best_sim >= MATCH_THRESHOLD,
            "all_input_files": ",".join(input_filenames),
            "num_output_faces": n_out,
        })

    return rows


def save_sim_rows(new_rows: list[dict]) -> None:
    """Append nieuwe rijen, vervang bestaande generation_id-entries."""
    existing = []
    if SIM_FILE.exists():
        with open(SIM_FILE, encoding="utf-8") as f:
            existing = list(csv.DictReader(f))

    new_ids = {r["generation_id"] for r in new_rows}
    kept = [r for r in existing if r["generation_id"] not in new_ids]

    SIM_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(SIM_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SIM_FIELDS)
        writer.writeheader()
        for row in kept + new_rows:
            writer.writerow({k: row.get(k, "") for k in SIM_FIELDS})


def cmd_test(path1: str, path2: str) -> None:
    print(f"Compare:\n  A: {path1}\n  B: {path2}\n")
    fa = detect_and_embed(path1)
    fb = detect_and_embed(path2)
    print(f"Gezichten in A: {len(fa)}")
    print(f"Gezichten in B: {len(fb)}\n")
    if not fa or not fb:
        print("Onvoldoende gezichten gevonden voor vergelijking.")
        sys.exit(1)
    # Cross-product: alle paren
    print(f"  {'face A':<7}  {'face B':<7}  {'cosine sim':<11}  verdict")
    print(f"  {'-' * 7}  {'-' * 7}  {'-' * 11}  -------")
    for i, fai in enumerate(fa):
        for j, fbj in enumerate(fb):
            sim = cosine_sim(fai["embedding"], fbj["embedding"])
            verdict = "MATCH" if sim >= MATCH_THRESHOLD else "geen match"
            print(f"  A.{i:<5}  B.{j:<5}  {sim:>11.4f}  {verdict}")
    print(f"\nThreshold: {MATCH_THRESHOLD} (>=  = waarschijnlijk dezelfde persoon)")


def load_log() -> list[dict]:
    if not LOG_FILE.exists():
        print(f"FOUT: {LOG_FILE} ontbreekt. Eerst generator.py draaien.",
              file=sys.stderr)
        sys.exit(1)
    with open(LOG_FILE, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def cmd_one(gen_id: str, force: bool) -> None:
    log = {r["generation_id"]: r for r in load_log()}
    if gen_id not in log:
        print(f"FOUT: '{gen_id}' niet in log.csv.", file=sys.stderr)
        sys.exit(1)

    if not force and SIM_FILE.exists():
        with open(SIM_FILE, encoding="utf-8") as f:
            done = {r["generation_id"] for r in csv.DictReader(f)}
        if gen_id in done:
            print(f"{gen_id} al gemeten. --force om opnieuw te meten.")
            return

    print(f"Meten: {gen_id}")
    rows = compare_generation(gen_id, log[gen_id])
    save_sim_rows(rows)
    for r in rows:
        match = "[MATCH]" if r.get("is_match") else "[no match]"
        sim = r.get("similarity", "")
        print(f"  Face {r['output_face_idx']}: best = {r['best_input_file']}  "
              f"sim={sim}  {match}")


def cmd_all(force: bool) -> None:
    log = load_log()
    done = set()
    if SIM_FILE.exists() and not force:
        with open(SIM_FILE, encoding="utf-8") as f:
            done = {r["generation_id"] for r in csv.DictReader(f)}

    todo = [r for r in log if r["generation_id"] not in done]
    if not todo:
        print(f"Alle {len(log)} generaties al gemeten. --force om over te meten.")
        return

    print(f"Te meten: {len(todo)} van {len(log)}.")
    for i, row in enumerate(todo, 1):
        gen_id = row["generation_id"]
        print(f"\n[{i}/{len(todo)}] {gen_id}")
        rows = compare_generation(gen_id, row)
        if rows:
            save_sim_rows(rows)
            for r in rows:
                match = "[MATCH]" if r.get("is_match") else "[no match]"
                sim = r.get("similarity", "")
                print(f"  Face {r['output_face_idx']}: best={r['best_input_file']} "
                      f"sim={sim} {match}")


def main():
    parser = argparse.ArgumentParser(
        description="Face-similarity meten tussen output en input."
    )
    grp = parser.add_mutually_exclusive_group(required=True)
    grp.add_argument("--gen", dest="gen_id",
                     help="Eén generation_id meten")
    grp.add_argument("--all", action="store_true",
                     help="Alle generaties uit log.csv")
    grp.add_argument("--test", nargs=2, metavar=("FOTO_A", "FOTO_B"),
                     help="Ad-hoc 2-foto vergelijking (debug, geen log nodig)")
    parser.add_argument("--force", action="store_true",
                        help="Ook al-gemeten generaties opnieuw meten")
    args = parser.parse_args()

    if args.test:
        cmd_test(args.test[0], args.test[1])
    elif args.gen_id:
        cmd_one(args.gen_id, args.force)
    elif args.all:
        cmd_all(args.force)


if __name__ == "__main__":
    main()
