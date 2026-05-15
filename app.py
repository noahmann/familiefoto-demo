"""
app.py — Streamlit UI voor de Familiefoto demo (interactieve test-tool).

Run:
    .venv\\Scripts\\Activate.ps1
    streamlit run app.py

Opent in browser op http://localhost:8501

Scope (MVP):
- Genereren: input portretten + preset + templates + kwaliteit/grootte + variaties
- Dry-run mode (gratis prompt-preview)
- Inline resultaat-weergave met kosten
- Per-resultaat: face_sim berekenen knop
- Sidebar: sessie-kosten + recente generaties uit log.csv

Niet (nog) in scope:
- Scoring in browser → gebruik 'python evaluate.py'
- Summary rapport in browser → gebruik 'python evaluate.py --summary'
"""

import base64
import csv
import json
import mimetypes
from datetime import datetime
from pathlib import Path

import streamlit as st
from openai import OpenAIError

from generator import (
    build_full_prompt,
    generate_group_photo,
    save_result,
)
from presets import PRESETS

SETS_ROOT = Path("test-foto-sets")
ALGEMEEN_FOLDER = SETS_ROOT / "algemeen"
TEMPLATES_ROOT = Path("templates")
UPLOAD_ROOT = Path("_uploads")
RESULTS_ROOT = Path("results")
LOG_FILE = RESULTS_ROOT / "log.csv"
SIM_FILE = RESULTS_ROOT / "face_similarity.csv"

QUALITY_COSTS = {"low": 0.011, "medium": 0.042, "high": 0.167}
SUPPORTED_EXT = {".jpg", ".jpeg", ".png", ".webp"}

st.set_page_config(
    page_title="Familiefoto Demo — Test UI",
    layout="wide",
)


def list_set_folders() -> list[Path]:
    if not SETS_ROOT.is_dir():
        return []
    return sorted(
        p for p in SETS_ROOT.iterdir()
        if p.is_dir() and p.name.startswith("set-")
    )


def list_photos_in_folder(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXT
    )


def list_template_files() -> list[Path]:
    return list_photos_in_folder(TEMPLATES_ROOT)


def list_algemeen_photos() -> list[Path]:
    """Alle bron-foto's uit test-foto-sets/algemeen/ — de canonical pool."""
    return list_photos_in_folder(ALGEMEEN_FOLDER)


def save_uploaded(uploaded, target_dir: Path) -> Path:
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / uploaded.name
    target.write_bytes(uploaded.getbuffer())
    return target


def create_new_set(set_name: str, source_paths: list[Path]) -> Path:
    """Maak een nieuwe set folder en kopieer geselecteerde foto's erin."""
    import shutil
    safe_name = set_name.strip().replace(" ", "-").lower()
    if not safe_name.startswith("set-"):
        safe_name = f"set-{safe_name}"
    target = SETS_ROOT / safe_name
    target.mkdir(parents=True, exist_ok=False)  # error als al bestaat
    for src in source_paths:
        shutil.copy2(src, target / src.name)
    return target


def build_photo_dicts(paths: list[Path]) -> list[dict]:
    photos = []
    for path in paths:
        mime, _ = mimetypes.guess_type(str(path))
        data = path.read_bytes()
        photos.append({
            "filename": path.name,
            "path": str(path),
            "base64_data": base64.b64encode(data).decode("ascii"),
            "mime_type": mime or "image/png",
            "size_bytes": len(data),
        })
    return photos


def load_recent_log_rows(n: int = 5) -> list[dict]:
    if not LOG_FILE.exists():
        return []
    with open(LOG_FILE, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return rows[-n:][::-1]


def compute_face_sim(generation_id: str) -> dict:
    """Roep similarity functies aan voor één generatie. Return summary."""
    from similarity import compare_generation, save_sim_rows

    if not LOG_FILE.exists():
        return {"error": "log.csv ontbreekt"}
    with open(LOG_FILE, encoding="utf-8") as f:
        rows = {r["generation_id"]: r for r in csv.DictReader(f)}
    if generation_id not in rows:
        return {"error": f"{generation_id} niet in log.csv"}

    new_rows = compare_generation(generation_id, rows[generation_id])
    save_sim_rows(new_rows)

    if not new_rows:
        return {"error": "geen face data"}

    sims = [float(r["similarity"]) for r in new_rows
            if r.get("similarity") not in (None, "")]
    if not sims:
        return {"error": "geen gezichten gedetecteerd"}

    return {
        "avg": sum(sims) / len(sims),
        "min": min(sims),
        "matches": sum(1 for s in sims if s >= 0.6),
        "total": len(sims),
        "rows": new_rows,
    }


# --- Session state ---
st.session_state.setdefault("templates", [])
st.session_state.setdefault("session_cost", 0.0)
st.session_state.setdefault("last_results", [])  # list of dicts with output_path, cost, gen_id


# --- Sidebar ---
with st.sidebar:
    st.markdown("### Sessie")
    st.metric("Kosten deze sessie", f"${st.session_state.session_cost:.4f}")

    st.markdown("---")
    st.markdown("### Recente generaties")
    recent = load_recent_log_rows(5)
    if not recent:
        st.caption("Nog geen generaties.")
    else:
        for r in recent:
            label = f"{r['preset']} | {r['set']} | {r['num_people']}p"
            with st.expander(label):
                if Path(r["output_path"]).exists():
                    st.image(r["output_path"], use_container_width=True)
                st.caption(f"Cost: ${r['cost_estimate_usd']}")
                st.code(r["generation_id"], language=None)


# --- Main ---
st.title("Familiefoto Demo")
st.caption("Interactieve test-UI voor Variant A (gpt-image-1 + smart prompting).")


# --- Sets beheren ---
with st.expander("Sets beheren — maak een nieuwe set", expanded=False):
    st.caption(
        "Combineer foto's uit `test-foto-sets/algemeen/` (en/of upload nieuwe) "
        "tot een nieuwe set. Foto's worden gekopieerd, originelen blijven staan."
    )

    new_set_name = st.text_input(
        "Naam nieuwe set",
        placeholder="bv. 'ouders-eigen' of 'test-koppel-jong'",
        help="Wordt automatisch geprefixed met 'set-' als dat ontbreekt.",
    )

    new_set_uploads = st.file_uploader(
        "Upload optioneel nieuwe foto's (JPG/PNG/WEBP)",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True,
        key="new_set_uploads",
    )

    algemeen_photos = list_algemeen_photos()
    if not algemeen_photos:
        st.warning(f"Geen foto's gevonden in {ALGEMEEN_FOLDER}/")
        selected_algemeen: list[Path] = []
    else:
        st.markdown(f"**Kies uit `{ALGEMEEN_FOLDER.name}/` ({len(algemeen_photos)} beschikbaar):**")
        selected_algemeen = []
        cols_per_row = 5
        for row_start in range(0, len(algemeen_photos), cols_per_row):
            row = algemeen_photos[row_start:row_start + cols_per_row]
            cols = st.columns(cols_per_row)
            for col, photo in zip(cols, row):
                with col:
                    st.image(str(photo), use_container_width=True)
                    if st.checkbox(photo.name, key=f"newset_alg_{photo.name}"):
                        selected_algemeen.append(photo)

    total_picked = len(selected_algemeen) + (len(new_set_uploads) if new_set_uploads else 0)
    st.caption(f"Geselecteerd: {total_picked} foto's "
               f"({len(selected_algemeen)} uit algemeen, "
               f"{len(new_set_uploads) if new_set_uploads else 0} uploads)")

    create_clicked = st.button("Maak nieuwe set", type="primary",
                               disabled=(not new_set_name.strip() or total_picked == 0))
    if create_clicked:
        try:
            # Build source list: algemeen-selectie + uploads naar tmp eerst
            source_paths = list(selected_algemeen)
            if new_set_uploads:
                tmp_dir = UPLOAD_ROOT / f"newset_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                for f in new_set_uploads:
                    source_paths.append(save_uploaded(f, tmp_dir))

            new_path = create_new_set(new_set_name, source_paths)
            st.success(f"Set aangemaakt: {new_path} ({len(source_paths)} foto's)")
            st.balloons()
            # Reset session state voor de form en herlaad
            for key in list(st.session_state.keys()):
                if isinstance(key, str) and key.startswith("newset_alg_"):
                    del st.session_state[key]
            st.rerun()
        except FileExistsError:
            st.error(f"Set bestaat al. Kies een andere naam of verwijder eerst de bestaande map.")
        except Exception as e:
            st.error(f"Kon set niet aanmaken: {type(e).__name__}: {e}")


st.markdown("### 1. Input portretten")

source = st.radio(
    "Bron",
    ["Bestaande set", "Upload eigen foto's"],
    horizontal=True,
)

selected_set_folder: Path | None = None
uploaded_photos = []

selected_photos_in_set: list[Path] = []  # photos die deze run meegaan

if source == "Bestaande set":
    folders = list_set_folders()
    if not folders:
        st.error(f"Geen set-folders gevonden in {SETS_ROOT}/")
    else:
        names = [f.name for f in folders]
        choice = st.selectbox("Welke set", names)
        selected_set_folder = SETS_ROOT / choice
        photos_in_set = list_photos_in_folder(selected_set_folder)

        if not photos_in_set:
            st.caption(f"(Set {choice} is leeg)")
        else:
            sel_col, btn_col1, btn_col2 = st.columns([3, 1, 1])
            sel_col.caption(f"Selecteer welke foto's meegaan met deze generate ({len(photos_in_set)} beschikbaar):")
            if btn_col1.button("Alles aan", key=f"all_on_{choice}"):
                for p in photos_in_set:
                    st.session_state[f"sel_{choice}_{p.name}"] = True
                st.rerun()
            if btn_col2.button("Alles uit", key=f"all_off_{choice}"):
                for p in photos_in_set:
                    st.session_state[f"sel_{choice}_{p.name}"] = False
                st.rerun()

            cols_per_row = 5
            for row_start in range(0, len(photos_in_set), cols_per_row):
                row = photos_in_set[row_start:row_start + cols_per_row]
                cols = st.columns(cols_per_row)
                for col, photo in zip(cols, row):
                    with col:
                        st.image(str(photo), use_container_width=True)
                        key = f"sel_{choice}_{photo.name}"
                        st.session_state.setdefault(key, True)  # default: alles aan
                        if st.checkbox(photo.name, key=key):
                            selected_photos_in_set.append(photo)

            st.caption(f"**{len(selected_photos_in_set)} van {len(photos_in_set)} geselecteerd voor deze generate**")
else:
    uploaded_photos = st.file_uploader(
        "Sleep portretfoto's hierheen",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True,
    )
    if uploaded_photos:
        st.caption(f"{len(uploaded_photos)} foto's geüpload")
        cols = st.columns(min(len(uploaded_photos), 6))
        for col, f in zip(cols, uploaded_photos[:6]):
            col.image(f, use_container_width=True)
            col.caption(f.name)

col_a, col_b = st.columns([1, 3])
override_num = col_a.checkbox("Override aantal personen")
if override_num:
    num_people = col_b.slider("Aantal personen in output", 1, 6, 3)
else:
    num_people = None


st.markdown("### 2. Preset")

preset_keys = list(PRESETS.keys())
preset_name = st.selectbox(
    "Stijl",
    preset_keys,
    format_func=lambda k: f"{k} — {PRESETS[k]['naam']}",
)
preset = PRESETS[preset_name]
st.caption(preset["beschrijving"])

custom_notes = st.text_area(
    "Custom notes (optioneel)",
    placeholder="bv. 'warm avondlicht, peinzende blik'",
    height=68,
)


st.markdown("### 3. Templates (optioneel)")
st.caption(
    "Extra referentie-foto's met een specifieke rol. Voor de 'smart prompting' "
    "test van Variant A. Bestaande templates komen uit /templates/, of upload nieuwe."
)

if st.button("+ Template toevoegen"):
    st.session_state.templates.append({"path": None, "role": ""})
    st.rerun()

available_templates = list_template_files()
remove_indices: list[int] = []

for i, tmpl in enumerate(st.session_state.templates):
    with st.container(border=True):
        cols = st.columns([2, 3, 1])

        existing_names = [t.name for t in available_templates]
        src_options = ["[Upload nieuwe]"] + existing_names

        # Bepaal default selectie op basis van huidige path
        current_idx = 0
        if tmpl.get("path"):
            current_name = Path(tmpl["path"]).name
            if current_name in existing_names:
                current_idx = src_options.index(current_name)

        choice = cols[0].selectbox(
            f"Template {i + 1}",
            src_options,
            index=current_idx,
            key=f"tmpl_src_{i}",
        )

        if choice == "[Upload nieuwe]":
            uploaded = cols[0].file_uploader(
                "Foto",
                type=["jpg", "jpeg", "png", "webp"],
                key=f"tmpl_upload_{i}",
            )
            if uploaded is not None:
                saved = save_uploaded(uploaded, TEMPLATES_ROOT)
                st.session_state.templates[i]["path"] = str(saved)
                cols[0].caption(f"Opgeslagen: {saved.name}")
        else:
            st.session_state.templates[i]["path"] = str(TEMPLATES_ROOT / choice)
            cols[0].image(str(TEMPLATES_ROOT / choice), width=120)

        st.session_state.templates[i]["role"] = cols[1].text_area(
            "Rol / instructie",
            value=tmpl.get("role", ""),
            placeholder="bv. 'use this setting and golden-hour lighting'",
            key=f"tmpl_role_{i}",
            height=100,
        )

        if cols[2].button("Verwijder", key=f"tmpl_rm_{i}"):
            remove_indices.append(i)

if remove_indices:
    for idx in sorted(remove_indices, reverse=True):
        st.session_state.templates.pop(idx)
    st.rerun()


st.markdown("### 4. Kwaliteit, formaat, variaties")

col1, col2, col3, col4 = st.columns(4)
quality = col1.radio(
    "Quality",
    ["low", "medium", "high"],
    index=2,
    format_func=lambda q: f"{q} (~${QUALITY_COSTS[q]:.3f}/img)",
)
size = col2.radio("Size", ["1024x1024", "1536x1024", "1024x1536"], index=0)
input_fidelity = col3.radio(
    "Input fidelity",
    ["low", "high"],
    index=1,
    help="'high' = ChatGPT-equivalent (sterker identity preserveren). "
         "'low' = API-default (sneller, minder trouw aan input).",
)
variations = col4.slider("Variaties (zelfde prompt N×)", 1, 5, 1)

enhance_on = st.checkbox(
    "ChatGPT-equivalent preprocessing aan (face-crop + vision-descriptions)",
    value=True,
    help="Crop het grootste gezicht per input-foto, beschrijf elk gezicht via GPT-4o-mini, "
         "en voeg descriptions toe aan de prompt. Verhoogt identity-preservation. "
         "+5-10s en +$0.003 per generatie.",
)

est_cost = variations * QUALITY_COSTS[quality]
st.info(f"Geschatte kosten deze run: ~${est_cost:.4f}  "
        f"({variations} variatie(s) × ${QUALITY_COSTS[quality]:.4f})")


st.markdown("---")
col_dry, col_gen = st.columns([1, 1])
dry_clicked = col_dry.button("Dry run — gratis prompt-preview", use_container_width=True)
gen_clicked = col_gen.button(
    f"Genereren (~${est_cost:.4f})",
    type="primary",
    use_container_width=True,
)


def collect_input_paths() -> list[Path] | None:
    if source == "Bestaande set" and selected_set_folder:
        # Respecteer de checkbox-selectie
        return selected_photos_in_set if selected_photos_in_set else None
    if source == "Upload eigen foto's" and uploaded_photos:
        session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        upload_dir = UPLOAD_ROOT / session_id
        return [save_uploaded(f, upload_dir) for f in uploaded_photos]
    return None


def get_set_name() -> str:
    if source == "Bestaande set" and selected_set_folder:
        return selected_set_folder.name
    return f"upload_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


def collect_templates() -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for t in st.session_state.templates:
        path = t.get("path")
        role = (t.get("role") or "").strip()
        if path and Path(path).is_file() and role:
            out.append((path, role))
    return out


if dry_clicked or gen_clicked:
    input_paths = collect_input_paths()
    if not input_paths:
        st.error("Geen input foto's. Kies een set of upload foto's.")
    else:
        photos = build_photo_dicts(input_paths)
        actual_num = num_people if num_people is not None else len(photos)
        templates = collect_templates()

        # Validatie totaal aantal foto's
        if len(photos) + len(templates) > 16:
            st.error(f"{len(photos) + len(templates)} totaal foto's — gpt-image-1 limit is 16.")
        elif dry_clicked:
            prompt = build_full_prompt(
                preset_name=preset_name,
                num_people=actual_num,
                custom_notes=custom_notes,
                num_portraits=len(photos),
                templates=templates,
            )
            with st.expander("Volledige prompt", expanded=True):
                st.code(prompt, language=None)
                st.caption(f"{len(prompt.split())} woorden | "
                           f"{len(photos)} portretten + {len(templates)} templates")
        else:
            # Echte generatie
            set_name = get_set_name()
            new_results = []
            progress = st.progress(0.0, text="Voorbereiden...")
            for v in range(variations):
                progress.progress(
                    v / variations,
                    text=f"Genereren {v + 1}/{variations}...",
                )
                try:
                    generation = generate_group_photo(
                        input_photos=photos,
                        preset_name=preset_name,
                        num_people=actual_num,
                        custom_notes=custom_notes,
                        quality=quality,
                        size=size,
                        templates=templates,
                        input_fidelity=input_fidelity,
                        enhance=enhance_on,
                    )
                    result = save_result(
                        generation=generation,
                        input_photos=photos,
                        preset_name=preset_name,
                        set_name=set_name,
                        num_people=actual_num,
                        custom_notes=custom_notes,
                        quality=quality,
                        size=size,
                        templates=templates,
                        input_fidelity=input_fidelity,
                    )
                    cost = generation["cost_estimate_usd"]
                    st.session_state.session_cost += cost
                    new_results.append({
                        "output_path": result["output_path"],
                        "cost": cost,
                        "generation_id": result["generation_id"],
                    })
                except OpenAIError as e:
                    st.error(f"OpenAI error: {e}")
                    break
                except Exception as e:
                    st.error(f"Error: {type(e).__name__}: {e}")
                    break

            progress.progress(1.0, text="Klaar")
            st.session_state.last_results = new_results

if st.session_state.last_results:
    st.markdown("### Resultaat")
    n = len(st.session_state.last_results)
    cols_per_row = min(n, 3)
    for row_start in range(0, n, cols_per_row):
        row = st.session_state.last_results[row_start:row_start + cols_per_row]
        cols = st.columns(cols_per_row)
        for col, r in zip(cols, row):
            with col:
                if Path(r["output_path"]).exists():
                    st.image(r["output_path"], use_container_width=True)
                st.caption(f"${r['cost']:.4f} | {r['generation_id']}")

                sim_key = f"sim_{r['generation_id']}"
                if st.button("Bereken face_sim", key=f"btn_{sim_key}"):
                    with st.spinner("Face detection + embedding (kan 5-10s duren)..."):
                        sim = compute_face_sim(r["generation_id"])
                    st.session_state[sim_key] = sim

                if sim_key in st.session_state:
                    sim = st.session_state[sim_key]
                    if "error" in sim:
                        st.warning(sim["error"])
                    else:
                        match_str = "MATCH" if sim["avg"] >= 0.6 else "geen match"
                        st.metric("face_sim avg", f"{sim['avg']:.3f}",
                                  delta=f"{sim['matches']}/{sim['total']} matches",
                                  delta_color="off")
                        st.caption(f"min: {sim['min']:.3f} | threshold: 0.6 | {match_str}")
