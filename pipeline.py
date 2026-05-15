"""
pipeline.py — Core orchestration voor de family-photo generator.

Architectuur (volgt "AI Family Photo Generator — Complete Architecture Guide"):

  1. analyze_portrait(path)       → vision-output per portret (identity features)
  2. analyze_style_reference(path) → vision-output per style ref (aesthetic JSON)
  3. compile_master_prompt(...)    → gelaagde cinematic prompt
  4. generate_images(...)          → gpt-image-1 met input_fidelity=high
  5. save_result(...)              → output + metadata

Models in use:
  - VISION_MODEL  = gpt-4o (creative director brain)
  - IMAGE_MODEL   = gpt-image-1 (renderer)
  - JUDGE_MODEL   = gpt-4o (quality judge, Phase 2)
"""

import base64
import json
import os
from datetime import datetime
from pathlib import Path

import certifi
os.environ.setdefault("SSL_CERT_FILE", certifi.where())

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# === Model selection ===
VISION_MODEL = "gpt-4o"
IMAGE_MODEL = "gpt-image-1"
JUDGE_MODEL = "gpt-4o"  # Phase 2 — variant reranking

# === Hidden orchestration layers ===
HIDDEN_BASE_LAYER = (
    "Professional studio-quality portrait photography. Cinematic lighting. "
    "Authentic photographic textures. High detail throughout. Natural skin "
    "rendering with realistic pores and subtle imperfections. Sharp focus on "
    "every face. Coherent single scene, never a collage or split panel."
)

QUALITY_BOOSTERS = (
    "Photorealistic 4K-equivalent output. Razor-sharp face detail. Consistent "
    "lighting and color grading across all subjects. Professional retouching "
    "aesthetic. Anatomically correct hands and limbs — no warping, no extra "
    "or missing fingers."
)

COMPOSITION_GUIDANCE = (
    "Single unified photograph. Natural group arrangement with shoulders "
    "naturally overlapping. All subjects looking toward camera with composed, "
    "consistent expressions. Uniform lighting and color grading across all "
    "faces. ONE seamless scene — NOT a collage or multi-panel layout."
)

# === Pricing ===
QUALITY_COST_ESTIMATE = {
    "low": 0.011,
    "medium": 0.042,
    "high": 0.167,
}


# ===== Vision Analysis =====

PORTRAIT_ANALYSIS_PROMPT = """Analyze this photo. Detect every visible face. For each face, extract DETAILED identifying features that would allow precise visual reconstruction.

Return ONLY a JSON object:
{
  "face_count": <integer — count of clearly visible faces>,
  "subjects": [
    {
      "approximate_age": "e.g. early 20s, mid-30s, late 40s",
      "gender_presentation": "male / female / non-binary / not-clear",
      "ethnicity_appearance": "broad descriptor — northern European, southern European, east Asian, south Asian, west African, middle eastern, latin, mixed, etc.",
      "skin_tone": "fair / light / medium / olive / tan / brown / dark — be specific",
      "hair_color": "specific shade (e.g. 'platinum blonde', 'dark brown', 'auburn', 'chestnut')",
      "hair_length_style": "length AND style (e.g. 'long straight past shoulders', 'short curly above ears')",
      "eye_color": "blue / brown / hazel / green / grey",
      "eye_shape": "almond / round / hooded / monolid / downturned / upturned",
      "eyebrow_style": "thick / thin / arched / straight / dark / light",
      "nose_shape": "narrow / wide / button / aquiline / straight / slightly curved",
      "lip_shape": "full / thin / wide / cupid-bow / asymmetric",
      "face_shape": "oval / round / square / heart / diamond / long",
      "distinctive_marks": "freckles, beauty marks, dimples, scars, tattoos visible on face, or 'none'",
      "facial_hair": "clean-shaven / stubble / beard / mustache / goatee, or 'none'",
      "accessories": "glasses, earrings, piercings, hat, or 'none'",
      "position": "left / center / right (or front-left, back-center for layered groups)"
    }
  ]
}

Order subjects left-to-right. Be SPECIFIC and DESCRIPTIVE — these features will be used
to reconstruct the person's likeness. Use empty strings only when truly not visible.
Output ONLY the JSON, no prose."""

STYLE_ANALYSIS_PROMPT = """Analyze this image as a STYLE / AESTHETIC REFERENCE for image generation.

Return ONLY a JSON object:
{
  "era": "time period or aesthetic genre (e.g. '1980s glam studio', '1970s analog beach')",
  "lighting": "lighting characteristics in one sentence",
  "fashion": "clothing style and accessories",
  "hair_styling": "dominant hair characteristics if people visible",
  "color_palette": "dominant color tones",
  "texture": "image texture (analog grain, digital crisp, oil paint, etc.)",
  "composition": "framing and pose style",
  "mood": "emotional tone",
  "setting": "location or environment",
  "camera_quality": "camera/lens characteristics if relevant"
}

Be specific and visual. Use empty string for fields that don't apply.
Output ONLY the JSON, no prose."""


def _image_to_b64(path: str) -> tuple[str, str]:
    p = Path(path)
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    ext = p.suffix.lower().lstrip(".")
    mime = "jpeg" if ext == "jpg" else ext
    return b64, mime


def _vision_json_call(
    image_path: str,
    prompt: str,
    client: OpenAI,
    model: str = VISION_MODEL,
) -> dict:
    b64, mime = _image_to_b64(image_path)
    response = client.chat.completions.create(
        model=model,
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/{mime};base64,{b64}"},
                },
            ],
        }],
        max_completion_tokens=800,
        response_format={"type": "json_object"},
    )
    try:
        return json.loads(response.choices[0].message.content or "{}")
    except (json.JSONDecodeError, TypeError):
        return {}


def analyze_portrait(image_path: str, client: OpenAI | None = None) -> dict:
    """Vision-analyse een portret-foto. Return identity features dict."""
    client = client or OpenAI()
    return _vision_json_call(image_path, PORTRAIT_ANALYSIS_PROMPT, client)


def analyze_style_reference(image_path: str, client: OpenAI | None = None) -> dict:
    """Vision-analyse een style-reference. Return aesthetic cues dict."""
    client = client or OpenAI()
    return _vision_json_call(image_path, STYLE_ANALYSIS_PROMPT, client)


# ===== Prompt Compilation =====

_SUBJECT_FIELDS = (
    "approximate_age", "gender_presentation", "ethnicity_appearance", "skin_tone",
    "hair_color", "hair_length_style", "eye_color", "eye_shape",
    "eyebrow_style", "nose_shape", "lip_shape", "face_shape",
    "distinctive_marks", "facial_hair", "accessories", "position",
    # legacy keys
    "hair", "facial_features",
)


def _format_subject_parts(subj: dict) -> list[str]:
    """Pak alle non-empty identity-fields uit een subject-dict (incl. legacy keys)."""
    parts = []
    seen_legacy_for = set()
    for key in _SUBJECT_FIELDS:
        val = subj.get(key, "")
        if not (val and isinstance(val, str) and val.strip()):
            continue
        if val.lower() in ("not-clear", "none", "n/a"):
            continue
        parts.append(f"{key.replace('_', ' ')}: {val.strip()}")
    return parts


def _compute_total_people(
    portrait_paths: list[str],
    portrait_analyses: list[dict],
) -> int:
    """Bereken totaal aantal personen uit vision-output. Fallback op bestand-count.

    Voor crops uit split-mode (filename eindigt op _faceN) clamp face_count naar 1 —
    overlap met buren kan anders zorgen voor dubbeltelling.
    """
    if not portrait_analyses:
        return len(portrait_paths)
    total = 0
    for path, analysis in zip(portrait_paths, portrait_analyses):
        is_split_crop = "_face" in Path(path).stem
        fc = (analysis or {}).get("face_count")
        if isinstance(fc, int) and fc > 0:
            if is_split_crop:
                total += 1  # clamp: split-crop = 1 persona
            else:
                total += fc
        elif (analysis or {}).get("subjects"):
            n = len(analysis["subjects"])
            total += 1 if is_split_crop else n
        else:
            total += 1
    return total if total > 0 else len(portrait_paths)


def _strip_article(s: str) -> str:
    """Strip leading 'a '/'an ' — handig wanneer we 'into a single X' gebruiken."""
    s = (s or "").lstrip()
    for art in ("an ", "a "):
        if s.lower().startswith(art):
            return s[len(art):]
    return s


def _build_task_opener(
    total_people: int,
    num_input_photos: int,
    preset_era: str,
) -> str:
    """Genereer contextbewuste task-zin op basis van input-structuur."""
    clamp = (
        f" The output must contain EXACTLY {total_people} "
        f"{'person' if total_people == 1 else 'people'} — no more, no fewer."
    )
    if total_people <= 1:
        return (
            f"Create {preset_era} of the single person from the uploaded reference photo."
            + clamp
        )
    if num_input_photos == 1:
        return (
            f"Recreate the {total_people} people from the uploaded group photo "
            f"in the style of {preset_era}."
            + clamp
        )
    return (
        f"Combine the {total_people} people from the {num_input_photos} uploaded "
        f"reference photos into a single {_strip_article(preset_era)}."
        + clamp
    )


def compile_master_prompt(
    portrait_paths: list[str],
    preset: dict | None,
    custom_prompt: str | None,
    portrait_analyses: list[dict],
    style_analyses: list[dict],
    style_refs: list[tuple[str, str]],
    style_refs_in_api: bool = False,
) -> tuple[str, int]:
    """Build de gelaagde cinematic prompt.

    Returns (prompt, total_people_count). total_people wordt afgeleid van
    vision-output (face_count), niet van aantal bestanden.

    Layers in volgorde:
      1. AESTHETIC FOUNDATION   (hidden base — altijd)
      2. TASK                   (dynamische opener)
      3. SUBJECTS               (gegroepeerd per inputfoto)
      4. IDENTITY PRESERVATION  (harde constraint)
      5. STYLE SPECIFICATION    (preset cues)
      6. STYLE REFERENCE        (per ref vision-output)
      7. COMPOSITION            (extra emphasis)
      8. QUALITY                (boosters)
      9. AESTHETIC TARGET       (closing "should feel like")
    """
    style_analyses = style_analyses or []
    style_refs = style_refs or []
    portrait_analyses = portrait_analyses or []
    portrait_paths = portrait_paths or []

    num_input_photos = len(portrait_paths)
    total_people = _compute_total_people(portrait_paths, portrait_analyses)

    blocks: list[str] = []

    # 1. Aesthetic foundation
    blocks.append("=== AESTHETIC FOUNDATION ===\n" + HIDDEN_BASE_LAYER)

    # 2. Task opener — dynamic
    if preset:
        era = preset.get("era") or "a professional group portrait"
        task = _build_task_opener(total_people, num_input_photos, era)
    else:
        photo_word = "photo" if num_input_photos == 1 else "photos"
        task = (
            f"Create a portrait depicting all {total_people} people from the "
            f"{num_input_photos} uploaded {photo_word}, following this creative "
            f"direction:\n\n{(custom_prompt or '').strip()}"
        )
    blocks.append("=== TASK ===\n" + task)

    # 3. Subjects — gegroepeerd per inputfoto
    if portrait_analyses:
        lines = [f"=== SUBJECTS ({total_people} total people to depict) ==="]
        lines.append(
            f"The first {num_input_photos} reference image(s) contain the people who "
            "must appear in the output. Identity features per photo:"
        )
        person_idx = 0
        for photo_idx, (path, analysis) in enumerate(
            zip(portrait_paths, portrait_analyses), 1
        ):
            filename = Path(path).name
            subjects = (analysis or {}).get("subjects") or []
            n_in_photo = len(subjects)

            if n_in_photo == 0:
                lines.append(f"\nPhoto {photo_idx} ({filename}): no faces clearly visible")
                continue

            person_word = "person" if n_in_photo == 1 else "people"
            lines.append(
                f"\nPhoto {photo_idx} ({filename}) — {n_in_photo} {person_word}:"
            )
            for subj in subjects:
                person_idx += 1
                parts = _format_subject_parts(subj)
                if parts:
                    lines.append(f"  Person {person_idx}: " + "; ".join(parts))
                else:
                    lines.append(f"  Person {person_idx}: (no clear features extracted)")

        lines.append("")
        lines.append(
            f"All {max(person_idx, total_people)} people listed above must appear in "
            "the final output, each retaining their individual identity."
        )
        blocks.append("\n".join(lines))

    # 4. Identity preservation — hard constraint, repeated for emphasis
    blocks.append(
        "=== IDENTITY PRESERVATION (CRITICAL — HIGHEST PRIORITY) ===\n"
        "Each output face MUST match the corresponding reference portrait face EXACTLY at the pixel level.\n"
        "\n"
        "The input image includes an alpha mask (when provided). Opaque regions in that mask "
        "are SACROSANCT — face pixels must be carried through unchanged. Treat the masked face "
        "areas as if they cannot be repainted.\n"
        "\n"
        "Specifically preserve:\n"
        "  - Exact face shape and structure (jawline, cheekbones, forehead)\n"
        "  - Exact eye shape, eye color, inter-eye distance, eyebrow shape and density\n"
        "  - Exact nose shape and width\n"
        "  - Exact lip shape, mouth width, and existing lip color\n"
        "  - Exact skin tone, undertone, and texture\n"
        "  - Existing distinctive marks (freckles, beauty marks, scars, dimples) — keep them\n"
        "  - Existing facial expression (smile, neutrality, etc.)\n"
        "\n"
        "What CAN change: HAIR styling around the face (cut, volume, period-appropriate length, "
        "color may shift), clothing on the body, makeup ADDITION (but not face shape modification), "
        "accessories, background, lighting, color grading.\n"
        "\n"
        "What MUST NOT change: any pixel inside the preserved face mask. No retouching. No "
        "smoothing. No idealizing. No 'beauty filter'. No 'model face'. The output must look "
        "like the SAME person captured in a different setting — not a similar-looking person."
    )

    # 5. Style specification (preset cues)
    if preset:
        lines = ["=== STYLE SPECIFICATION ==="]
        if preset.get("era"):
            lines.append(f"Era: {preset['era']}")
        cue_groups = [
            ("Hair", preset.get("hair_cues", [])),
            ("Fashion", preset.get("fashion_cues", [])),
            ("Lighting", preset.get("lighting_cues", [])),
            ("Texture", preset.get("texture_cues", [])),
        ]
        for label, cues in cue_groups:
            if cues:
                lines.append(f"\n{label}:")
                for cue in cues:
                    lines.append(f"  - {cue}")
        if preset.get("backdrop"):
            lines.append(f"\nBackdrop: {preset['backdrop']}")
        blocks.append("\n".join(lines))

    # 6. Style reference analyses — twee formaten afhankelijk van of het image meegestuurd wordt
    if style_refs:
        if style_refs_in_api:
            # Image gaat mee naar API: vertel het model welke image-positie het is + waarschuw
            lines = ["=== STYLE REFERENCE IMAGES (AESTHETIC GUIDES ONLY) ==="]
            lines.append(
                f"The following reference image(s) come AFTER the {num_input_photos} "
                "portrait photo(s) in the input list. They are AESTHETIC GUIDES ONLY. "
                "ABSOLUTE RULE: do NOT include any person visible in these reference "
                "images in the output. The output contains ONLY the people from the "
                "portrait reference images above."
            )
            for idx, (path, role) in enumerate(style_refs):
                img_num = num_input_photos + idx + 1
                filename = Path(path).name
                lines.append(f"\nImage {img_num} ({filename}) — role: {role}")
                analysis = style_analyses[idx] if idx < len(style_analyses) else {}
                if analysis:
                    cues = [f"  - {k.replace('_',' ')}: {v.strip()}"
                            for k, v in analysis.items()
                            if v and isinstance(v, str) and v.strip()]
                    if cues:
                        lines.append("Visual cues from this reference:")
                        lines.extend(cues)
        else:
            # Image NIET meegestuurd: alleen vision-tekst gebruiken — geen image-position pointers
            lines = ["=== STYLE DIRECTION (text-extracted from reference images) ==="]
            lines.append(
                "The aesthetic style for this output has been analyzed from style reference "
                "image(s). These references are NOT in the input — only their extracted "
                "visual language is provided here. The output contains ONLY the people from "
                "the portrait reference images above; no other people."
            )
            for idx, (path, role) in enumerate(style_refs):
                filename = Path(path).name
                lines.append(f"\nReference '{filename}' — intent: {role}")
                analysis = style_analyses[idx] if idx < len(style_analyses) else {}
                if analysis:
                    cues = [f"  - {k.replace('_',' ')}: {v.strip()}"
                            for k, v in analysis.items()
                            if v and isinstance(v, str) and v.strip()]
                    if cues:
                        lines.append("Extracted style elements:")
                        lines.extend(cues)
        blocks.append("\n".join(lines))

    # 7. Composition
    blocks.append("=== COMPOSITION ===\n" + COMPOSITION_GUIDANCE)

    # 8. Quality boosters
    blocks.append("=== QUALITY ===\n" + QUALITY_BOOSTERS)

    # 9. Aesthetic target (closing)
    if preset and preset.get("aesthetic_feel"):
        blocks.append(
            "=== AESTHETIC TARGET ===\n"
            f"The final image should feel authentic to: {preset['aesthetic_feel']}."
        )

    return "\n\n".join(blocks), total_people


# ===== Image Generation =====

def generate_images(
    portrait_paths: list[str],
    style_ref_paths: list[str],
    prompt: str,
    quality: str = "high",
    size: str = "1536x1024",
    input_fidelity: str = "high",
    n: int = 1,
    send_style_refs_to_api: bool = False,
    mask_path: str | None = None,
    client: OpenAI | None = None,
) -> dict:
    """Roep gpt-image-1 aan met portretten + optionele style refs + optionele mask.

    mask_path: optioneel PNG-mask voor face preservation. Werkt alleen bij ÉÉN
        portrait_path (gpt-image-1 mask is per-image). In de mask blijven opaque
        pixels onveranderd; transparante pixels worden door de prompt geherinterpreteerd.
    send_style_refs_to_api: default False. Style refs gaan NIET naar de image-API,
        alleen hun vision-geanalyseerde tekst-beschrijving zit in de prompt.
    """
    client = client or OpenAI()

    if mask_path and len(portrait_paths) != 1:
        raise ValueError(
            "Mask vereist exact 1 portrait_path (mask is per-image). "
            "Gebruik --face-mode none bij --use-mask, en upload één groepsfoto."
        )

    handles = [open(p, "rb") for p in portrait_paths]
    if send_style_refs_to_api:
        handles += [open(p, "rb") for p in style_ref_paths]

    mask_handle = open(mask_path, "rb") if mask_path else None
    edit_kwargs = dict(
        model=IMAGE_MODEL,
        image=handles,
        prompt=prompt,
        quality=quality,
        size=size,
        input_fidelity=input_fidelity,
        n=n,
    )
    if mask_handle is not None:
        edit_kwargs["mask"] = mask_handle

    try:
        response = client.images.edit(**edit_kwargs)
    finally:
        for h in handles:
            h.close()
        if mask_handle is not None:
            mask_handle.close()

    images = [base64.b64decode(d.b64_json) for d in response.data]
    cost = n * QUALITY_COST_ESTIMATE.get(quality, 0.17)
    usage = getattr(response, "usage", None)

    return {
        "images": images,
        "cost_usd": cost,
        "usage": usage.model_dump() if usage and hasattr(usage, "model_dump") else None,
    }


# ===== Save Result =====

def save_result(
    images: list[bytes],
    portrait_paths: list[str],
    style_ref_paths: list[str],
    preset_name: str | None,
    preset: dict | None,
    custom_prompt: str | None,
    portrait_analyses: list[dict],
    style_analyses: list[dict],
    prompt: str,
    quality: str,
    size: str,
    input_fidelity: str,
    cost_usd: float,
    usage: dict | None,
    original_portrait_paths: list[str] | None = None,
) -> dict:
    """Sla output PNG(s) en metadata.json op in results/<timestamp>_<label>/."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    label = preset_name or "custom"
    out_dir = Path("results") / f"{timestamp}_{label}"
    out_dir.mkdir(parents=True, exist_ok=True)

    output_paths: list[str] = []
    for i, img in enumerate(images, 1):
        name = f"output_{i}.png" if len(images) > 1 else "output.png"
        path = out_dir / name
        path.write_bytes(img)
        output_paths.append(str(path))

    metadata = {
        "timestamp": timestamp,
        "preset_name": preset_name,
        "preset_definition": preset,
        "custom_prompt": custom_prompt,
        "portrait_inputs": portrait_paths,
        "original_portrait_inputs": original_portrait_paths,
        "style_reference_inputs": style_ref_paths,
        "portrait_analyses": portrait_analyses,
        "style_analyses": style_analyses,
        "compiled_prompt": prompt,
        "quality": quality,
        "size": size,
        "input_fidelity": input_fidelity,
        "cost_usd": cost_usd,
        "usage": usage,
        "output_paths": output_paths,
        "model_versions": {
            "vision": VISION_MODEL,
            "image": IMAGE_MODEL,
        },
    }
    (out_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )

    return {
        "output_dir": str(out_dir),
        "output_paths": output_paths,
        "cost_usd": cost_usd,
    }
