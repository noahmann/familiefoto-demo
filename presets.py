"""
Preset definitions for AI Groepsfoto Generator demo.

Elke preset heeft:
- naam: NL display-naam
- beschrijving: korte uitleg voor klant
- prompt_template: prompt voor gpt-image-1 met {num_people} en {custom_notes} placeholders
- style_keywords: gestructureerde dict met visuele elementen (handig voor prompt-iteratie)

Gebruik in generator.py:
    preset = PRESETS["jaren_80"]
    prompt = preset["prompt_template"].format(num_people=4, custom_notes="warm avondlicht")
"""

PRESETS = {
    "jaren_80": {
        "naam": "Jaren 80 Glamour",
        "beschrijving": (
            "Glamoureus jaren-80 studioportret in JCPenney/Olan Mills stijl — "
            "grote haren, schoudervullingen, neonlicht. Herkenbare gezichten, "
            "tijdsgeest van toen."
        ),
        "prompt_template": (
            "A professional late-1980s glamour group portrait photograph of "
            "{num_people} people from the reference images.\n\n"
            "PRESERVATION (critical):\n"
            "Carefully preserve each person's exact facial features — eye shape, "
            "nose structure, mouth shape, jawline, skin tone, and approximate age — "
            "from the reference images. Each person must be immediately recognizable "
            "as themselves to their own family members. Do NOT blend or generalize "
            "faces; each face stays distinct and identifiable.\n\n"
            "STYLE:\n"
            "- Era: late 1980s glamour studio portrait, JCPenney / Sears / Olan Mills "
            "family-portrait aesthetic\n"
            "- Hair: big voluminous teased styles, perms, side ponytails, mullets, "
            "hairspray-set volume, appropriate to each person's gender and age\n"
            "- Clothing: bold shoulder pads, oversized blazers, acid-wash denim, "
            "leather jackets, neon-accent sweaters, pastel knits, chunky statement "
            "jewelry, large hoop or geometric earrings\n"
            "- Makeup (where appropriate): bold blush, blue or pink eyeshadow, "
            "glossy lips\n"
            "- Background: classic studio portrait backdrop — soft peach/teal/grey "
            "gradient, or laser-grid neon backdrop\n"
            "- Lighting: soft warm key light with subtle rim lighting, slight glow "
            "and bloom for nostalgic 'mall studio' softness\n\n"
            "COMPOSITION:\n"
            "Natural group arrangement, shoulders overlapping, all subjects looking "
            "toward camera with relaxed posed smiles. Consistent lighting and color "
            "grading across all faces. One single coherent scene — NOT a collage or "
            "multi-panel layout.\n\n"
            "QUALITY:\n"
            "High-resolution, sharp focus on faces, subtle nostalgic film grain, "
            "warm saturated 1980s color palette.\n\n"
            "ADDITIONAL NOTES: {custom_notes}"
        ),
        "style_keywords": {
            "kleding": "shoulder pads, oversized blazers, acid-wash denim, leather jackets, neon sweaters, chunky jewelry",
            "haar": "big teased hair, perms, side ponytails, mullets, hairspray volume",
            "setting": "studio backdrop with peach/teal gradient or laser-grid neon",
            "lighting": "soft warm key light with rim lighting, glow and bloom",
            "sfeer": "JCPenney mall-studio glamour, posed and saturated",
        },
    },

    "royal_portrait": {
        "naam": "Koninklijk Portret",
        "beschrijving": (
            "Klassiek olieverf-groepsportret in de stijl van 17e/18e eeuwse "
            "Europese hofschilders. Koninklijke gewaden, dramatische belichting. "
            "Gezichten blijven herkenbaar, geschilderd in Old Master techniek."
        ),
        "prompt_template": (
            "A classical European royal oil painting group portrait of {num_people} "
            "people from the reference images, in the style of 17th–18th century "
            "court painters such as Velázquez, Van Dyck, and Gainsborough.\n\n"
            "PRESERVATION (critical):\n"
            "Each person's exact facial features (eye shape, nose, mouth, jawline, "
            "skin tone, hair color, approximate age) must be preserved from the "
            "reference images. Render them in the painterly oil-on-canvas style, "
            "BUT each subject must remain immediately recognizable to their own "
            "family. Do NOT blend, idealize, or generalize faces. The painted "
            "treatment applies to medium and clothing, not to facial identity.\n\n"
            "STYLE:\n"
            "- Medium: oil paint on canvas, visible brushwork, classical Old Master "
            "technique, fine glazing on faces\n"
            "- Clothing: full royal regalia — velvet robes, ermine-trimmed cloaks, "
            "brocade gowns with embroidery, ruffled lace collars, embroidered "
            "waistcoats, silk breeches, fine gloves\n"
            "- Accessories: tasteful crowns or coronets where appropriate, jeweled "
            "necklaces, ceremonial sashes, royal orders and medals, an ornate fan "
            "or scepter as a prop\n"
            "- Background: palace interior — heavy draped curtains in deep red and "
            "gold, marble columns, distant landscape through an arched window\n"
            "- Lighting: dramatic chiaroscuro, single warm light source from upper "
            "left, deep velvet shadows, golden glow on faces and fabrics\n"
            "- Color palette: deep burgundy, royal blue, gold, ivory, forest green\n\n"
            "COMPOSITION:\n"
            "Formal dignified group arrangement — taller figures slightly behind, "
            "hands resting on shoulders or holding props. Subjects look toward "
            "viewer with composed regal expressions. Single unified painting, "
            "NOT a collage.\n\n"
            "QUALITY:\n"
            "Museum-grade oil portrait, fine brushwork visible on close inspection, "
            "rich texture in velvet and brocade, photorealistic recognizable faces "
            "rendered in painterly Old Master style.\n\n"
            "ADDITIONAL NOTES: {custom_notes}"
        ),
        "style_keywords": {
            "kleding": "velvet robes, ermine cloaks, brocade gowns, ruffled lace collars, embroidered waistcoats",
            "accessoires": "crowns/coronets, jeweled necklaces, sashes, royal orders, ornate fan or scepter",
            "setting": "palace interior, draped red-and-gold curtains, marble columns, arched window",
            "lighting": "dramatic chiaroscuro, single warm light from upper left, deep shadows",
            "sfeer": "Old Master oil painting, dignified, regal",
        },
    },

    "space_crew": {
        "naam": "Ruimteschip Bemanning",
        "beschrijving": (
            "Cinematisch sci-fi bemanningsportret op een interstellair ruimteschip. "
            "Bijpassende uniformen, futuristische brug. Helmen af — gezichten blijven "
            "volledig herkenbaar."
        ),
        "prompt_template": (
            "A cinematic sci-fi crew portrait photograph of {num_people} people "
            "from the reference images, posed as the crew of an interstellar "
            "spaceship.\n\n"
            "PRESERVATION (critical):\n"
            "Each person's exact facial features (eye shape, nose, mouth, jawline, "
            "skin tone, hair texture and color, approximate age) must be preserved "
            "from the reference images. They must remain immediately recognizable. "
            "HELMETS AND VISORS MUST BE OFF OR OPEN — full unobstructed faces are "
            "required. Do NOT stylize, blend, or generalize faces. Helmets, if shown "
            "at all, are tucked under an arm or set on equipment beside the subject.\n\n"
            "STYLE:\n"
            "- Setting: futuristic spaceship bridge or hangar — control panels with "
            "glowing holographic readouts, viewport showing nebula and stars, exposed "
            "engineering bulkheads with cables and rivets\n"
            "- Clothing: matching crew uniforms — fitted technical-fabric jumpsuits "
            "or military-style jackets with shoulder rank insignia, utility harnesses, "
            "high boots; or partial space suits with helmets removed\n"
            "- Color scheme: navy blue, charcoal, or deep red uniforms with metallic "
            "silver or gold accents\n"
            "- Lighting: cool blue-white key lighting from above, accent fill from "
            "holographic displays, subtle cyan and orange rim lighting (Star Trek / "
            "Mass Effect / The Expanse aesthetic)\n"
            "- Atmosphere: slight atmospheric haze, soft lens flares from glowing "
            "screens, shallow depth of field defocusing background tech\n\n"
            "COMPOSITION:\n"
            "Heroic crew lineup — slight low-angle hero shot, confident expressions "
            "ranging from determined to warmly friendly, natural overlapping "
            "arrangement, hands resting on equipment or holstered tools. Single "
            "unified scene, NOT a collage.\n\n"
            "QUALITY:\n"
            "Cinematic photorealistic 4K, razor-sharp focus on faces, shallow depth "
            "of field, vibrant colored lighting reflections, subtle film-grain "
            "texture.\n\n"
            "ADDITIONAL NOTES: {custom_notes}"
        ),
        "style_keywords": {
            "kleding": "matching crew jumpsuits or jackets with rank insignia, utility harnesses, high boots",
            "setting": "spaceship bridge or hangar with holographic panels, nebula viewport, engineering bulkheads",
            "lighting": "cool blue-white key, holographic accent fill, cyan/orange rim lighting",
            "sfeer": "Star Trek / Mass Effect / The Expanse heroic crew shot",
            "kritiek": "helmets off or removed — full faces always visible",
        },
    },
}


def get_preset(name: str) -> dict:
    """Haal een preset op met duidelijke error als naam niet bestaat."""
    if name not in PRESETS:
        beschikbaar = ", ".join(PRESETS.keys())
        raise ValueError(
            f"Onbekende preset: '{name}'. Beschikbare presets: {beschikbaar}"
        )
    return PRESETS[name]


def build_prompt(preset_name: str, num_people: int, custom_notes: str = "") -> str:
    """Bouw de uiteindelijke prompt door placeholders in te vullen."""
    preset = get_preset(preset_name)
    notes = custom_notes.strip() if custom_notes else "(none)"
    return preset["prompt_template"].format(num_people=num_people, custom_notes=notes)


if __name__ == "__main__":
    # Snelle smoke-test: print alle presets ter controle
    for key, preset in PRESETS.items():
        print(f"\n{'=' * 60}")
        print(f"PRESET: {key} — {preset['naam']}")
        print(f"{'=' * 60}")
        print(f"Beschrijving: {preset['beschrijving']}\n")
        print("--- VOORBEELD-PROMPT (4 personen, geen notes) ---")
        print(build_prompt(key, num_people=4))
        woorden = len(build_prompt(key, num_people=4).split())
        print(f"\n[Aantal woorden in prompt: {woorden}]")
