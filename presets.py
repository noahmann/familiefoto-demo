"""
Style preset library — structured atomic cues per preset.

Elke preset is een dict met:
- naam: NL display-naam
- description: korte uitleg
- era: tijdsperiode / aesthetic genre
- hair_cues: list van haarstyling-cues
- fashion_cues: list van kleding/accessoires-cues
- lighting_cues: list van belichtingsstijl-cues
- texture_cues: list van beeldtextuur-cues
- backdrop: achtergrond-beschrijving
- aesthetic_feel: afsluitende "should feel like" zin

De compiler in pipeline.py combineert deze met vision-output van portretten
en eventuele style-references tot een gelaagde master-prompt.
"""

PRESETS = {
    "80s_glam": {
        "naam": "Jaren 80 Glam Studio",
        "description": (
            "Glamoureus jaren-80 studioportret — grote haren, neon, denim, "
            "JCPenney / Sears nostalgie."
        ),
        "era": "an authentic late 1980s glam studio group portrait",
        "hair_cues": [
            "exaggerated teased volumous hairstyles",
            "mullets on male subjects",
            "perms and big curls on female subjects",
            "hairspray-set body and lift, slightly wild texture",
        ],
        "fashion_cues": [
            "retro acid-washed denim jackets",
            "leopard print fabric accents",
            "neon-color earrings and accessories",
            "leather and mesh layered pieces",
            "chunky statement jewelry, large hoop earrings, triangle geometric earrings",
            "shoulder pads and bold blazers where appropriate",
            "gold chain necklaces",
        ],
        "lighting_cues": [
            "warm tungsten studio lighting with soft diffusion",
            "subtle rim lighting on hair",
            "JCPenney mall-studio softness with slight bloom",
            "even key light, minimal harsh shadows on faces",
        ],
        "texture_cues": [
            "subtle analog film grain",
            "soft focus diffusion characteristic of late-80s studio photography",
            "warm saturated color palette with amber and brown tones",
        ],
        "backdrop": (
            "classic warm brown gradient portrait studio backdrop with "
            "subtle mottled texture"
        ),
        "aesthetic_feel": (
            "a late 1980s portrait studio session photographed on analog film, "
            "evoking JCPenney / Sears / Olan Mills family-portrait nostalgia"
        ),
    },

    "royal_oil": {
        "naam": "Koninklijk Olieverf Portret",
        "description": (
            "Klassiek olieverf-groepsportret in stijl 17e-18e eeuwse hofschilders."
        ),
        "era": "a 17th-18th century European royal oil group portrait painting",
        "hair_cues": [
            "period-appropriate elaborate styling",
            "powdered wigs OR natural curled styles depending on subject's era fit",
        ],
        "fashion_cues": [
            "velvet robes in deep burgundy and royal blue",
            "ermine-trimmed cloaks with white-and-black fur detail",
            "brocade gowns with elaborate gold embroidery",
            "ruffled lace collars and cuffs",
            "embroidered silk waistcoats with mother-of-pearl buttons",
            "ceremonial sashes and royal orders/medals",
            "fine kid leather gloves",
        ],
        "lighting_cues": [
            "dramatic chiaroscuro from single warm light source upper-left",
            "deep velvet shadows in background",
            "golden glow on faces and rich fabrics",
        ],
        "texture_cues": [
            "visible oil brushwork on canvas",
            "fine glazing on faces with photorealistic feature retention",
            "rich impasto paint texture on garments",
            "subtle craquelure aging",
        ],
        "backdrop": (
            "palace interior — heavy draped curtains in deep red and gold, "
            "marble columns, distant arched window with landscape view"
        ),
        "aesthetic_feel": (
            "a museum-grade Old Master oil portrait in the style of Velázquez, "
            "Van Dyck, and Gainsborough — faces remain photorealistically "
            "recognizable despite the painterly medium"
        ),
    },

    "space_crew": {
        "naam": "Ruimteschip Bemanning",
        "description": "Cinematisch sci-fi bemanningsportret op een interstellair ruimteschip.",
        "era": "a cinematic near-future sci-fi crew group portrait",
        "hair_cues": [],
        "fashion_cues": [
            "matching fitted technical-fabric crew jumpsuits OR military-style jackets",
            "shoulder rank insignia and ship-emblem patches",
            "utility harnesses with holstered tools",
            "navy blue / charcoal / deep red uniforms with metallic silver-or-gold accents",
            "high tactical boots visible at shins",
        ],
        "lighting_cues": [
            "cool blue-white key lighting from above",
            "accent fill from holographic displays",
            "subtle cyan and orange rim lighting (Mass Effect / Star Trek aesthetic)",
        ],
        "texture_cues": [
            "slight atmospheric haze",
            "soft lens flares from glowing screens",
            "cinematic shallow depth of field on background tech",
        ],
        "backdrop": (
            "futuristic spaceship bridge or hangar — visible control panels with "
            "glowing holographic readouts, viewport showing nebula and stars, "
            "exposed engineering bulkheads"
        ),
        "aesthetic_feel": (
            "a Star Trek / Mass Effect / The Expanse heroic crew portrait. "
            "CRITICAL: helmets and visors are OFF or tucked under-arm — every "
            "face is fully visible and recognizable"
        ),
    },

    "renaissance": {
        "naam": "Renaissance Schilderij",
        "description": "Renaissance schilderij in stijl Botticelli / Da Vinci / Raphael.",
        "era": "an Italian Renaissance group portrait painting in the style of the 15th-16th century",
        "hair_cues": [
            "period-appropriate styles with ribbons, pearls, or simple parted center",
        ],
        "fashion_cues": [
            "richly embroidered velvet doublets and gowns",
            "puffed sleeves with slashed decoration revealing white fabric beneath",
            "linen chemise visible at neckline",
            "gold chains and pendants with religious medallions",
            "simple cap or beret on male subjects",
        ],
        "lighting_cues": [
            "soft directional natural light, as if from a window",
            "subtle sfumato modeling on faces (soft transitions, no hard edges)",
            "warm overall tone with cool shadow accents",
        ],
        "texture_cues": [
            "egg tempera or oil paint texture on aged canvas",
            "fine cracquelure aging on surface",
            "delicate brushwork detail in fabrics",
        ],
        "backdrop": (
            "softly painted distant landscape with rolling hills and a winding river, "
            "OR classical architectural interior with columns"
        ),
        "aesthetic_feel": (
            "a Renaissance master oil painting (Botticelli, Leonardo, Raphael) "
            "with characteristic sfumato and warm tonality — faces remain "
            "photorealistically recognizable"
        ),
    },

    "vogue_editorial": {
        "naam": "Vogue Editorial",
        "description": "High-fashion editorial portretfotografie, magazine-cover kwaliteit.",
        "era": "a contemporary Vogue-style editorial fashion group portrait photograph",
        "hair_cues": [
            "high-fashion sleek or sculpted hairstyles",
            "either pulled-back severity or controlled tousled volume",
        ],
        "fashion_cues": [
            "designer haute couture pieces",
            "monochromatic palette OR single bold statement color",
            "minimalist but striking accessories",
            "tailored silhouettes",
        ],
        "lighting_cues": [
            "controlled studio lighting with sharp shadows",
            "single key light for dramatic facial modeling",
            "minimal fill, dramatic falloff to shadow",
        ],
        "texture_cues": [
            "crisp medium-format digital clarity",
            "rich color depth",
            "smooth high-end skin retouching characteristic of fashion editorial",
        ],
        "backdrop": (
            "seamless paper backdrop in neutral grey or rich saturated single color"
        ),
        "aesthetic_feel": (
            "a Vogue editorial fashion shoot — confident composition, "
            "magazine-cover sharpness, designer presence"
        ),
    },

    "vintage_hollywood": {
        "naam": "Vintage Hollywood",
        "description": "Klassiek zwart-wit Hollywood studio glamour portret jaren 40-50.",
        "era": "a classic 1940s-1950s Hollywood studio group portrait",
        "hair_cues": [
            "victory rolls, finger waves, or sleek pompadours",
            "period-correct sculpted styling",
        ],
        "fashion_cues": [
            "tailored suits with wide lapels for male subjects",
            "elegant evening gowns or fitted dresses for female subjects",
            "fur stoles, pearl necklaces, satin gloves",
            "bow ties and pocket squares",
        ],
        "lighting_cues": [
            "classic three-point Hollywood lighting",
            "strong key light with dramatic shadow",
            "subtle hair light separating subject from background",
            "Rembrandt lighting on faces",
        ],
        "texture_cues": [
            "high-contrast black-and-white silver gelatin print quality",
            "deep blacks and bright whites with rich mid-tones",
            "subtle film grain of large-format film",
        ],
        "backdrop": "soft black gradient backdrop or art-deco motif",
        "aesthetic_feel": (
            "a classic black-and-white Hollywood studio portrait by photographers "
            "like George Hurrell — dramatic, glamorous, and timeless"
        ),
    },
}
