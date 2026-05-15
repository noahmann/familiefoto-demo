# Familiefoto Demo — AI Group Portrait Generator

CLI tool dat losse portretfoto's + (optionele) style references combineert tot
één gestylede groepsfoto. Volgt de architectuur uit
`# AI Family Photo Generator — Compl.txt`.

## Pipeline

```
1. Upload images
   ↓
2. Vision analysis (gpt-4o)
   - analyze each portrait → identity features per person
   - analyze each style reference → aesthetic JSON
   ↓
3. Master prompt compilation
   - hidden base layer + task + subjects + identity preservation
   - + style spec + reference cues + composition + quality + closing
   ↓
4. Image generation (gpt-image-1)
   - input_fidelity=high
   - quality=high, size=1536x1024
   - n=1..4 variants
   ↓
5. Output to results/<timestamp>_<preset>/
   - output.png + metadata.json (incl. full compiled prompt)
```

## Setup

```powershell
# 1. Virtual env + dependencies
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. API key
copy .env.example .env
notepad .env  # vul OPENAI_API_KEY in
```

## Gebruik

```powershell
# Activeer venv eerst
.venv\Scripts\Activate.ps1

# 1 portret + preset
python generate.py --portrait test-foto-sets/algemeen/manlos1.png --preset 80s_glam

# Meerdere portretten
python generate.py --portrait p1.jpg --portrait p2.jpg --portrait p3.jpg --preset royal_oil

# Hele folder
python generate.py --portraits-dir test-foto-sets/set-1-koppel --preset 80s_glam

# Met style reference
python generate.py --portrait p1.jpg --preset 80s_glam ^
    --style-ref refs/jcpenney80s.jpg "use this lighting and color palette"

# Custom prompt
python generate.py --portrait p1.jpg --custom "make us look like astronauts on Mars"

# 4 variaties
python generate.py --portrait p1.jpg --preset 80s_glam --n 4

# Dry-run: zie de gecompileerde prompt zonder API-call
python generate.py --portrait p1.jpg --preset 80s_glam --dry-run
```

## Beschikbare presets

| Key | Naam |
|---|---|
| `80s_glam` | Jaren 80 Glam Studio |
| `royal_oil` | Koninklijk Olieverf Portret |
| `space_crew` | Ruimteschip Bemanning |
| `renaissance` | Renaissance Schilderij |
| `vogue_editorial` | Vogue Editorial |
| `vintage_hollywood` | Vintage Hollywood |

Definities in [presets.py](presets.py) — gestructureerd per cue-categorie
(hair, fashion, lighting, texture, backdrop, aesthetic_feel).

## Kosten

- Vision analysis: ~$0,003 per foto (gpt-4o)
- Image generation: ~$0,17 per high-quality 1024x1024 (gpt-image-1)
- Typical run met 3 portretten + 1 style ref + 1 variant: **~$0,19**

## Folder-structuur

```
familiefoto-demo/
├── pipeline.py              # vision analysis + prompt compiler + image gen
├── generate.py              # CLI entry point
├── presets.py               # style preset library
├── requirements.txt
├── .env                     # OPENAI_API_KEY (gitignored)
├── test-foto-sets/          # input photos
│   ├── algemeen/            # source pool
│   └── set-*/               # categorized subsets
├── templates/               # optional style references
└── results/                 # outputs (gitignored)
    └── <timestamp>_<preset>/
        ├── output.png
        └── metadata.json
```

## Models in use

| Taak | Model |
|---|---|
| Vision analysis (portraits + style refs) | `gpt-4o` |
| Image generation | `gpt-image-1` |
| Quality reranking (Phase 2, optioneel) | `gpt-4o` |
