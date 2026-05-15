# Groepsfoto Demo — GPT-4o Image Generation Validatie

Validatie-demo om te testen of OpenAI's `gpt-image-1` model goed genoeg is
om losse portretfoto's van 2–6 personen te combineren tot één herkenbare
groepsfoto in een thema-stijl (jaren 80, royal portrait, space crew, etc.).

**Dit is GEEN productie-app.** Doel: binnen 2–3 dagen een go/no-go beslissing
nemen over de tech-stack voor een AI groepsfoto cadeau platform.

## Wat zit erin

- `presets.py` — thema-prompts (1980s glamour, royal portrait, space crew)
- `generator.py` — CLI script dat input foto's + preset → groepsfoto via OpenAI API
- `evaluate.py` — handmatig scoren van resultaten + summary rapport
- `test-foto-sets/` — input portretfoto's per testscenario
- `results/` — gegenereerde output + `log.csv` + `scores.csv`

## Setup

Vereist: Python 3.10 of hoger.

```powershell
# 1. Virtual environment aanmaken
python -m venv .venv

# 2. Activeren (Windows PowerShell)
.venv\Scripts\Activate.ps1
# Of op Linux/Mac:
# source .venv/bin/activate

# 3. Dependencies installeren
pip install -r requirements.txt

# 4. API key configureren
copy .env.example .env
# Open .env en vul je echte OPENAI_API_KEY in
```

## Testfoto's

Plaats portretfoto's in de submappen onder `test-foto-sets/`:

- `set-1-koppel/` — 2 personen
- `set-2-gezin/` — 4 personen (2 ouders + 2 kinderen)
- `set-3-vrienden/` — 5–6 volwassenen
- `set-4-familie-multigen/` — 4 personen, gemengde leeftijden
- `set-5-diversiteit/` — gemengde etniciteit (bias-check)

Idealiter: gezicht recht in camera, goede belichting, geen zonnebril/pet.
Test ook met "realistische" telefoonfoto's — dat is wat klanten ook leveren.

## Gebruik (komt in latere fases)

```powershell
# Genereren
python generator.py --set test-foto-sets/set-1-koppel --preset jaren_80

# Scoren
python evaluate.py

# Rapport
python evaluate.py --summary
```

## Kosten

~$0,17 per generatie (high quality). Test-matrix van ~27 generaties ≈ $4,60.
Budget €15–25 voor de hele validatie inclusief iteraties.
