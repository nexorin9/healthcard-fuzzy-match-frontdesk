# Cross-Hospital Health Card Master Index "Edge-Case Reconciliation Assistant"

> Help the front desk / self-service kiosk resolve "rare characters / homophones / traditional-vs-simplified / separator / OCR errors" within 5 seconds, calmly surfacing "the system may match N similar records" hints.

![CLI Demo](./buymeacoffee.png)

## Background

In medical alliances, cross-hospital record lookup, internet hospitals, and family-doctor contract scenarios, **the same patient's master-index records entered at different hospitals or in different periods often don't match up**.

Common edge cases include:

- **Rare characters**: 『䶮』(yǎn) read by an OCR scanner as 『龙』 — the system contains both 『王䶮』 and 『王龙』, and the front desk can't tell they are the same person.
- **Homophones / near-homophones**: 『张丽』 vs 『张莉』, 『刘洋』 vs 『刘杨』, 『李鑫』 vs 『李新』 — possibly the same person.
- **Traditional vs Simplified**: 『陳曉東』 vs 『陈晓东』, 『張偉』 vs 『张伟』 — cross-generation or cross-region entry differences.
- **Ethnic-minority names + separators**: 『买买提·艾力』『买买提 艾力』『买买提艾力』 (mixed center dot, full-width space, half-width space).
- **OCR / card-reader errors**: 『梁』↔『樑』, 『户』↔『戸』, 『关』↔『関』, digit 0↔O, 1↔l.
- **Manual typos**: one digit slipped on the ID number, an extra space in the name, name order swapped.

These "edge cases" don't take a large share of front-desk workload, but **each one stalls the counter 30 seconds to 5 minutes**, generates patient complaints, and forces an extra call to the IT department. **Current practice**: rely on the human eye, or simply allow duplicate records (merged later by the medical-records office) — the latter makes medical-insurance reconciliation, master-data governance, and patient follow-up all harder.

## Pain-Point Storyline (30-second demo)

> Monday morning, 7:50 AM, the outpatient hall of a tertiary hospital already has 80+ people queued.
> The self-service kiosk can't pull up the record for 『王䶮』 and returns "no record on file".
> Front-desk staff A manually types 『王龙』, but the ID-number length doesn't match, and the system prompts "name mismatch".
> Front-desk staff B calls IT, who says "try pinyin search". The pinyin lookup returns 3 hits for "wang long".
> After 4 minutes of thrashing, the original record is found — 5 cards have piled up at the registration window.

**What this project does**: collapses the "human visual comparison + phone call + re-entry" three-step routine into a single prompt the moment the front desk hits Enter — "the system has 3 similar records, please confirm manually" — and lays out the candidates 『王䶮』『王龙』『王垅』 side-by-side so the front desk completes card-read + merge in one shot.

> Approach: **Pure rules + offline matching, no LLM on the critical path**. Reasoning: hospital front desks impose hard requirements on response time (<1s), explainability (each hit must say "why"), and audit traceability (who merged whom must be logged). LLMs are uncontrollable and cannot be deployed offline. An LLM is only optional for non-critical steps such as "polishing the wording of the remediation checklist".

## Module Structure

```
healthcard-fuzzy-match-frontdesk/
├── README.md                      # This file (Chinese)
├── requirements.txt               # Locked dependencies
├── .gitignore                     # Excludes runtime artifacts
├── .env.example                   # Configurable thresholds (masking, top_k, OCR-variant switch, etc.)
├── src/
│   ├── normalize/                 # Name normalization (trad/simp, center dot, full-width)
│   ├── pinyin/                    # Pinyin conversion + homophone table + polyphonic-character lock
│   ├── match/                     # L1 ID card / L2 pinyin+DOB+gender / L3 weighted fuzzy
│   ├── empi/                      # Master-index data model + mock generator + SQLite storage
│   ├── scenario/                  # Front-desk scenario data generation
│   ├── report/                    # Masked ledger + Markdown remediation checklist
│   ├── eval/                      # Precision / recall / false-merge rate metrics
│   ├── config.py                  # Centralized threshold & switch config
│   └── cli/                       # Click + Rich CLI entry
│       ├── main.py                #   cli group + --version
│       ├── enroll.py              #   Enrollment + match hint
│       ├── lookup.py              #   Card read / input + match
│       ├── merge.py               #   Manual second-confirm merge + audit
│       ├── audit.py               #   Master-index health audit
│       ├── demo.py                #   5–8 edge-case demo
│       └── report.py              #   End-to-end report generation
├── tests/                         # Unit + end-to-end tests
└── reports/                       # Runtime artifacts (excluded by .gitignore)
```

## Directory Layout

- `src/normalize/`: name normalization (trad↔simp conversion, center-dot / full-width space normalization, whitespace folding).
- `src/pinyin/`: name → pinyin / pinyin initials, **surname polyphonic-character lock table** (尉迟, 单于, 长孙, 解, 朴, 尉, 仇, 翟 and 200+ other surnames).
- `src/pinyin/homophone.py`: builds a reverse index from the pypinyin lexicon to produce near-homophone candidates.
- `src/match/`: three-level matching engine (L1 ID card / L2 pinyin + DOB + gender / L3 weighted fuzzy).
- `src/empi/`: master-index Pydantic models + 100k-row mock generator (with five variant injections: rare chars / homophones / trad-simp / separators / OCR) + in-memory SQLite storage.
- `src/scenario/`: front-desk scenario data generation (enrollment / card-read / manual-input, three difficulty levels: easy / medium / hard).
- `src/report/`: masked ledger (masked PID, name initials, age group) + Markdown remediation checklist.
- `src/eval/`: match-quality metrics (precision / recall / F1 / false-merge rate), grouped by difficulty.
- `src/cli/`: Click + Rich CLI sub-commands (enroll / lookup / merge / audit / demo / report).

## Quick Start

```bash
# 1. Install dependencies
cd healthcard-fuzzy-match-frontdesk
pip install -r requirements.txt

# 2. View CLI help
python -m src.cli.main --help

# 3. Run the built-in demo (5–8 edge-case scenes in colored panels)
python -m src.cli.main demo --pause

# 4. Generate the full end-to-end report (audit + demo + ledger)
python -m src.cli.main report

# 5. Health audit
python -m src.cli.main audit --output reports/audit_demo.md

# 6. Single lookup
python -m src.cli.main lookup --name 尉迟恭 --id-card 110101199003078888 --birth-date 1990-03-07 --gender M

# 7. Run the full test suite
pytest -q
```

## Command Reference

| Sub-command | Purpose |
|--------|------|
| `enroll` | Front-desk enrollment with auto-match against existing master index; green / yellow / blue prompts |
| `lookup` | Lookup only, no enrollment; outputs a Rich-table candidate list |
| `merge` | Manual second-confirm merge; writes `reports/merge_audit.jsonl` for traceability |
| `audit` | Master-index health audit (variant ratio, potential duplicates), output as Markdown |
| `demo` | Built-in 5–8 edge-case demo, README screenshot quality |
| `report` | One-click end-to-end: audit + demo + ledger + Markdown report |

## Configuration (.env.example)

```bash
# Three-level matching thresholds
FMFD_L1_ID_CARD_EXACT=true
FMFD_L2_MIN_SCORE=0.85
FMFD_L3_MIN_SCORE=0.70
FMFD_L3_TOP_K=5

# Name similarity weights (composite score)
FMFD_NAME_LEV_WEIGHT=0.50
FMFD_NAME_JW_WEIGHT=0.30
FMFD_NAME_JACCARD_WEIGHT=0.20

# Birth date / gender bonus
FMFD_BIRTH_PROX_30D=0.10
FMFD_BIRTH_PROX_365D=0.05
FMFD_GENDER_MATCH=0.05

# Variant-injection switches
FMFD_ENABLE_UNCOMMON=true
FMFD_ENABLE_HOMOPHONE=true
FMFD_ENABLE_TRADITIONAL=true
FMFD_ENABLE_SEPARATOR=true
FMFD_ENABLE_OCR=true

# Injection ratios (base 100k records)
FMFD_RATIO_UNCOMMON=0.10
FMFD_RATIO_HOMOPHONE=0.08
FMFD_RATIO_TRADITIONAL=0.05
FMFD_RATIO_SEPARATOR=0.12
FMFD_RATIO_OCR=0.07
```

## Compliance Notes

- This tool **does not store or upload any real patient data**. All demo data is locally synthesized mock (including 800+ real names + 200+ real surnames, with ID numbers, phone numbers, and birth dates all synthetically generated).
- The master-index SQLite defaults to an **in-memory database** (`sqlite3.connect(':memory:')`), destroyed on process exit; if disk persistence is truly required, use `--db-path reports/empi.db`, but do not commit it to the repository.
- The masked ledger only retains: masked PID (first 6 + last 4 digits with **** in the middle), name pinyin initials, age group, gender, source system, creation year. **No full name / full ID number / full phone number**.
- Manual merging must go through the `merge` sub-command for interactive second confirmation, and writes an audit line to `reports/merge_audit.jsonl` (containing operator / reason / timestamp).
- This project **does not replace** the hospital's formal master-index merge workflow; it is only a **front-desk auxiliary hint and manual-merge traceability tool**.

## Tech Stack

- Python 3.10+
- `pypinyin` (polyphonic-character handling) + built-in surname lock table
- `opencc-python-reimplemented` (trad↔simp conversion)
- `python-Levenshtein` (edit distance) + `jellyfish` (Jaro-Winkler)
- `click` (CLI) + `rich` (colored terminal + tables + progress bars)
- `pydantic` (data models) + `python-dotenv` (configuration)
- `pytest` (testing)

**Why no LLM on the critical path?** Three hard constraints — front-desk response time <1s, explainability (each hit must say "why"), audit traceability — conflict with the uncontrollability of LLMs and the difficulty of offline deployment. An LLM is only optional for non-critical steps such as "polishing the wording of the remediation checklist".

## Credits

- Master-index matching references industry practice: MPI (Master Patient Index) / EMPI (Enterprise MPI) algorithmic framework.
- Trad-simp conversion: OpenCC (Open Chinese Convert) lexicon.
- Pinyin and polyphonic characters: pypinyin built-in `pinyin_dict.txt` lexicon.
- Chinese hospital-scenario references: medical-alliance master-index governance, medical-insurance settlement identity alignment, family-doctor contract archive deduplication.

## License

MIT
