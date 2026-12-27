"""Clean the corpus, split it, and push it to a private dataset."""
import re
import unicodedata

from datasets import Dataset, DatasetDict, load_dataset
from transformers import AutoTokenizer

SRC = "dayomtechnologies/english-nuer-dinka-parallel-corpus"
OUT = "duotkuerduot/dinka-english-clean"


def find(columns, names):
    for c in columns:
        if c.lower().strip() in names:
            return c
    raise SystemExit(f"Set the column name by hand. Columns are: {columns}")


def clean(s):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", s or "")).strip()


raw = load_dataset(SRC, split="train")
if "translation" in raw.column_names:  # nested {"translation": {...}} layout
    raw = raw.map(lambda r: r["translation"], remove_columns=["translation"])
print("Columns:", raw.column_names)
print("First row:", raw[0])
EN = find(raw.column_names, {"english", "en", "eng", "eng_latn"})
DIN = find(raw.column_names, {"dinka", "din", "dik", "dik_latn", "din_latn"})

seen_en, seen_din, rows = set(), set(), []
for r in raw:
    en, din = clean(r[EN]), clean(r[DIN])
    if not en or not din or en.lower() in seen_en or din.lower() in seen_din:
        continue
    seen_en.add(en.lower())
    seen_din.add(din.lower())
    rows.append({"en": en, "din": din})
print(f"Kept {len(rows)} of {len(raw)} rows")

# Does the tokenizer preserve Dinka characters?
tok = AutoTokenizer.from_pretrained("facebook/nllb-200-distilled-600M")
sample = [r["din"] for r in rows[:2000]]
back = tok.batch_decode(tok(sample).input_ids, skip_special_tokens=True)
bad = [(a, b) for a, b in zip(sample, back) if a != b]
print(f"{len(bad)} of {len(sample)} Dinka lines change after tokenizing")
for a, b in bad[:5]:
    print(" in: ", a, "\n out:", b)

data = Dataset.from_list(rows).shuffle(seed=42)
DatasetDict(
    test=data.select(range(2000)),
    dev=data.select(range(2000, 4000)),
    train=data.select(range(4000, len(data))),
).push_to_hub(OUT, private=True)