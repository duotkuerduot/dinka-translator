"""Fine-tune NLLB in both directions. Run again to resume."""
import os

import sacrebleu
import torch
from datasets import load_dataset
from huggingface_hub import repo_exists, snapshot_download
from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq,
                          Seq2SeqTrainer, Seq2SeqTrainingArguments)

BASE = "facebook/nllb-200-distilled-600M"
DATA = "duotkuerduot/dinka-english-clean"
OUT = "duotkuerduot/nllb-600m-dinka-english"
LANG = {"din": "dik_Latn", "en": "eng_Latn"}

tok = AutoTokenizer.from_pretrained(BASE)
model = AutoModelForSeq2SeqLM.from_pretrained(BASE)
data = load_dataset(DATA)


def encode(batch):
    out = {"input_ids": [], "labels": []}
    for en, din in zip(batch["en"], batch["din"]):
        for src, tgt, s, t in (("din", "en", din, en), ("en", "din", en, din)):
            tok.src_lang, tok.tgt_lang = LANG[src], LANG[tgt]
            x = tok(s, text_target=t, truncation=True, max_length=128)
            out["input_ids"].append(x.input_ids)
            out["labels"].append(x.labels)
    return out


@torch.no_grad()
def score(name, split):
    model.to("cuda").eval()
    rows = data[split][:]
    for src, tgt in (("din", "en"), ("en", "din")):
        tok.src_lang = LANG[src]
        preds = []
        for i in range(0, len(rows[src]), 32):
            x = tok(rows[src][i:i + 32], return_tensors="pt", padding=True,
                    truncation=True, max_length=128).to("cuda")
            y = model.generate(**x, forced_bos_token_id=tok.convert_tokens_to_ids(LANG[tgt]),
                               max_new_tokens=128, num_beams=4)
            preds += tok.batch_decode(y, skip_special_tokens=True)
        chrf = sacrebleu.corpus_chrf(preds, [rows[tgt]]).score
        bleu = sacrebleu.corpus_bleu(preds, [rows[tgt]]).score
        print(f"{name} {src}->{tgt}: chrF {chrf:.1f}  BLEU {bleu:.1f}")


ckpt = None
if repo_exists(OUT):
    path = os.path.join(snapshot_download(OUT, allow_patterns="last-checkpoint/*"), "last-checkpoint")
    ckpt = path if os.path.isdir(path) else None

if ckpt is None:
    score("BASELINE", "test")

cols = data["train"].column_names
train = data["train"].map(encode, batched=True, remove_columns=cols)
dev = data["dev"].map(encode, batched=True, remove_columns=cols)

args = Seq2SeqTrainingArguments(
    output_dir="out",
    max_steps=20000,  # try 200 first to catch bugs
    per_device_train_batch_size=8,
    gradient_accumulation_steps=2,  # still 16 examples per step
    gradient_checkpointing=True,
    per_device_eval_batch_size=8,
    prediction_loss_only=True,  # don't keep huge logits during evaluation
    learning_rate=3e-5,
    warmup_steps=1000,
    fp16=True,
    eval_strategy="steps",
    eval_steps=5000,
    save_steps=5000,
    save_total_limit=1,
    logging_steps=200,
    report_to="none",
    push_to_hub=True,
    hub_model_id=OUT,
    hub_private_repo=False,
    hub_strategy="checkpoint",
)
trainer = Seq2SeqTrainer(
    model=model,
    args=args,
    train_dataset=train,
    eval_dataset=dev,
    processing_class=tok,
    data_collator=DataCollatorForSeq2Seq(tok, model=model),
)
torch.cuda.empty_cache()
trainer.train(resume_from_checkpoint=ckpt)
trainer.push_to_hub()
score("FINE-TUNED", "test")
