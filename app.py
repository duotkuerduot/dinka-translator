import unicodedata

import gradio as gr
import spaces
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

MODEL = "duotkuerduot/nllb-600m-dinka-english"
DIRECTIONS = {"Dinka to English": ("dik_Latn", "eng_Latn"),
              "English to Dinka": ("eng_Latn", "dik_Latn")}

device = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL).to(device).eval()


@spaces.GPU(duration=20)
def translate(text, direction):
    text = unicodedata.normalize("NFC", text).strip()
    if not text:
        return ""
    src, tgt = DIRECTIONS[direction]
    tok.src_lang = src
    x = tok(text, return_tensors="pt", truncation=True, max_length=128).to(device)
    with torch.inference_mode():
        y = model.generate(**x, forced_bos_token_id=tok.convert_tokens_to_ids(tgt),
                           max_new_tokens=128, num_beams=4)
    return tok.batch_decode(y, skip_special_tokens=True)[0]


gr.Interface(
    translate,
    [gr.Textbox(label="Text (one or two sentences)", lines=3),
     gr.Radio(list(DIRECTIONS), value="Dinka to English", label="Direction")],
    gr.Textbox(label="Translation", lines=3),
    title="Dinka-English Translator",
).launch()