import unicodedata

import gradio as gr
import spaces
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

MODEL = "duotkuerduot/nllb-600m-dinka-english"
CODES = {"English": "eng_Latn", "Dinka": "dik_Latn"}

device = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL).to(device).eval()


@spaces.GPU(duration=20)
def translate(text, source, target):
    text = unicodedata.normalize("NFC", text).strip()
    if not text:
        return ""
    src, tgt = CODES[source], CODES[target]
    tok.src_lang = src
    x = tok(text, return_tensors="pt", truncation=True, max_length=128).to(device)
    with torch.inference_mode():
        y = model.generate(**x, forced_bos_token_id=tok.convert_tokens_to_ids(tgt),
                           max_new_tokens=128, num_beams=4)
    return tok.batch_decode(y, skip_special_tokens=True)[0]


def swap(source, target, text, result):
    # The languages trade places, and the last translation becomes the new input.
    return (gr.update(value=target), gr.update(value=source),
            gr.update(value=result, label=target), gr.update(value=text, label=source))


with gr.Blocks(title="Dinka-English Translator") as demo:
    gr.Markdown("# Dinka-English Translator")
    with gr.Row(equal_height=True):
        source = gr.Textbox("English", show_label=False, interactive=False, scale=5)
        swap_btn = gr.Button("\u21c4", scale=1, min_width=60)
        target = gr.Textbox("Dinka", show_label=False, interactive=False, scale=5)
    with gr.Row():
        text = gr.Textbox(label="English", placeholder="Type here, then press Enter", lines=5)
        result = gr.Textbox(label="Dinka", lines=5, interactive=False)
    go = gr.Button("Translate", variant="primary")
    gr.Markdown("Machine translations can be wrong. Non-commercial use only.")

    gr.on([go.click, text.submit], translate, [text, source, target], result)
    swap_btn.click(swap, [source, target, text, result], [source, target, text, result])

demo.launch()