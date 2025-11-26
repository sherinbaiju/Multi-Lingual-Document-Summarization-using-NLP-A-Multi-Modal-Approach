import streamlit as st
import os
import fitz  # PyMuPDF
from PIL import Image
from langdetect import detect
from transformers import (
    pipeline,
    MarianTokenizer,
    MarianMTModel,
    BlipProcessor,
    BlipForConditionalGeneration,
)

# -----------------------------------------
# 1) MODELS & PIPELINES (same as your code)
# -----------------------------------------

st.title("✨ Multilingual Summarizer + Image Captioning (MBART / mT5 / BLIP)")

@st.cache_resource
def load_models():
    summarizer_en = pipeline("summarization", model="facebook/bart-large-cnn")
    summarizer_hi = pipeline("summarization", model="csebuetnlp/mT5_multilingual_XLSum")

    # Translators
    en_hi_name = "Helsinki-NLP/opus-mt-en-hi"
    hi_en_name = "Helsinki-NLP/opus-mt-hi-en"

    en_hi_tokenizer = MarianTokenizer.from_pretrained(en_hi_name)
    en_hi_model = MarianMTModel.from_pretrained(en_hi_name)

    hi_en_tokenizer = MarianTokenizer.from_pretrained(hi_en_name)
    hi_en_model = MarianMTModel.from_pretrained(hi_en_name)

    # BLIP
    caption_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    caption_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")

    return (summarizer_en, summarizer_hi,
            en_hi_tokenizer, en_hi_model,
            hi_en_tokenizer, hi_en_model,
            caption_processor, caption_model)


(summarizer_en, summarizer_hi,
 en_hi_tokenizer, en_hi_model,
 hi_en_tokenizer, hi_en_model,
 caption_processor, caption_model) = load_models()


# -----------------------------------------
# TRANSLATION FUNCTIONS
# -----------------------------------------

def translate_en_to_hi(text):
    inputs = en_hi_tokenizer(text, return_tensors="pt", padding=True)
    out = en_hi_model.generate(**inputs)
    return en_hi_tokenizer.decode(out[0], skip_special_tokens=True)

def translate_hi_to_en(text):
    inputs = hi_en_tokenizer(text, return_tensors="pt", padding=True)
    out = hi_en_model.generate(**inputs)
    return hi_en_tokenizer.decode(out[0], skip_special_tokens=True)


# -----------------------------------------
# IMAGE CAPTIONING (BLIP)
# -----------------------------------------

def generate_caption(path):
    image = Image.open(path).convert("RGB")
    inputs = caption_processor(images=image, return_tensors="pt")
    out = caption_model.generate(**inputs)
    caption = caption_processor.decode(out[0], skip_special_tokens=True)
    return caption


# -----------------------------------------
# PDF TEXT + IMAGE EXTRACTION
# -----------------------------------------

def extract_text_and_images_from_pdf(pdf_path, images_out_dir="extracted_images"):
    os.makedirs(images_out_dir, exist_ok=True)
    text_accum = []
    image_paths = []

    doc = fitz.open(pdf_path)
    for pno in range(len(doc)):
        page = doc[pno]

        # text
        page_text = page.get_text().strip()
        if page_text:
            text_accum.append(page_text)

        # images
        images = page.get_images(full=True)
        for idx, img in enumerate(images):
            xref = img[0]
            pix = fitz.Pixmap(doc, xref)

            outpath = os.path.join(images_out_dir, f"page{pno}_img{idx}.png")

            if pix.n < 5:
                pix.save(outpath)
            else:
                pix = fitz.Pixmap(fitz.csRGB, pix)
                pix.save(outpath)

            image_paths.append(outpath)
            pix = None

    doc.close()
    return "\n\n".join(text_accum), image_paths


# -----------------------------------------
# SUMMARIZATION LOGIC (unchanged)
# -----------------------------------------

def get_dynamic_max_len(text, factor=0.5, max_cap=256):
    tokens = len(text.split())
    return max(30, min(int(tokens * factor), max_cap))


def summarize_text(text, target_lang="en"):
    if not text or not text.strip():
        return "(No machine-readable text found)"

    src_lang = detect(text)
    src_lang = "hi" if src_lang.startswith("hi") else "en"

    # Hindi → Hindi
    if src_lang == "hi" and target_lang == "hi":
        max_len = get_dynamic_max_len(text)
        return summarizer_hi(text, max_length=max_len, min_length=30)[0]["summary_text"]

    # English → English
    if src_lang == "en" and target_lang == "en":
        max_len = get_dynamic_max_len(text)
        return summarizer_en(text, max_length=max_len, min_length=30)[0]["summary_text"]

    # Hindi → English
    if src_lang == "hi" and target_lang == "en":
        en_text = translate_hi_to_en(text)
        max_len = get_dynamic_max_len(en_text)
        return summarizer_en(en_text, max_length=max_len, min_length=30)[0]["summary_text"]

    # English → Hindi
    if src_lang == "en" and target_lang == "hi":
        max_len = get_dynamic_max_len(text)
        summary_en = summarizer_en(text, max_length=max_len, min_length=30)[0]["summary_text"]
        return translate_en_to_hi(summary_en)

    # Fallback
    max_len = get_dynamic_max_len(text)
    out = summarizer_en(text, max_length=max_len, min_length=30)[0]["summary_text"]
    if target_lang == "hi":
        out = translate_en_to_hi(out)
    return out


# -----------------------------------------
# STREAMLIT UI
# -----------------------------------------

mode = st.sidebar.radio("Choose Input Type", ["Text", "Image", "Document (PDF/TXT)"])

target_lang = st.sidebar.selectbox("Summary language", ["en", "hi"])


# ---------------------
# TEXT MODE
# ---------------------

if mode == "Text":
    text = st.text_area("Paste your text:")

    if st.button("Summarize"):
        if text.strip():
            src_lang = detect(text)
            st.write("Detected language:", "Hindi" if src_lang.startswith("hi") else "English")

            with st.spinner("Generating summary..."):
                summary = summarize_text(text, target_lang)
            st.success("Summary:")
            st.write(summary)
        else:
            st.error("No text provided.")


# ---------------------
# IMAGE MODE
# ---------------------

elif mode == "Image":
    uploaded = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg"])
    if uploaded:
        img = Image.open(uploaded)
        st.image(img, caption="Uploaded Image", use_column_width=True)

        temp_path = "temp_image.png"
        img.save(temp_path)

        if st.button("Generate Caption"):
            with st.spinner("Captioning image..."):
                caption = generate_caption(temp_path)
            st.success("Image Caption:")
            st.write(caption)


# ---------------------
# DOCUMENT MODE
# ---------------------

elif mode == "Document (PDF/TXT)":
    uploaded = st.file_uploader("Upload Document", type=["pdf", "txt"])

    if uploaded:
        temp_path = "temp_doc." + uploaded.name.split(".")[-1]
        with open(temp_path, "wb") as f:
            f.write(uploaded.read())

        if uploaded.name.endswith(".pdf"):
            text, images = extract_text_and_images_from_pdf(temp_path)
        else:
            text = open(temp_path, "r", encoding="utf-8").read()
            images = []

        # Summarize text
        if text.strip():
            src_lang = detect(text)
            st.write("Detected language:", "Hindi" if src_lang.startswith("hi") else "English")

            with st.spinner("Summarizing text..."):
                summary = summarize_text(text, target_lang)
            st.success("Text Summary:")
            st.write(summary)
        else:
            st.info("No machine-readable text found.")

        # Caption extracted images
        if images:
            st.subheader("Image Captions")
            for img_path in images:
                st.image(img_path, width=350)
                with st.spinner("Captioning..."):
                    cap = generate_caption(img_path)
                st.write(f"**Caption:** {cap}")
        else:
            st.info("No embedded images found in the PDF.")
