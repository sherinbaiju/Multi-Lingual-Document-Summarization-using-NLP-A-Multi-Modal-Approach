import os
import fitz  
from PIL import Image
from langdetect import detect
from transformers import (
    pipeline,
    MarianTokenizer,
    MarianMTModel,
    BlipProcessor,
    BlipForConditionalGeneration,
)

# ---------------------------------------------------------
# 1) MODELS & PIPELINES
# ---------------------------------------------------------

print("Loading models... (This may take a moment)\n")

# English summarizer
summarizer_en = pipeline("summarization", model="facebook/bart-large-cnn")

# Hindi summarizer
summarizer_hi = pipeline("summarization", model="csebuetnlp/mT5_multilingual_XLSum")

# Translation models en <-> hi
en_hi_name = "Helsinki-NLP/opus-mt-en-hi"
hi_en_name = "Helsinki-NLP/opus-mt-hi-en"
en_hi_tokenizer = MarianTokenizer.from_pretrained(en_hi_name)
en_hi_model = MarianMTModel.from_pretrained(en_hi_name)
hi_en_tokenizer = MarianTokenizer.from_pretrained(hi_en_name)
hi_en_model = MarianMTModel.from_pretrained(hi_en_name)

def translate_en_to_hi(text):
    inputs = en_hi_tokenizer(text, return_tensors="pt", padding=True)
    out = en_hi_model.generate(**inputs)
    return en_hi_tokenizer.decode(out[0], skip_special_tokens=True)

def translate_hi_to_en(text):
    inputs = hi_en_tokenizer(text, return_tensors="pt", padding=True)
    out = hi_en_model.generate(**inputs)
    return hi_en_tokenizer.decode(out[0], skip_special_tokens=True)

# Image captioning (BLIP)
caption_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
caption_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")

def generate_caption(image_path):
    image = Image.open(image_path).convert("RGB")
    inputs = caption_processor(images=image, return_tensors="pt")
    out = caption_model.generate(**inputs)
    caption = caption_processor.decode(out[0], skip_special_tokens=True)
    return caption


# ---------------------------------------------------------
# 2) PDF/TXT Extraction
# ---------------------------------------------------------

def extract_text_and_images_from_pdf(pdf_path, images_out_dir="extracted_images"):
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"File not found: {pdf_path}")

    os.makedirs(images_out_dir, exist_ok=True)
    text_accum = []
    image_paths = []

    doc = fitz.open(pdf_path)
    for pno in range(len(doc)):
        page = doc[pno]

        # Extract text
        page_text = page.get_text().strip()
        if page_text:
            text_accum.append(page_text)

        # Extract images
        images = page.get_images(full=True)
        for img_idx, img in enumerate(images):
            xref = img[0]
            pix = fitz.Pixmap(doc, xref)
            outpath = os.path.join(images_out_dir, f"page{pno}_img{img_idx}.png")
            if pix.n < 5:
                pix.save(outpath)
            else:
                pix = fitz.Pixmap(fitz.csRGB, pix)
                pix.save(outpath)
            image_paths.append(outpath)
            pix = None

    doc.close()
    full_text = "\n\n".join(text_accum).strip()
    return full_text, image_paths


# ---------------------------------------------------------
# 3) Summarization Logic
# ---------------------------------------------------------

def get_dynamic_max_len(text, factor=0.5, max_cap=256):
    tokens = len(text.split())
    return max(30, min(int(tokens * factor), max_cap))

def summarize_text(text, target_lang="en"):
    if not text or not text.strip():
        return "(No machine-readable text found to summarize.)"

    src_lang = detect(text)
    src_lang = "hi" if src_lang.startswith("hi") else "en"

    if src_lang == "hi" and target_lang == "hi":
        max_len = get_dynamic_max_len(text)
        return summarizer_hi(text, max_length=max_len, min_length=30)[0]["summary_text"]

    if src_lang == "en" and target_lang == "en":
        max_len = get_dynamic_max_len(text)
        return summarizer_en(text, max_length=max_len, min_length=30)[0]["summary_text"]

    if src_lang == "hi" and target_lang == "en":
        en_text = translate_hi_to_en(text)
        max_len = get_dynamic_max_len(en_text)
        return summarizer_en(en_text, max_length=max_len, min_length=30)[0]["summary_text"]

    if src_lang == "en" and target_lang == "hi":
        max_len = get_dynamic_max_len(text)
        summary_en = summarizer_en(text, max_length=max_len, min_length=30)[0]["summary_text"]
        return translate_en_to_hi(summary_en)

    # Fallback
    max_len = get_dynamic_max_len(text)
    out = summarizer_en(text, max_length=max_len, min_length=30)[0]["summary_text"]

    if target_lang == "hi":
        return translate_en_to_hi(out)

    return out


# ---------------------------------------------------------
# 4) CLI Menu (VS CODE COMPATIBLE)
# ---------------------------------------------------------

def main():
    print("\n=== Multilingual Summarizer + Image Captioning ===\n")

    while True:
        print("Choose input type:")
        print("1. Direct Text")
        print("2. Image (Caption Generation)")
        print("3. Document (PDF/TXT)")
        print("4. Exit")

        choice = input("Enter choice (1/2/3/4): ").strip()

        # -------------------------
        # Option 1: Direct Text
        # -------------------------
        if choice == "1":
            print("\nEnter/Paste your text below. Press ENTER when done:")
            text = input("> ").strip()

            target = input("Summarize to which language? (hi/en): ").strip().lower()
            if target not in ("hi", "en"):
                target = "en"

            print("\nSummarizing...")
            summary = summarize_text(text, target_lang=target)
            print("\n=== SUMMARY ===\n")
            print(summary)
            print("\n-----------------------------\n")

        # -------------------------
        # Option 2: Image Captioning
        # -------------------------
        elif choice == "2":
            path = input("Enter image path: ").strip()
            if not os.path.exists(path):
                print("File not found.")
                continue
            print("\nGenerating caption...")
            print(generate_caption(path))
            print("\n-----------------------------\n")

        # -------------------------
        # Option 3: PDF/TXT Processing
        # -------------------------
        elif choice == "3":
            path = input("Enter PDF/TXT file path: ").strip()

            if not os.path.exists(path):
                print("File not found.")
                continue

            print("\nExtracting...")
            if path.lower().endswith(".pdf"):
                text, images = extract_text_and_images_from_pdf(path)
            else:
                text = open(path, "r", encoding="utf-8").read()
                images = []

            target = input("Summarize to which language? (hi/en): ").strip().lower()
            if target not in ("hi", "en"):
                target = "en"

            if text.strip():
                print("\nSummarizing text...")
                summary = summarize_text(text, target_lang=target)
                print("\n=== SUMMARY ===\n")
                print(summary)
            else:
                print("No readable text found.")

            if images:
                print("\n=== IMAGE CAPTIONS ===")
                for img in images:
                    print(os.path.basename(img), ":", generate_caption(img))

            print("\n-----------------------------\n")

        # -------------------------
        # Option 4: Exit
        # -------------------------
        elif choice == "4":
            print("\nGoodbye!")
            break
        
        else:
            print("Invalid choice. Try again.\n")


# Entry point
if __name__ == "__main__":
    main()
