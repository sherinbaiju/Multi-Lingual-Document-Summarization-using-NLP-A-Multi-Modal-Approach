# 📘 Multi-Lingual Document Summarization using NLP - A Multi-Modal Approach

## 📖 About the Project

This project is an AI-driven system that summarizes text and documents in English and Hindi and generates captions from images. It uses advanced transformer models for language detection, translation, summarization, and image captioning, allowing users to extract meaningful insights from both textual and visual content quickly and efficiently.

---

## 📚 Table of Contents

* [About the Project](#-about-the-project)
* [Tech Stack Used](#-tech-stack-used)
* [Key Features](#-key-features)
* [System Components](#-system-components)
* [How It Works](#-how-it-works)

---

## 🛠️ Tech Stack Used

* **Python**
* **Transformers (HuggingFace)**
* **PyMuPDF (fitz)**
* **Pillow (PIL)**
* **langdetect**
* **Torch**
* **MarianMT** (Translation)
* **mT5** (Hindi summarization)
* **MBART/BART** (English summarization)
* **BLIP** (Image captioning)

---

## ⭐ Key Features

* 🔤 **Multilingual summarization** (English ↔ Hindi)
* 🌐 **Automatic language detection**
* 📝 **Summarization for text, PDFs, and TXT files**
* 🖼️ **Image caption generation via BLIP**
* 📄 **PDF text + embedded image extraction**
* 🔁 **Cross-lingual summarization using translation pipelines**
* ⚡ **Lightweight and efficient CLI-based interface**

---

## 🧩 System Components

### **1. Language Detection Module**

Automatically identifies whether the input text is English or Hindi.

### **2. Summarization Engine**

* English summaries using **BART**
* Hindi summaries using **mT5**
* Cross-lingual support using translation + summarization

### **3. Translation Module**

Uses **MarianMT** for English ↔ Hindi translation.

### **4. Image Captioning Module**

Generates descriptive captions using **BLIP image-captioning model**.

### **5. Document Processor**

Extracts machine-readable text and embedded images from PDFs.

### **6. Command-Line Interface**

User-friendly input selection for text, image, or document workflows.

---

## ▶️ How It Works

1. User selects input type — **Text / Image / Document**.
2. System processes input:

   * Extracts text
   * Detects language
   * Extracts images (PDF)
3. Summarization is performed:

   * Monolingual or cross-lingual
4. Captions generated for extracted images.
5. Outputs final summary + captions.

---

Let me know if you'd like a **Setup Section**, **License**, or **Demo GIF section** added!
