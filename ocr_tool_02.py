#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OCR + Table + Image Extraction Pipeline
---------------------------------------
Runs directly from IDE for ALL company folders under ROOT_DIR.
Includes per-PDF progress bar using tqdm.
"""

import os
import re
import json
import warnings
from pathlib import Path
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance
import pytesseract
from pdf2image import convert_from_path
import fitz  # PyMuPDF
import pdfplumber
from tqdm import tqdm

warnings.filterwarnings("ignore")

# =========================================================
# CONFIGURATION
# =========================================================
ROOT_DIR = Path("/home/manish-bilore/knowledge_graph/version_01/documents/Steel")
OUTPUT_BASE = Path("/home/manish-bilore/knowledge_graph/version_01/output")

pytesseract.pytesseract.tesseract_cmd = "/usr/bin/tesseract"

DPI = 300
LANG = "eng"


# =========================================================
# UTILITIES
# =========================================================
def clean_name(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^\w\s-]", "", text)
    text = re.sub(r"[-\s]+", "_", text)
    return text.strip("_")


# =========================================================
# OUTPUT DIRECTORY CREATION
# =========================================================
def prepare_output(company_path: Path) -> dict:
    root = OUTPUT_BASE / clean_name(company_path.name)
    dirs = {
        "root": root,
        "text": root / "text",
        "tables": root / "tables",
        "images": root / "images",
        "metadata": root / "metadata"
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs


# =========================================================
# PDF METADATA EXTRACTION
# =========================================================
def get_pdf_metadata(pdf_path: Path) -> dict:
    doc = fitz.open(pdf_path)
    meta = doc.metadata or {}
    info = {
        "title": meta.get("title", ""),
        "author": meta.get("author", ""),
        "pages": doc.page_count,
        "file_size_kb": round(pdf_path.stat().st_size / 1024, 2),
        "path": str(pdf_path),
        "timestamp": datetime.now().isoformat()
    }
    doc.close()
    return info


# =========================================================
# PDF → IMAGE CONVERSION
# =========================================================
def pdf_to_images(pdf: Path) -> list:
    try:
        return convert_from_path(pdf, dpi=DPI, thread_count=4, fmt="png")
    except Exception as e:
        print(f"❌ PDF conversion failed ({pdf.name}): {e}")
        return []


# =========================================================
# IMAGE PREPROCESSING
# =========================================================
def preprocess_image(image: Image.Image) -> Image.Image:
    arr = np.array(image)
    gray = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
    denoised = cv2.fastNlMeansDenoising(gray, h=10)
    thresh = cv2.adaptiveThreshold(
        denoised, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
    )
    sharp = ImageEnhance.Sharpness(Image.fromarray(thresh)).enhance(2.0)
    return sharp


# =========================================================
# OCR
# =========================================================
def extract_text(image: Image.Image) -> str:
    try:
        return pytesseract.image_to_string(
            image, lang=LANG,
            config="--oem 3 --psm 6"
        )
    except Exception:
        return ""


# =========================================================
# TABLE EXTRACTION
# =========================================================
def extract_tables(pdf: Path, out_dir: Path) -> list:
    results = []
    try:
        with pdfplumber.open(pdf) as doc:
            for page_num, page in enumerate(doc.pages, start=1):
                tables = page.extract_tables()
                for idx, table in enumerate(tables):
                    df = pd.DataFrame(table)
                    if df.empty:
                        continue
                    name = f"{pdf.stem}_p{page_num}_t{idx}.csv"
                    outpath = out_dir / name
                    df.to_csv(outpath, index=False)
                    results.append(str(outpath))
    except Exception as e:
        print(f"⚠️ Table extraction failed for {pdf.name}: {e}")
    return results


# =========================================================
# IMAGE EXTRACTION
# =========================================================
def extract_images(pdf: Path, out_dir: Path) -> list:
    saved = []
    try:
        doc = fitz.open(pdf)
        for p in range(len(doc)):
            for idx, img in enumerate(doc.get_page_images(p)):
                xref = img[0]
                base = doc.extract_image(xref)
                ext = base["ext"]
                data = base["image"]

                fname = f"{pdf.stem}_p{p+1}_img{idx}.{ext}"
                outpath = out_dir / fname

                with open(outpath, "wb") as f:
                    f.write(data)

                saved.append(str(outpath))
        doc.close()
    except Exception as e:
        print(f"⚠️ Embedded image extraction failed: {e}")

    return saved


# =========================================================
# PROCESS SINGLE PDF (WITH PROGRESS BAR)
# =========================================================
def process_pdf(pdf: Path, outdirs: dict):
    meta = get_pdf_metadata(pdf)
    total_pages = meta["pages"]

    print(f"\n📄 PDF: {pdf.name}  |  Pages: {total_pages}")

    # Extract images and tables first (fast)
    meta["images"] = extract_images(pdf, outdirs["images"])
    meta["tables"] = extract_tables(pdf, outdirs["tables"])

    # OCR per page
    images = pdf_to_images(pdf)
    full_text = []

    for i, img in enumerate(tqdm(images, desc=f"OCR {pdf.name}", unit="page")):
        pimg = preprocess_image(img)
        text = extract_text(pimg)
        full_text.append(f"\n\n==== PAGE {i+1} ====\n{text}")

    # Save OCR text
    text_path = outdirs["text"] / f"{pdf.stem}.txt"
    with open(text_path, "w") as f:
        f.write("\n".join(full_text))
    meta["ocr_text_file"] = str(text_path)

    # Save metadata
    meta_path = outdirs["metadata"] / f"{pdf.stem}.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=4)

    print(f"✅ Completed {pdf.name}")


# =========================================================
# PROCESS COMPANY FOLDER
# =========================================================
def process_company_folder(company: Path):
    print(f"\n🏢 COMPANY: {company.name}")

    outdirs = prepare_output(company)
    pdfs = sorted(company.glob("*.pdf"))

    if not pdfs:
        print("⚠️ No PDFs in this folder.")
        return

    for pdf in pdfs:
        process_pdf(pdf, outdirs)


# =========================================================
# MAIN
# =========================================================
if __name__ == "__main__":
    print("\n🚀 Starting OCR Pipeline…\n")

    for company in sorted(ROOT_DIR.iterdir()):
        if company.is_dir():
            process_company_folder(company)

    print("\n🎉 ALL DONE!\n")
