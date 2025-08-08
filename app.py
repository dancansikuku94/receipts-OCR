from __future__ import annotations

import os
import tempfile
from pathlib import Path

import streamlit as st

from main import extract_paid_fields

try:
    # Load .env if available so Streamlit sessions see env vars
    from dotenv import load_dotenv, find_dotenv  # type: ignore

    load_dotenv(find_dotenv(), override=False)
except Exception:
    pass

st.set_page_config(page_title="Bill Payment Stamp Extractor", layout="centered")
st.title("Bill Payment Stamp Extractor")
st.write(
    "Upload an invoice/receipt image to extract the paid date and paid amount."
)

with st.sidebar:
    st.header("Settings")
    activator_dir = Path(__file__).parent / "activator"
    sample_images = []
    if activator_dir.exists():
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff"):
            sample_images.extend(sorted(activator_dir.glob(ext)))
    selected_sample = None
    if sample_images:
        sel = st.selectbox(
            "Or choose a sample from activator/",
            ["-"] + [p.name for p in sample_images],
            index=0,
        )
        if sel != "-":
            selected_sample = next((p for p in sample_images if p.name == sel), None)

uploaded = st.file_uploader(
    "Upload Image", type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"]
)

image_path: Path | None = None
if uploaded is not None:
    with tempfile.NamedTemporaryFile(delete=False, suffix=f"_{uploaded.name}") as tmp:
        tmp.write(uploaded.getbuffer())
        image_path = Path(tmp.name)
elif selected_sample is not None:
    image_path = selected_sample

if image_path:
    st.image(str(image_path), caption=image_path.name, use_column_width=True)
    with st.spinner("Extracting fields..."):
        try:
            fields = extract_paid_fields(str(image_path))
        except Exception as e:
            st.error(f"Extraction failed: {e}")
            fields = None
    if fields:
        st.subheader("Results")
        col1, col2, col3 = st.columns(3)
        col1.metric("Paid Date", fields.get("paid_date") or "-")
        col2.metric("Paid Amount", fields.get("paid_amount") or "-")
        col3.metric("Currency", fields.get("currency") or "-")

st.markdown("---")
st.caption(
    "This tool uses a multi-pass OCR pipeline with image preprocessing and heuristics "
    "to find faint and varied payment stamps."
)


