"""
Bill payment stamp extractor (VLM-only)

Uses Llama 4 Mavericks (SambaNova) multimodal model to extract paid date and
paid amount (and currency) from invoice/receipt images. Provides CLI and is
consumed by the Streamlit UI.
"""

from __future__ import annotations

import base64
import json
import os
import re
import sys
from pathlib import Path
from typing import Dict, Optional

try:
    from dotenv import load_dotenv, find_dotenv  # type: ignore
    # Load .env if present (searches upward from CWD)
    load_dotenv(find_dotenv(), override=False)
except Exception:
    # dotenv is optional; if not installed, rely on system env
    pass


def vlm_encode_image(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def vlm_extract_paid_fields(image_path: str, api_key: str) -> Dict[str, Optional[str]]:
    try:
        from openai import OpenAI  # type: ignore
    except Exception:
        return {}

    base_url = os.getenv("SN_OPENAI_BASE_URL", "https://api.sambanova.ai/v1")
    model_name = os.getenv("SN_OPENAI_MODEL", "Llama-4-Maverick-17B-128E-Instruct")

    client = OpenAI(api_key=api_key, base_url=base_url)
    img_b64 = vlm_encode_image(image_path)

    system_prompt = (
        "You are a meticulous accounts assistant. Given an invoice/receipt image, "
        "return ONLY this JSON: {\n"
        "  \"paid_amount\": <decimal number, no currency symbol>,\n"
        "  \"currency\": \"<ISO-4217 code>\",\n"
        "  \"paid_date\": \"<YYYY-MM-DD or best-effort as seen>\"\n}"
        "\nFocus on payment stamps that may be faint/unreadable; use visual cues like 'PAID', "
        "'RECEIVED', bank stamps, teller stamps, and handwritten dates/amounts near those. "
        "If uncertain, leave the field null."
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Extract paid_amount, currency, and paid_date."},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
            ],
        },
    ]

    resp = client.chat.completions.create(
        model=model_name,
        messages=messages,
        max_tokens=200,
        temperature=0.0,
        top_p=0.1,
    )
    raw = resp.choices[0].message.content.strip()
    m = re.search(r"\{[\s\S]*\}", raw)
    if not m:
        return {}
    try:
        data = json.loads(m.group(0))
        paid_amount = data.get("paid_amount")
        currency = data.get("currency")
        paid_date = data.get("paid_date")
        if isinstance(paid_amount, (int, float)):
            paid_amount_str = f"{paid_amount}"
        elif isinstance(paid_amount, str):
            paid_amount_str = paid_amount.strip()
        else:
            paid_amount_str = None
        return {"paid_amount": paid_amount_str, "currency": currency, "paid_date": paid_date}
    except Exception:
        return {}


# ------------------------------- CLI ------------------------------------


def extract_paid_fields(image_path: str) -> Dict[str, Optional[str]]:
    api_key = os.getenv("SN_OPENAI_API_KEY")
    if not api_key:
        raise ValueError(
            "SN_OPENAI_API_KEY is not set. Please export your SambaNova/OpenAI-compatible API key."
        )
    return vlm_extract_paid_fields(image_path, api_key)


def main() -> None:
    if len(sys.argv) != 2:
        print("Usage: python main.py /path/to/image_or_folder")
        sys.exit(1)

    target = Path(sys.argv[1])
    if target.is_dir():
        results: Dict[str, Dict[str, Optional[str]]] = {}
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff"):
            for img_path in target.glob(ext):
                fields = extract_paid_fields(str(img_path))
                results[img_path.name] = fields
        print(json.dumps(results, indent=2))
    else:
        fields = extract_paid_fields(str(target))
        print(json.dumps(fields, indent=2))


if __name__ == "__main__":
    main()
