import json

from model import generate_response, InferenceConfig


query = "Barangnya rusak dan penjual tidak merespons."

prompt = f"""
Analisis ulasan pelanggan e-commerce berikut.

Tentukan:
1. Sentimen: positif, negatif, atau netral.
2. Satu kategori masalah utama.
3. Ringkasan tindak lanjut dalam satu kalimat.

Ulasan:
{query}
"""

config = InferenceConfig(
    temperature=0.2,
    top_p=0.95,
    top_k=64,
    max_output_tokens=1024
)

result = generate_response(
    query=query,
    prompt_type="zero_shot",
    prompt=prompt,
    config=config
)

print(
    json.dumps(
        result,
        indent=4,
        ensure_ascii=False
    )
)

if result["status"] != "success":
    raise SystemExit(1)
