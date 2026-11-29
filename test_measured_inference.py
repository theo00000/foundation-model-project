
import json

from model import run_inference, InferenceConfig


prompt = """
Analisis sentimen ulasan pelanggan berikut.

Tentukan sentimen, kategori masalah utama,
dan ringkasan tindak lanjut.

Ulasan:
"Pesanan datang terlambat dan kemasannya rusak."
"""

config = InferenceConfig(
    temperature=0.2,
    top_p=0.95,
    top_k=64,
    max_output_tokens=1024
)

result = run_inference(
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
