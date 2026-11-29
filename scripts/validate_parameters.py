import json

from dataclasses import replace
from pathlib import Path
from model import (
    InferenceConfig,
    generate_response
)


QUERY = (
    "Bagus banget pelayanannya, "
    "chat tiga hari baru dibalas."
)

PROMPT = f"""
Analisis ulasan pelanggan e-commerce berikut.

Tentukan:
1. Sentimen: Positif, Negatif, atau Netral.
2. Satu kategori masalah utama:
   Kualitas Produk, Pengiriman/Logistik,
   Layanan Penjual, Kemasan,
   atau Tidak Ada Kendala.
3. Ringkasan tindak lanjut dalam satu kalimat.

Ulasan:
{QUERY}
"""


BASELINE = InferenceConfig()

EXPERIMENTS = {
    "baseline": BASELINE,

    "temperature_test": replace(
        BASELINE,
        temperature=0.7
    ),

    "top_p_test": replace(
        BASELINE,
        top_p=0.8
    ),

    "top_k_test": replace(
        BASELINE,
        top_k=40
    )
}


def main():

    results = []

    output_path = Path(
        "results/parameter_validation.json"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    for name, config in EXPERIMENTS.items():

        print(f"\nRunning: {name}")

        result = generate_response(
            query=QUERY,
            prompt_type="validation",
            prompt=PROMPT,
            config=config
        )

        result["experiment"] = name

        results.append(result)

        # Save after each request
        output_path.write_text(
            json.dumps(
                results,
                indent=4,
                ensure_ascii=False
            ),
            encoding="utf-8"
        )

        print("Status:", result["status"])
        print("Latency:", result["latency"])
        print("Parameters:", result["parameters"])
        print("Response:", result["response"])

        if result["status"] != "success":
            print("Error:", result["error"])
            print("Stopping validation.")
            break

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
