from model import call_model, InferenceConfig


prompt = """
Analisis ulasan pelanggan e-commerce berikut.

Tentukan:
1. Sentimen: positif, negatif, atau netral.
2. Kategori masalah utama: Kualitas Produk,
   Pengiriman/Logistik, Layanan Penjual,
   Kemasan, atau Tidak Ada Kendala.
3. Ringkasan tindak lanjut dalam satu kalimat.

Ulasan:
"Barangnya bagus, tapi pengirimannya lama banget."
"""


config = InferenceConfig(
    temperature=0.2,
    top_p=0.95,
    top_k=64,
    max_output_tokens=1024
)


response = call_model(
    prompt=prompt,
    config=config
)


print("Inference successful!")
print("\nResponse:")
print(response)
