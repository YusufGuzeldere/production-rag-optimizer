from sentence_transformers import CrossEncoder

# Küçük, hızlı ve ücretsiz çalışan bir Cross-Encoder Reranker modeli
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

soru = "Özel üretim ürünlerde iade yapabilir miyim?"

# Diyelim ki Vektör Arama bu 3 parçayı getirdi ve yanlış sıraladı:
aday_parcalar = [
    "[İade_Prosedürü.pdf] Standart ürünlerde müşteriler teslimat tarihinden itibaren 14 gün içinde koşulsuz iade hakkına sahiptir.",
    "[İade_Prosedürü.pdf] Kargo ücreti iade sürecinde şirketimiz tarafından karşılanır.",
    "[İade_Prosedürü.pdf] Özel ölçü ile üretilmiş veya kurulumu yapılmış ürünlerde iade kesinlikle kabul edilmez."
]

# Cross-Encoder'a (soru, parça) ikililerini veriyoruz
ikililer = [[soru, parca] for parca in aday_parcalar]
puanlar = reranker.predict(ikililer)

# Puanlara göre büyükten küçüğe sırala
sirali = sorted(zip(puanlar, aday_parcalar), key=lambda x: x[0], reverse=True)

print(f"SORU: {soru}\n")
print("--- RERANKER SONRASI YENİ SIRALAMA ---")
for sira, (puan, parca) in enumerate(sirali, 1):
    print(f"{sira}. [Skor: {puan:.2f}] -> {parca}")