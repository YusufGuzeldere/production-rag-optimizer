from rag_pipeline import rag_soru_cevap

# Test seti: (Soru, Cevapta geçmesi beklenen anahtar kelime)
TEST_SORULARI = [
    ("5 yıldan fazla kıdeme sahip çalışanların yıllık izni kaç gündür?", "20"),
    ("Yeni evlenen bir çalışanın kaç gün izni var?", "3"),
    ("Garanti dışı onarımlarda parça değişimi nasıl yapılır?", "onay"),
    ("Kurumsal şirketler aldıkları ürünü 14 günde iade edebilir mi?", "fesih"),
    ("Şirket VPN şifreleri kaç karakter olmalı?", "12"),
    ("Yemek kartı ücreti ne kadar?", "yer almıyor"),  # Halüsinasyon testi
]

def run_evaluation():
    dogru = 0
    print("\n" + "=" * 60)
    print("OTOMATİK RAG DEĞERLENDİRME BAŞLIYOR")
    print("=" * 60)

    for i, (soru, beklenen) in enumerate(TEST_SORULARI, 1):
        cevap, _ = rag_soru_cevap(soru)
        gecti_mi = beklenen.lower() in cevap.lower()
        if gecti_mi:
            dogru += 1
        durum = "✅ GEÇTİ" if gecti_mi else "❌ KALDI"
        print(f"\n[{i}/{len(TEST_SORULARI)}] {durum}")
        print(f"Soru     : {soru}")
        print(f"Beklenen : '{beklenen}'")
        print(f"Cevap    : {cevap.strip()}")

    oran = (dogru / len(TEST_SORULARI)) * 100
    print("\n" + "=" * 60)
    print(f"SONUÇ: {dogru}/{len(TEST_SORULARI)} Başarılı (%{oran:.1f})")
    print("=" * 60)

if __name__ == "__main__":
    run_evaluation()