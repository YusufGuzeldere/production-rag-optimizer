import os
from pypdf import PdfReader


def pdf_oku_ve_parcala(klasor_yolu: str = "docs", chunk_size: int = 400, overlap: int = 80) -> list[str]:
    parcalar = []

    if not os.path.exists(klasor_yolu):
        os.makedirs(klasor_yolu)
        print(f"'{klasor_yolu}' klasörü oluşturuldu. İçine .pdf dosyalarını ekleyebilirsin.")
        return parcalar

    pdf_dosyalari = [f for f in os.listdir(klasor_yolu) if f.lower().endswith(".pdf")]

    if not pdf_dosyalari:
        print(f"'{klasor_yolu}' klasöründe hiç PDF bulunamadı.")
        return parcalar

    for dosya in pdf_dosyalari:
        tam_yol = os.path.join(klasor_yolu, dosya)
        reader = PdfReader(tam_yol)
        tum_metin = ""

        for sayfa in reader.pages:
            metin = sayfa.extract_text()
            if metin:
                tum_metin += metin.strip() + " "

        # Satır sonlarını ve fazla boşlukları temizle
        tum_metin = " ".join(tum_metin.split())

        # Overlap (örtüşme) ile parçalara böl
        baslangic = 0
        while baslangic < len(tum_metin):
            bitis = baslangic + chunk_size
            parca = tum_metin[baslangic:bitis].strip()
            if parca:
                parcalar.append(f"[{dosya}] {parca}")
            baslangic += chunk_size - overlap

    return parcalar


if __name__ == "__main__":
    sonuc = pdf_oku_ve_parcala("docs")
    print(f"Toplam üretilen parça sayısı: {len(sonuc)}")
    for i, p in enumerate(sonuc[:3], 1):
        print(f"\n--- Parça {i} ---\n{p}")