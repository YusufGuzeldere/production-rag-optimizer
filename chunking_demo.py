# şirket prosedür metni
dokuman = """
MADDE 1 - İADE KOŞULLARI:
Standart ürünlerde müşteriler teslimat tarihinden itibaren 14 gün içinde koşulsuz iade hakkına sahiptir. 
Kargo ücreti bu süreçte şirketimiz tarafından karşılanır.

MADDE 2 - İSTİSNALAR:
Ancak özel ölçü ile üretilmiş, kurulumu yapılmış veya ambalajı açılmış hijyen ürünlerinde 
iade kesinlikle kabul edilmez. Bu kural sadece kurumsal olmayan bireysel alımlar için geçerlidir.
Kurumsal müşteriler için sözleşmede belirtilen özel fesih maddesi uygulanır.
"""

def fixed_size_chunking(metin, boyut=120):
    """Metni anlam ve cümle sınırına bakmadan direk böler."""
    return [metin[i:i+boyut] for i in range(0, len(metin), boyut)]

def recursive_chunking(metin):
    """Önce paragraflardan (\n\n) bölerek kural bütünlüğünü korur."""
    return [parca.strip() for parca in metin.split("\n\n") if parca.strip()]

print("--- 1. KÖTÜ YÖNTEM (SABİT BOYUTLU - 120 KARAKTER) ---")
bad_chunks = fixed_size_chunking(dokuman.strip(), boyut=120)
for idx, chunk in enumerate(bad_chunks, 1):
    print(f"[Chunk {idx}]: {repr(chunk)}")

print("\n--- 2. İYİ YÖNTEM (MANTIKSAL/PARAGRAF BÖLME) ---")
good_chunks = recursive_chunking(dokuman.strip())
for idx, chunk in enumerate(good_chunks, 1):
    print(f"[Chunk {idx}]:\n{chunk}\n")


def contextual_chunking(metin, belge_adi, kategori):
    parcalar = [p.strip() for p in metin.split("\n\n") if p.strip()]
    zengin_parcalar = []
    
    for p in parcalar:
        # Her parçaya kimlik kazandırıyoruz (Orphan Chunk sorununu çözer)
        zengin_metin = f"[Belge: {belge_adi} | Kategori: {kategori}]\n{p}"
        zengin_parcalar.append(zengin_metin)
        
    return zengin_parcalar