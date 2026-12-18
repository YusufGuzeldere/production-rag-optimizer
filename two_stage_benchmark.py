import time
from sentence_transformers import SentenceTransformer, CrossEncoder, util

# 1. Modelleri yükle
print("Modeller yükleniyor...")
bi_encoder = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
reranker = CrossEncoder("cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")

# 2. Çeldiricilerle dolu bilgi tabanı (Contextual Chunking uygulanmış halde)
dokumanlar = [
    "[İade_Prosedürü.pdf] Standart ürünlerde müşteriler teslimat tarihinden itibaren 14 gün içinde koşulsuz iade hakkına sahiptir.",
    "[İade_Prosedürü.pdf] İade sürecinde kargo ücreti anlaşmalı kargo firması kullanıldığında şirketimiz tarafından karşılanır.",
    "[İade_Prosedürü.pdf] Özel ölçü ile üretilmiş, kurulumu yapılmış veya ambalajı açılmış hijyen ürünlerinde iade kesinlikle kabul edilmez.",
    "[İade_Prosedürü.pdf] Bu iade kuralları sadece bireysel alımlar için geçerlidir; kurumsal müşteriler için sözleşmedeki fesih maddesi uygulanır.",
    "[Garanti_Koşulları.pdf] Standart elektronik ürünlerde garanti süresi fatura tarihinden itibaren 2 yıldır.",
    "[Garanti_Koşulları.pdf] Kullanıcı hatası kaynaklı sıvı teması ve kırılma durumları garanti kapsamı dışındadır.",
    "[Garanti_Koşulları.pdf] Garanti kapsamında servise gönderilen ürünlerin kargo ücreti müşteriye değil firmamıza aittir.",
    "[Kargo_Teslimat.pdf] Hafta içi saat 15:00'e kadar verilen standart siparişler aynı gün kargoya teslim edilir.",
    "[Kargo_Teslimat.pdf] Özel üretim siparişlerin teslimat süresi onaydan sonra ortalama 10 iş günüdür.",
    "[İK_İzin_Yönetmeliği.pdf] 1 ila 5 yıl arası kıdeme sahip çalışanların yıllık ücretli izin süresi 14 iş günüdür.",
    "[İK_İzin_Yönetmeliği.pdf] Evlilik izni nikah tarihinden itibaren 3 iş günü olarak ücretli şekilde kullandırılır.",
    "[İK_İzin_Yönetmeliği.pdf] Yıllık izin talepleri en az 7 gün önceden İK portalı üzerinden yönetici onayına sunulmalıdır.",
    "[IT_Güvenlik.pdf] Şirket VPN şifreleri her 90 günde bir değiştirilmeli ve en az 12 karakterden oluşmalıdır.",
    "[IT_Güvenlik.pdf] Müşteri kişisel verilerinin yer aldığı dosyalar kesinlikle kişisel USB belleklere kopyalanamaz.",
    "[Fatura_Ödeme.pdf] Kurumsal alımlarda vade süresi fatura kesim tarihinden itibaren 30 takvim günüdür.",
]

# Tüm dokümanları vektöre çevir
doc_embeddings = bi_encoder.encode(dokumanlar, convert_to_tensor=True)

# 3. Test seti: (Soru, Doğru cevabın listedeki index'i)
test_sorulari = [
    ("Özel ölçü üretim bir ürünü geri gönderebilir miyim?", 2),
    ("Garantiye gönderdiğim bozuk ürünün kargo parasını kim öder?", 6),
    ("Yeni evlenen bir çalışanın kaç gün izni var?", 10),
    ("Kurumsal şirketler aldıkları ürünü 14 günde iade edebilir mi?", 3),
    ("VPN parolamı ne sıklıkla yenilemem gerekiyor?", 12),
]

bi_top1_dogru = 0
bi_top3_dogru = 0
rerank_top1_dogru = 0
rerank_top3_dogru = 0
toplam_bi_ms = 0
toplam_rerank_ms = 0

print("\n" + "=" * 70)
print("BENCHMARK: Bi-Encoder vs. Bi-Encoder + Cross-Encoder (Top-1 & Top-3)")
print("=" * 70)

for soru, dogru_idx in test_sorulari:
    # --- 1. AŞAMA: Sadece Vektör Arama (Bi-Encoder) ---
    t0 = time.perf_counter()
    soru_emb = bi_encoder.encode(soru, convert_to_tensor=True)
    skorlar = util.cos_sim(soru_emb, doc_embeddings)[0]
    top_k = 5
    top_indices = skorlar.argsort(descending=True)[:top_k].tolist()
    bi_ms = (time.perf_counter() - t0) * 1000
    toplam_bi_ms += bi_ms

    bi_top3 = top_indices[:3]
    if top_indices[0] == dogru_idx:
        bi_top1_dogru += 1
    if dogru_idx in bi_top3:
        bi_top3_dogru += 1

    # --- 2. AŞAMA: Reranking (Cross-Encoder) ---
    t1 = time.perf_counter()
    adaylar = [dokumanlar[i] for i in top_indices]
    ikililer = [[soru, doc] for doc in adaylar]
    rerank_skorlar = reranker.predict(ikililer)
    # Adayları reranker skoruna göre büyükten küçüğe sırala
    sirali_aday_idx = rerank_skorlar.argsort()[::-1]
    rerank_sirali_indices = [top_indices[i] for i in sirali_aday_idx]
    rerank_ms = (time.perf_counter() - t1) * 1000
    toplam_rerank_ms += rerank_ms

    rerank_top3 = rerank_sirali_indices[:3]
    if rerank_sirali_indices[0] == dogru_idx:
        rerank_top1_dogru += 1
    if dogru_idx in rerank_top3:
        rerank_top3_dogru += 1

    # Doğru cevabın kaçıncı sırada geldiğini bul
    bi_sira = top_indices.index(dogru_idx) + 1 if dogru_idx in top_indices else "Top-5 dışı"
    rerank_sira = rerank_sirali_indices.index(dogru_idx) + 1 if dogru_idx in rerank_sirali_indices else "Top-5 dışı"

    print(f"\nSORU: {soru}")
    print(f"  [Bi-Encoder] Doğru cevap sırası: {bi_sira}. sıra | {bi_ms:.1f} ms")
    print(f"  [Reranker]   Doğru cevap sırası: {rerank_sira}. sıra | +{rerank_ms:.1f} ms")

n = len(test_sorulari)
print("\n" + "=" * 70)
print("ÖZET SONUÇLAR")
print("=" * 70)
print(f"Sadece Bi-Encoder   -> Top-1: {bi_top1_dogru}/{n} (%{bi_top1_dogru/n*100:.0f}) | Top-3: {bi_top3_dogru}/{n} (%{bi_top3_dogru/n*100:.0f}) | Ort. Süre: {toplam_bi_ms/n:.1f} ms")
print(f"Bi-Encoder+Reranker -> Top-1: {rerank_top1_dogru}/{n} (%{rerank_top1_dogru/n*100:.0f}) | Top-3: {rerank_top3_dogru}/{n} (%{rerank_top3_dogru/n*100:.0f}) | Ort. Süre: {(toplam_bi_ms+toplam_rerank_ms)/n:.1f} ms")