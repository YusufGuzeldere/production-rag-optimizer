import os
from dotenv import load_dotenv
from google import genai
from sentence_transformers import SentenceTransformer, CrossEncoder, util
from pdf_loader import pdf_oku_ve_parcala  # <-- YENİ EKLENDİ

# .env dosyasından GEMINI_API_KEY'i yükle
load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# Modelleri yükle
print("Arama ve sıralama modelleri yükleniyor...")
bi_encoder = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
reranker = CrossEncoder("cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")

# Bilgi tabanını gerçek PDF dosyalarından otomatik yükle
dokumanlar = pdf_oku_ve_parcala("docs", chunk_size=400, overlap=80)
if not dokumanlar:
    raise ValueError("docs/ klasöründe okunacak PDF bulunamadı!")
print(f"Toplam {len(dokumanlar)} parça indekslendi.")


# Tüm dokümanları bir kere vektöre çevir
doc_embeddings = bi_encoder.encode(dokumanlar, convert_to_tensor=True)


def rag_soru_cevap(soru: str, retrieve_k: int = 8, final_k: int = 3):
    # 1. AŞAMA: Bi-Encoder ile hızlı ön eleme
    soru_emb = bi_encoder.encode(soru, convert_to_tensor=True)
    skorlar = util.cos_sim(soru_emb, doc_embeddings)[0]
    aday_indexleri = skorlar.argsort(descending=True)[:retrieve_k].tolist()

    # 2. AŞAMA: Cross-Encoder Reranker ile hassas sıralama
    adaylar = [dokumanlar[i] for i in aday_indexleri]
    ikililer = [[soru, doc] for doc in adaylar]
    rerank_skorlar = reranker.predict(ikililer)
    sirali_idx = rerank_skorlar.argsort()[::-1][:final_k]
    en_iyi_parcalar = [adaylar[i] for i in sirali_idx]

    # 3. AŞAMA: Bağlamı birleştirip LLM'e sıkı kuralla gönder (Generation)
    baglam = "\n".join(f"- {parca}" for parca in en_iyi_parcalar)
    prompt = f"""Sen bir şirket içi bilgi asistanısın.
Aşağıdaki BAĞLAM parçalarına dayanarak kullanıcının sorusunu Türkçe ve net bir şekilde cevapla.

Kurallar:
1. Sadece aşağıdaki bağlam bilgisini kullan, kendi bilgini katma veya uydurma.
2. Eğer sorunun cevabı bağlamda yoksa sadece "Bu bilgi mevcut dokümanlarda yer almıyor." yaz.
3. Cevabının sonunda bilgiyi aldığın kaynak dosya adını köşeli parantez içinde belirt (ör: [İK_İzin_Yönetmeliği.pdf]).

BAĞLAM:
{baglam}

SORU: {soru}
CEVAP:"""

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
    )

    return response.text, en_iyi_parcalar


if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("RAG SİSTEMİ HAZIR! Çıkmak için 'q' yazabilirsin.")
    print("=" * 70)

    while True:
        soru = input("\nSorun: ").strip()
        if soru.lower() == "q":
            break
        if not soru:
            continue

        cevap, kullanilan_parcalar = rag_soru_cevap(soru)
        print("\n--- KULLANILAN TOP-3 PARÇA ---")
        for i, p in enumerate(kullanilan_parcalar, 1):
            print(f"{i}. {p}")
        print("\n--- ASİSTANIN CEVABI ---")
        print(cevap)