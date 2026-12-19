# Production RAG Optimizer

Kurumsal dokümanlar üzerinde **halüsinasyon yapmayan, kaynak gösteren ve iki aşamalı arama (Two-Stage Retrieval)** kullanan uçtan uca bir RAG (Retrieval-Augmented Generation) sistemi.

## Öne Çıkan Özellikler
- **Otomatik PDF Okuma & Overlap Chunking (`pdf_loader.py`):** `docs/` klasöründeki PDF dosyalarını okur ve bağlam kopmaması için kayan pencere (`chunk_size=400`, `overlap=80`) yöntemiyle parçalar.
- **İki Aşamalı Arama (Two-Stage Retrieval):**
  1. **Bi-Encoder:** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` ile hızlı ön eleme (`retrieve_k`).
  2. **Cross-Encoder Reranker:** `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` ile hassas yeniden sıralama (`final_k`).
- **Grounded Generation (`rag_pipeline.py`):** **Gemini 3.5 Flash Lite** modeliyle sadece getirilen bağlama dayalı, uydurmayan ve kaynak dosya adı belirten yanıtlar üretir.
- **Otomatik Değerlendirme (`evaluate.py`):** Çoklu politika ayrımı ve halüsinasyon kontrolü dahil otomatik test setiyle sistemin doğruluğunu ölçer.

## Kurulum ve Çalıştırma

```bash
pip install sentence-transformers google-genai python-dotenv pypdf
echo 'GEMINI_API_KEY="BURAYA_API_ANAHTARINI_YAPISTIR"' > .env