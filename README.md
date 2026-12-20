# Multimodal AI Gitar Eğitmeni & Tab Çıkarıcı

Akustik gitar ses kayıtlarından ve MP4 videolardan otomatik **6 telli ASCII tablatür** üreten, **GuitarCRNN v2** ile **Basic Pitch** hibrit motorunu birleştiren ve yerel **Ollama (`llama3.2:3b`)** üzerinden çalışan etkileşimli bir gitar koçu sunan açık kaynaklı bir uygulamadır.

---

## Öne Çıkan Özellikler

* **Çift Motorlu Çıkarım Mimarisi**
  * **Özel Model (GuitarCRNN v2):** GuitarSet (`audio_mono-mic`) üzerinde çıkarılan Constant-Q Transform (CQT) spektrogramlarıyla eğitilmiş `6 × 21` (6 tel, tel başına boş + `0–19` perde) PyTorch modeli.
  * **Hibrit Yedek (Basic Pitch + Pozisyon):** Farklı kayıt ve oda koşullarında alternatif çıkarım sağlayan Spotify Basic Pitch (`MIDI 40–83`) tabanlı motor ve `choose_best_position()` ergonomik klavye pozisyonu seçimi.
* **Sinyal Ön İşleme & Son İşleme**
  * `imageio-ffmpeg` ile `.wav`, `.mp3`, `.mp4`, `.m4a` ve `.ogg` dosyalarının `22050 Hz` mono WAV formatına dönüştürülmesi.
  * 4. dereceden Butterworth yüksek geçiren filtre (`75 Hz` / `80 Hz`), RMS enerji eşiği (`0.04`), onset analizi, tel bazlı güven eşikleri (`E–B`: `0.58`, ince `e`: `0.48`), MIDI tekilleştirme ve `7/12/19` yarım ton harmonik bastırma.
* **Streamlit Arayüzü**
  * Üst metrik kartları (aktif motor, tespit edilen nota sayısı, koç modu).
  * Bloklanmış 6 telli ASCII tab çıktısı, `.txt` indirme ve kronolojik **Zaman Çizelgesi & Notalar** paneli.
* **Korumalı Yerel AI Gitar Koçu (`llama3.2:3b`)**
  * Hazır çalışma kartları (**Parmak Egzersizi**, **Sade Yorum**, **Şarkı Bilgileri**) ve açık uçlu sohbet (`st.chat_input`).
  * Python tabanlı doğrudan nota sayımı yönlendirmesi (`_answer_note_count_directly`), bağlam sıkıştırma ve Türkçe çıktı temizleme / güvenli yedek filtresi (`_clean_coach_output`).

---

## Performans Özeti

### Doğrulama (35 Epoch — CUDA, GuitarSet `processed_v2`)
* **Veri Bölünmesi:** 300 eğitim dosyası (5700 pencere) / 60 doğrulama dosyası (582 pencere)
* **Accuracy:** `%92,49`
* **Nota / Recall:** `%87,46`
* **Precision:** `%80,8`
* **F1 Skoru:** `%84,00` (en düşük doğrulama kaybı `0.2877` — Epoch 18, son `Val Loss`: `0.3214`)

### Kişi-Bağımsız Final Test (Görülmeyen Oyuncu `05_`)
| Alt Mod | Accuracy (%) | Nota / Recall (%) | Precision (%) | F1 (%) |
| :--- | :---: | :---: | :---: | :---: |
| `05_ _COMP` (Eşlik) | 88,72 | 87,39 | 81,2 | 84,2 |
| `05_ _SOLO` (Solo) | 96,26 | 87,73 | 79,4 | 83,4 |

---

## Proje Yapısı

```text
guitar-tab-writer/
├── app.py                      # Streamlit arayüzü, FFmpeg dönüşümü ve koç entegrasyonu
├── baslat.bat                  # Windows yerel başlatma betiği
├── .gitignore                  # Önbellek, sanal ortam ve veri dışlamaları
└── src/
    ├── inference_and_coach.py  # CQT çıkarımı, GuitarCRNN & Basic Pitch motorları, koç filtresi
    ├── model.py                # GuitarCRNN model mimarisi
    ├── preprocess.py           # CQT ön işleme betiği
    ├── tab_utils.py            # Tab ve yardımcı fonksiyonlar
    ├── train.py                # İlk eğitim betiği
    └── train_v2.py             # En iyi checkpoint kayıtlı eğitim betiği
```

---

## Kurulum ve Çalıştırma

1. Sanal ortamı oluşturup bağımlılıkları kurun (`torch`, `torchaudio`, `librosa`, `streamlit`, `basic-pitch`, `imageio-ffmpeg`, `requests`).
2. [Ollama](https://ollama.com/) kurun ve modeli indirin:
   ```bash
   ollama pull llama3.2:3b
   ```
3. Eğitilmiş ağırlık dosyasını (`best_crnn_v2.pth` / `best_crnn.pth`) uygun `models/` dizinine yerleştirin.
4. Uygulamayı başlatın:
   ```bash
   streamlit run app.py
   ```
   *(Windows'ta doğrudan `baslat.bat` ile de çalıştırabilirsiniz.)*
