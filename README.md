<div align="center">
<img src="assets/logo.jpg" width="180" alt="Ripleytia AI Sound Studio Logo">
<br>
<a href="https://github.com/ripleytia/Ripleytia-AI-Cover/releases"><img src="https://img.shields.io/github/v/release/ripleytia/Ripleytia-AI-Cover?style=for-the-badge&color=blueviolet&label=Release" alt="GitHub Release"></a>
<a href="https://github.com/ripleytia/Ripleytia-AI-Cover/stargazers"><img src="https://img.shields.io/github/stars/ripleytia/Ripleytia-AI-Cover?style=for-the-badge&color=gold" alt="Stars"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-00E676?style=for-the-badge" alt="License"></a>
<a href="https://www.patreon.com/Ripleytia"><img src="https://img.shields.io/badge/Patreon-Support-F96854?style=for-the-badge&logo=patreon" alt="Patreon"></a>

# 🎵 Ripleytia AI Sound Studio V5.0 — Master Studio Edition

**UVR5 Special 5 Ultra Ayırıcı • RVC v2 Hibrit Klonlama • 6-Stem Canlı Mini DAW • Video & Karaoke Stüdyosu • Akıllı Önbellekli Dataset & Eğitim İş İstasyonu**

</div>

---

## 🖼️ Uygulamadan Ekran Görüntüleri

<div align="center">

| AI Cover & V5 Stüdyo Reçeteleri (`UVR5 Special 5`) | Canlı Mikser (Gerçek Zamanlı 6-Stem Mini DAW) |
| :---: | :---: |
| <img src="assets/screenshots/01_ai_cover_special5.png" width="100%" alt="AI Cover ve UVR5 Special 5"> | <img src="assets/screenshots/02_mini_daw_mixer.png" width="100%" alt="Canli Mikser Mini DAW"> |

| Video & Kinetik Karaoke Stüdyosu (`NVENC`) | Akıllı Önbellekli Otomatik Dataset Hazırlayıcı |
| :---: | :---: |
| <img src="assets/screenshots/03_video_studio.png" width="100%" alt="Video Studyo"> | <img src="assets/screenshots/04_dataset_builder.png" width="100%" alt="Dataset Hazirlayici"> |

| Profesyonel RVC v2 Ses Modeli Eğitimi (`Pro Mimari`) |
| :---: |
| <img src="assets/screenshots/05_voice_training_pro.png" width="75%" alt="Ses Egitimi Pro"> |

</div>

---

## 🚀 V5.0 Master Studio Edition ile Neler Yeni?

### 1. 🔥 **`UVR5 Special 5`** — 7 Aşamalı Yeni Nesil Çapraz Mimari Ses Ayırıcı
Tek bir modelin kör noktalarını tamamen ortadan kaldıran çok katmanlı yapay zeka birleşimi:
* **Vokal Çekirdeği (4 Bağımsız Sinir Ağı):**
  * `BS-Roformer-Revive3e by Unwa` *(Bleedless SOTA, opsiyonel `±2st TTA` desteği)*
  * `MelBand Roformer Big Beta 6X by Unwa` *(Yüksek dolgunluk ve doğal vokal gövdesi)*
  * `MelBand Roformer Vocals by Becruily` *(Üst frekans parlaklığı ve net telaffuz)*
  * `MDX23C 8KFFT-InstVoc HQ 2` *(Konvolüsyonel çapraz mimari; elektro/akustik gitar ve zil sızıntısını kırar)*
* **Enstrüman (Altyapı) Çekirdeği (6 Model Birleşimi):**
  * `BS-Roformer Revive3e` + `Big Beta 6X` + `Becruily Instrumental` + `Unwa Inst V2` + `MDX23C 8KFFT HQ 2` + Python 3.9 uyumlu 4-Stem **`Demucs v4 (htdemucs_ft)`** *(zaman domeni davul/bas dolgunluğu)*.
* **🌌 Mid-Side (`M/S`) Stereo De-Bleed V5:** Merkez (`Mid`) vokal gövdesine dokunmadan yan kanallara (`Side`) sızan stereo gitar, pad ve zil artıklarını bastırır (mono kayıtlarda vokali bozmadan pas geçer).
* **🎤 Üçlü Karaoke Konsensüsü + Akustik Solo Koruması:** `Gabox Karaoke` + `Aufr33-Viperx Karaoke` + `Becruily Karaoke` çıktıları karmaşık STFT alanında birleştirilir. Geri vokal oranı `%9` altındaysa *(ör. sadece gitar + vokal akustik kayıtlar)* ana heceleri koruma kalkanı devreye girer.
* **🧠 Adaptif Çift De-Reverb + Shield V3:** Parçanın yankı skorunu ölçer; kuru/akustik şarkılarda nefesi koruyan tek geçişli `Anvuew (SDR 19.17)`, yankılı veya konser kayıtlarında ise `UVR-De-Echo-Normal` + `Anvuew` + `BS-Roformer De-Reverb` + **STFT Shield V3** uygular.
* **🏟️ Konser & Seyirci Alkışı Temizliği (Opsiyonel):** `UVR-MDX-NET_Crowd_HQ_1` (`No Crowd` kanalı) + `UVR-DeNoise` ile seyirci gürültüsü ve uğultuyu temizler.
* **🎛️ Kademeli Akıllı Cover Önbelleği:** Her model çıktısı ve `Stage 1-4` birleşimi şarkı klasöründe saklanır; bayrak değişikliğinde veya yarım kalan işlemlerde tamamlanmış aşamalar sıfırdan tekrar çalıştırılmaz ve sessiz/bozuk önbellekler otomatik algılanıp yenilenir.

#### Ayırıcı Profilleri Karşılaştırması

| Profil | Vokal / Enstrüman Motoru | Öne Çıkan Özellik | Kullanım Önerisi |
| :--- | :--- | :--- | :--- |
| **`UVR5 Special 5`** *(Varsayılan)* | 4 Vokal + 6 Enstrüman (Revive3e, Big Beta 6X, Becruily, MDX23C, HTDemucs_ft) | M/S De-Bleed, Üçlü Karaoke Konsensüsü, Adaptif De-Reverb | Maksimum stüdyo kalitesi, akustik gitar+vokal, konser & yoğun rock |
| **`UVR5 Special 4`** | BS-Roformer 1297 + InstVoc Duality V2 + Inst V2 + MDX23C | Shield V3, Konser/Alkış, Opsiyonel TTA & 6-Stem | Klasik V5 ultra kalite |
| **`UVR5 Special 3`** | BS-Roformer 1296 + Duality V2 + Kimberley MelBand | Çift Roformer konsensüsü + Gabox Karaoke + BS De-Reverb | Dengeli yüksek kalite |
| **`UVR5 Special 2`** | Becruily Vocals/Inst + Aufr33 Karaoke + Anvuew De-Reverb | Hızlı 4 aşamalı tek-mimari Roformer | Hızlı cover ve toplu kuyruk |

---

### 2. 🎛️ Canlı Mikser (Gerçek Zamanlı Mini DAW) & 32-Bit Float Mastering
* **7 Kanallı Anlık Mikser (`Lead Vokal`, `Back Vokal`, `Davul`, `Bas`, `Yaylı/Diğer`, `Gitar`, `Piyano`):** Kapak üretimi biter bitmez **6-Stem Demucs (`htdemucs_6s`)** kanallarını ayrı fader, `Mute (M)` ve `Solo (S)` butonlarıyla anlık dengeleyin, **<1 saniyede 20 sn önizleme** alın ve **2 saniyede 32-bit Float** dışa aktarın.
* **Profesyonel DSP Zinciri:**
  * **Reference Auto-EQ Matching:** Orijinal şarkıcının mikrofon/oda LTAS ton eğrisini ölçüp AI vokale uygular.
  * **Analog Air Exciter & Konsonant Kurtarıcı:** `16kHz -> 48kHz` armonik parlaklık + sert ünsüz (`p/t/k/s/ş/ç`) netliği.
  * **Stüdyo Efektleri:** Akıllı De-Esser (`5-9 kHz`), 4-Bant Parametrik EQ (`80Hz` / `250Hz` / `450Hz` / `12kHz`), Sidechain Pocket Ducking (`1-3.5 kHz`), Mid-Side Genişletici ve **-14 LUFS** True-Peak (`-1.0 dBFS`) tek geçişli mastering (`320k MP3`, `24-bit WAV`, `FLAC`).

---

### 3. 🧬 Gelişmiş RVC v2 Dönüşüm & Düet / Punch-In Araçları
* **Ensemble F0 Consensus:** `RMVPE` + `FCPE` hibrit perde takibi ile çatlama ve detone olmadan ton haritası (`rmvpe`, `fcpe`, `ensemble_consensus`, `crepe`, `pm`, `harvest`).
* **Hassas Ondalıklı Pitch (`0.1` semitone adım)** ve enstrümanı bozmadan yalnızca vokal transpozisyonu.
* **Formant Shifter, Breath Passthrough (Orijinal Nefes Ekleme) ve 20ms RMS Zarf Eşleme.**
* **Bölüm Bazlı Düet & Punch-In:** Farklı zaman aralıklarına farklı ses modelleri/pitch tanımlama (`00:00-01:10: Model_A, p=0`) ve hatalı tek bir cümleyi tüm şarkıyı baştan ayırmadan yeniden çevirme (**Punch-In**).
* **AI Ses Klonlama Kalite Raporu:** Cover sonrasında doğallık, ton sadakati ve SDR skorlarını raporlar.

---

### 4. 🎬 Video & Kinetik Karaoke Stüdyosu
* Üretilen cover parçasını **16:9 YouTube (`1920x1080`)**, **9:16 TikTok / Reels / Shorts (`1080x1920`)** veya **1:1 (`1080x1080`)** formatında `.MP4` videoya dönüştürün.
* Otomatik bulanık kapak arka planı, gerçek zamanlı ses spektrum barları, LRCLIB üzerinden zaman senkronlu (`.LRC`) karaoke alt yazısı + Türkçe çeviri ve **NVIDIA NVENC** donanım hızlandırma.

---

### 5. 📦 Akıllı Önbellekli Otomatik Dataset Hazırlayıcı & RVC v2 Eğitim Stüdyosu
* **Çoklu Yerel Dosya & YouTube Playlist Desteği:** Modern `yt-dlp` köprüsüyle birden fazla video/playlist ve yerel ses/video dosyasını tek veri setinde birleştirir.
* **3 Aşamalı Dataset Önbelleği (`datasets/_cache/`):**
  * **Aşama 1 (Ana Vokal Ayırma):** `UVR5 Special 5/4/3/2` veya `MDX`.
  * **Aşama 2 (Karaoke):** Geri vokal / 2. konuşmacı temizliği.
  * **Aşama 3 (De-Reverb + Shield):** Yankı temizliği.
  * **Sessizlik kesme hassasiyetini (`20-50 dB`), örnekleme hızını (`48k/44.1k/40k/32k`) veya tikleri değiştirdiğinizde** tamamlanmış ayrıştırma adımları önbellekten saniyeler içinde geri çağrılır! İsterseniz **`🔄 Sıfırdan Dataset Hazırla (Önbelleği Yoksay)`** tikiyle taze işleyebilirsiniz.
* **Kısa Kelime Koruması & Stüdyo Polishing:** `75Hz` Highpass + `NoiseGate` + `-1.5 dBFS` normalizasyon + **`0.5 sn`** alt eşiğiyle kısa konuşma tepkilerini kaybetmeden kesim yapar.
* **Dataset Kalite & SNR Denetçisi:** `SNR (dB)`, kırpılma (`clipping %`) ve net süre analizi (`A+`..`C`).
* **Profesyonel RVC v2 Eğitimi (Applio Entegrasyonu):**
  * Hazır ön eğitimler: **`TITAN-Medium`**, **`Snowie V3.1`**, **`Ov2Super`**, **`KLM 4.9 HFG`**, **`RIN_E3`**, **`SingerPreTrain`**.
  * **Pro Mimari Sekmesi:** Sample Rate (`40k/48k/32k`), Vocoder (`HiFi-GAN`/`RefineGAN`), Embedder (`contentvec`, `japanese/chinese-hubert-base`), Index Algo (`Auto/Faiss/KMeans`), Batch Size, Kayıt Sıklığı, VRAM dostu Checkpointing ve Tek Tıkla **Akıllı Epoch Hesaplayıcı**.
  * **Eğitim İçi / Sonrası Doğrulama:** **Loss Grafiği** çizimi, güvenli durdurup ağırlık kaydetme ve **5s Hızlı Ses Testi**.

---

## 📥 Kurulum ve Kullanım

### Yöntem 1: Tek Tıkla Kurulum Sihirbazı (Önerilen)
1. [Releases (Sürümler)](https://github.com/ripleytia/Ripleytia-AI-Cover/releases) sayfasından en güncel **`Ripleytia_AI_Sound_Studio_V5.0_Setup.zip`** paketini indirin (veya doğrudan **`Setup.exe`**).
2. `Setup.exe` dosyasını çalıştırın, kurulum klasörünü seçin ve **"Kurulumu Başlat"** butonuna basın.
3. Sihirbaz Python sanal ortamını, bağımlılıkları ve temel AI modellerini yapılandırıp masaüstünüze **Ripleytia AI Studio** kısayolu oluşturacaktır.

### Yöntem 2: Kaynak Koddan Çalıştırma (Geliştiriciler İçin)

```bash
git clone https://github.com/ripleytia/Ripleytia-AI-Cover.git
cd Ripleytia-AI-Cover
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
```

Başlatmak için:

```bash
Start-SuperGUI.bat
```
veya doğrudan:
```bash
.\venv\Scripts\python.exe src\super_gui.py
```

> **Not:** İlk **`UVR5 Special 5`** çalıştırmanızda yeni Roformer ve `htdemucs_ft` ağırlıkları `mdxnet_models/` klasörüne **otomatik olarak indirilir** (`.part` doğrulamalı kesintisiz indirme); sonrasında tüm ayrıştırmalar yerel önbellekten hızla çalışır. Model eğitimi için Applio kurulum yolu (`src/voice_trainer.py`) varsayılan sistem dizinine göre yapılandırılabilir.

---

## 📁 Proje Mimarisi

```text
Ripleytia-AI-Cover/
├── src/
│   ├── super_gui.py             # CustomTkinter V5.0 ana masaüstü stüdyosu (9 sekme)
│   ├── main.py                  # UVR5 Special 5/4/3/2 ayrıştırma + RVC + 32-bit Mastering hattı
│   ├── uvr_model_support.py     # Özel Roformer kataloğu, doğrulamalı indirici & Py3.9 Demucs motorları
│   ├── vocal_shield.py          # STFT Shield V3, M/S De-Bleed V5, Karaoke Konsensüs & Adaptif Yankı
│   ├── audio_restorer_v5.py     # Ön-onarım, Auto-EQ Match, Air Exciter, TTA, 32-bit Mixer (-14 LUFS)
│   ├── dataset_builder.py       # 3 aşamalı önbellekli çoklu dosya/YouTube dataset hazırlayıcı
│   ├── voice_trainer.py         # Applio RVC v2 eğitim otomasyonu, loss grafiği & 5s hızlı test
│   ├── mini_daw_mixer.py        # Gerçek zamanlı 7 kanallı 6-Stem Mini DAW mikseri
│   ├── video_studio.py          # NVENC destekli spektrum + LRC karaoke MP4 video üretici
│   ├── multi_singer_duet.py     # Çoklu şarkıcı düet yönlendiricisi & bölgesel Punch-In
│   ├── cache_manager_v5.py      # Akıllı ara WAV & dataset önbellek tarayıcı/temizleyici
│   └── ...                      # Analiz, F0 çıkarımı, indirici, geçmiş & toplu kuyruk modülleri
├── assets/
│   ├── logo.jpg / ripleytia_icon.ico
│   └── screenshots/             # V5.0 arayüz ekran görüntüleri
├── mdxnet_models/               # Roformer YAML yapılandırmaları ve indirilen ayırıcı ağırlıklar
├── installer_gui.py             # V5.0 Tek tıkla grafiksel kurulum sihirbazı
├── build_release_package.py     # Setup.exe + Release Zip paketleyici
├── Start-SuperGUI.bat           # Hızlı başlatıcı
└── requirements.txt             # Python bağımlılıkları
```

---

## 💖 Projeye Destek Olun
Bu proje tamamen ücretsiz ve açık kaynaklıdır. Yıldız (⭐) vererek veya [Patreon üzerinden](https://www.patreon.com/Ripleytia) destek olarak yeni modellerin ve sürümlerin geliştirilmesine katkıda bulunabilirsiniz.
