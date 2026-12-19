# Ollama di Google Colab

Satu file Python (`ollama.py`) untuk menjalankan [Ollama](https://ollama.com) di runtime GPU Google Colab, lengkap dengan UI Gradio untuk menarik, menghapus, dan mengobrol dengan model GGUF dari Hugging Face. Opsional: buka API Ollama ke internet lewat Cloudflare Tunnel.

Script aman dijalankan ulang (idempotent): Ollama yang sudah terpasang dilewati, server lama dimatikan dulu, dan UI lama ditutup sebelum yang baru dibuat.

## Fitur

- Cek runtime otomatis (GPU, VRAM, RAM, disk) dan berhenti dengan pesan jelas jika bukan runtime GPU
- Pasang Ollama, jalankan server, dan tarik model default dari katalog bawaan
- UI Gradio berpassword dengan dua tab:
  - **Chat**: obrolan dengan parameter yang bisa diatur (temperature, top-p, top-k, context, seed, system prompt)
  - **Model**: cari repo GGUF di Hugging Face, lihat daftar quant beserta ukuran dan label kecocokan di GPU, pull, dan hapus model
- Cloudflare Tunnel opsional agar API Ollama bisa diakses lewat domain milikmu
- KV cache terkuantisasi (q8_0) dan flash attention untuk menghemat VRAM
- Keep-alive di akhir script supaya sesi Colab tidak menganggur

## Persyaratan

- Akun Google dengan akses Colab
- Runtime **T4 GPU** (Runtime > Change runtime type > T4 GPU)
- Opsional: token Hugging Face (menghindari rate limit)
- Opsional untuk tunnel: akun Cloudflare dengan domain sendiri

## Cara pakai

1. Buka [Google Colab](https://colab.research.google.com), buat notebook baru, dan pilih runtime T4 GPU.
2. Buka `ollama.py`, lalu isi bagian **Pengaturan** di atas file (lihat tabel di bawah). Minimal `SECRETS["UI_PASSWORD"]`.
3. Tempel seluruh isi file ke satu cell, lalu jalankan.
4. Tunggu sampai muncul baris `READY`. Link UI (`https://xxxx.gradio.live`) dicetak di baris `[OK  ] UI`.
5. Buka link itu dan login dengan `UI_USER` dan `UI_PASSWORD`.

Jika kamu memakai Colab CLI, file ini juga bisa dijalankan dengan `colab exec -f ollama.py`.

> Cell sengaja tidak selesai karena ada loop keep-alive di akhir file. Klik **Stop** untuk berhenti, atau tunggu sampai `MAKS_JAM` tercapai.

## Pengaturan

Semua ada di bagian atas `ollama.py`.

| Variabel | Fungsi | Default |
|---|---|---|
| `SECRETS["UI_PASSWORD"]` | Password login UI. **Wajib diisi**, script berhenti jika kosong | `""` |
| `SECRETS["HF_TOKEN"]` | Token Hugging Face (opsional). Jika diisi, harus valid | `""` |
| `SECRETS["CLOUDFLARE_TUNNEL_TOKEN"]` | Token tunnel, dipakai jika `USE_TUNNEL = True` | `""` |
| `USE_TUNNEL` | Aktifkan Cloudflare Tunnel | `False` |
| `HOSTNAME` | Domain publik yang dipetakan ke tunnel | `https://ollama.example.com` |
| `UI_USER` | Username login UI | `admin` |
| `PILIH` | Model yang ditarik otomatis (harus key di `CATALOG`) | `Qwen3.5-9B` |
| `QUANT` | `auto`, `Q3_K_M`, `Q4_K_M`, `Q5_K_M`, `Q6_K`, atau `Q8_0` | `auto` |
| `CTX_DEFAULT` | Panjang konteks awal. Makin besar makin banyak VRAM | `8192` |
| `KV_CACHE_Q8` | Kuantisasi KV cache untuk hemat VRAM | `True` |
| `KEEP_ALIVE` | Lama model tetap di VRAM setelah dipakai | `30m` |
| `MAKS_JAM` | Batas waktu loop keep-alive | `42` |

## Katalog model bawaan

Model-model ini muncul sebagai saran awal di tab **Model**. Semuanya repo komunitas di Hugging Face, bukan rilis resmi.

| Key | Repo | Kegunaan | Ukuran |
|---|---|---|---|
| `Gemma3-4B` | `mradermacher/gemma-3-4b-it-heretic-v1.2-i1-GGUF` | Chat umum, penulisan | Ringan |
| `Gemma4-E4B` | `HauhauCS/Gemma-4-E4B-Uncensored-HauhauCS-Aggressive` | Chat umum, kreativitas | Relatif ringan |
| `Qwen3.5-4B` | `HauhauCS/Qwen3.5-4B-Uncensored-HauhauCS-Aggressive` | Chat umum, instruksi | Ringan |
| `Qwen3.5-9B` | `HauhauCS/Qwen3.5-9B-Uncensored-HauhauCS-Aggressive` | Reasoning, analisis (default) | Menengah |
| `Gemma4-12B` | `HauhauCS/Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced` | Analisis, multimodal | Lebih besar |
| `Qwen2.5-7B` | `mradermacher/Qwen2.5-7B-Instruct-abliterated-GGUF` | Chat umum, analisis teks | Menengah |
| `Qwen2.5-Coder-7B` | `bartowski/Qwen2.5-Coder-7B-Instruct-abliterated-GGUF` | Coding, debugging | Menengah |
| `Llama3.3-8B-Thinking` | `mradermacher/Llama3.3-8B-Instruct-Thinking-Heretic-Uncensored-Claude-4.5-Opus-High-Reasoning-i1-GGUF` | Reasoning | Menengah |
| `DeepSeek-V4-Qwen3.5-9B` | `mradermacher/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic-GGUF` | Matematika, STEM | Menengah |
| `Cyber-Ornith-9B` | `mradermacher/Cyber-Ornith-1.5-9B-OBLITERATED-i1-GGUF` | Cybersecurity, terminal, agentic | Menengah |

Untuk menambah model sendiri, tambahkan entri di `CATALOG`, atau cukup isi kolom **Repo manual** di tab Model tanpa mengubah kode.

Tips VRAM (T4 = 16 GB): untuk `Gemma4-12B` hindari `Q8_0`. Label di tab Model (✅ muat di GPU / ⚠️ sebagian di CPU / ❌ kegedean) hanya estimasi dari ukuran file, bukan jaminan, karena konteks panjang butuh VRAM tambahan.

## Cloudflare Tunnel (opsional)

Tunnel membuat API Ollama bisa diakses lewat domainmu selama runtime Colab hidup.

1. Di Cloudflare Zero Trust, buat tunnel (Networks > Tunnels) dan salin token-nya ke `SECRETS["CLOUDFLARE_TUNNEL_TOKEN"]`.
2. Di **Public Hostname**, isi Hostname dengan domainmu dan Service dengan `http://127.0.0.1:11434`.
3. Set `HOSTNAME` di script ke domain yang sama dan `USE_TUNNEL = True`.
4. Jalankan script. Jika berhasil, muncul baris `[OK  ] Tunnel`.

Contoh pemakaian setelah tunnel aktif:

```bash
curl https://ollama.example.com/api/tags
```

Jika kamu memasang Cloudflare Access dengan service token, tambahkan header `CF-Access-Client-Id` dan `CF-Access-Client-Secret` pada setiap permintaan.

## Keamanan

- **Jangan commit atau bagikan `ollama.py` setelah kamu mengisi secrets.** Simpan salinan berisi secret di luar repo, atau isi secrets hanya di Colab.
- Link `gradio.live` bersifat publik dan berubah tiap run. Satu-satunya pengamannya adalah `UI_PASSWORD`, jadi pakai password yang kuat.
- Ollama dijalankan dengan `OLLAMA_HOST=0.0.0.0:11434`, dan **API Ollama tidak punya autentikasi sendiri**. Jika memakai tunnel, pasang Cloudflare Access atau service token agar API tidak terbuka bebas.
- Hasil `colab log` bisa memuat secret jika kamu mencetaknya. Jangan bagikan log mentah.

## Pemecahan masalah

| Gejala | Penyebab dan solusi |
|---|---|
| `Preflight gagal: GPU` | Runtime bukan GPU. Ganti ke T4 GPU, lalu jalankan ulang |
| `UI_PASSWORD kosong` | Isi `SECRETS["UI_PASSWORD"]` |
| `HF_TOKEN ditolak` | Token salah atau kedaluwarsa. Buat token baru atau kosongkan |
| `HF error 429` di tab Model | Kena rate limit Hugging Face. Isi `HF_TOKEN` |
| Tunnel membalas 403 | Ollama menolak Host header. Di Public Hostname > HTTP Settings, set HTTP Host Header ke `127.0.0.1:11434` |
| Tunnel membalas 530 sesaat | Normal tepat setelah tunnel terdaftar. Script mencoba ulang otomatis |
| Model gagal dimuat atau lambat | VRAM tidak cukup. Pilih quant lebih kecil atau kurangi `CTX_DEFAULT` |
| Link `gradio.live` tidak muncul | Koneksi bermasalah. Jalankan ulang |

## Batasan

- Disk `/content` bersifat sementara. Model yang sudah ditarik **hilang** saat runtime berhenti, dan akan diunduh ulang pada sesi berikutnya.
- Colab membatasi umur sesi (dan kuota GPU), apa pun nilai `MAKS_JAM`. Keep-alive tidak menjamin runtime tidak diputus.
- Tunnel dan UI ikut mati ketika runtime berhenti.
- Jalur penarikan model memakai file GGUF tunggal. Model yang dipecah (`-00001-of-0000N`) dilewati di daftar quant.

## Tanggung jawab penggunaan

Banyak model di katalog adalah varian *uncensored* atau *abliterated* buatan komunitas. Kamu bertanggung jawab atas cara memakainya dan atas kepatuhan pada lisensi serta ketentuan tiap model, Ollama, Hugging Face, dan Google Colab.

## Lisensi

Tambahkan file `LICENSE` sesuai pilihanmu.
