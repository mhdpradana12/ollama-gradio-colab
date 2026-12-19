# -*- coding: ascii -*-
# OLLAMA COLAB \u2014 cek runtime, install, jalanin server, tarik model, tunnel Cloudflare, UI Gradio
# Single file, aman di-run ulang. Butuh runtime T4 GPU.
# Jalanin: colab exec -f main.py
#
# Tunnel (USE_TUNNEL = True) butuh: CLOUDFLARE_TUNNEL_TOKEN di SECRETS, dan di dashboard Cloudflare
# (Zero Trust > Networks > Tunnels > Public Hostname): Hostname = HOSTNAME, Service = http://127.0.0.1:11434
# Kalau Ollama balas 403: Additional settings > HTTP Settings > HTTP Host Header = 127.0.0.1:11434
# Tunnel mati kalau runtime Colab berhenti. Pasang Cloudflare Access / service token supaya API nggak terbuka bebas.
# UI Gradio: link publik gradio.live (berubah tiap run), dilindungi UI_USER + UI_PASSWORD.
import contextlib, io, json, os, platform, re, shutil, subprocess, sys, time
import psutil, requests

# ---------- Pengaturan ----------
# Secrets: isi langsung di sini. Kosongin "" kalau belum punya.
# Jangan di-commit atau di-share filenya (termasuk hasil `colab log`).
SECRETS = {
    "HF_TOKEN": "",                  # opsional, buat hindari rate limit HF
    "CLOUDFLARE_TUNNEL_TOKEN": "",   # dipakai kalau USE_TUNNEL = True
    "UI_PASSWORD": "",               # WAJIB diisi: password login UI Gradio (link-nya publik)
}

USE_TUNNEL = False                              # True = pakai Cloudflare Tunnel (butuh akun + domain sendiri)
HOSTNAME = "https://ollama.example.com"         # domain publik yang dipetakan ke tunnel (ganti dengan milikmu)
UI_USER = "admin"                               # username login UI Gradio

# Model default yang ditarik otomatis oleh script ini (harus key di CATALOG).
# Semua model di CATALOG juga muncul sebagai saran awal di UI; repo lain bisa dicari atau diisi manual.
#   Gemma3-4B / Qwen3.5-4B / Gemma4-E4B  -> ringan, chat umum & penulisan
#   Qwen3.5-9B                           -> chat kompleks, reasoning, analisis (default)
#   Gemma4-12B                           -> paling besar, analisis & multimodal
#   Qwen2.5-7B                           -> chat umum, analisis teks
#   Qwen2.5-Coder-7B                     -> coding, debugging, bikin script
#   Llama3.3-8B-Thinking                 -> reasoning & pemecahan masalah
#   DeepSeek-V4-Qwen3.5-9B               -> matematika, STEM, eksperimen
#   Cyber-Ornith-9B                      -> cybersecurity, terminal, agentic
PILIH = "Qwen3.5-9B"
# "auto" = Ollama pilih sendiri (default Q4_K_M kalau ada). Lebih tinggi = lebih bagus tapi lebih berat.
# Pilihan: "auto", "Q3_K_M", "Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0"
# Q3 lebih hemat VRAM tapi kualitas turun. Untuk Gemma4-12B jangan pakai Q8 (VRAM T4 bisa habis).
QUANT = "auto"

OLLAMA = "http://127.0.0.1:11434"
HF = "https://huggingface.co"
PORT = 7860                 # port UI Gradio (lokal; keluarnya lewat link share gradio.live)
DEFAULT_AUTHOR = "unsloth"  # filter author awal di pencarian repo HF (kosongin = semua)
OVERHEAD_GIB = 1.5          # cadangan VRAM buat KV cache + overhead CUDA
OFFLOAD_EXTRA_GIB = 8       # batas model masih "bisa" dengan sebagian layer di RAM CPU
CTX_DEFAULT = 8192          # makin besar = makin banyak VRAM; juga nilai awal slider num_ctx di UI
KV_CACHE_Q8 = True          # hemat VRAM KV cache
MAX_LOADED_MODELS = 1       # T4 cuma 16 GB
KEEP_ALIVE = "30m"
STARTUP_TIMEOUT = 90
LOG = "/content/ollama.log"
TUNNEL_LOG = "/content/cloudflared.log"

# key: (judul, repo HF, fungsi, karakter, ukuran)
CATALOG = {
    "Gemma3-4B": ("Gemma 3 4B Heretic",
                  "mradermacher/gemma-3-4b-it-heretic-v1.2-i1-GGUF",
                  "Chat umum, tanya jawab, penulisan.",
                  "Mengurangi penolakan (refusal).", "Ringan"),
    "Gemma4-E4B": ("Gemma 4 E4B Aggressive",
                   "HauhauCS/Gemma-4-E4B-Uncensored-HauhauCS-Aggressive",
                   "Chat umum, roleplay, kreativitas.",
                   "Uncensored dengan karakter agresif.", "Relatif ringan"),
    "Qwen3.5-4B": ("Qwen3.5 4B Aggressive",
                   "HauhauCS/Qwen3.5-4B-Uncensored-HauhauCS-Aggressive",
                   "Chat umum, instruksi, penulisan.",
                   "Uncensored.", "Ringan"),
    "Qwen3.5-9B": ("Qwen3.5 9B Aggressive",
                   "HauhauCS/Qwen3.5-9B-Uncensored-HauhauCS-Aggressive",
                   "Chat kompleks, reasoning, analisis.",
                   "Uncensored.", "Menengah"),
    "Gemma4-12B": ("Gemma 4 12B QAT Balanced",
                   "HauhauCS/Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced",
                   "Chat, analisis, multimodal.",
                   "Uncensored dengan pendekatan balanced.", "Lebih besar"),
    "Qwen2.5-7B": ("Qwen2.5 7B Abliterated",
                   "mradermacher/Qwen2.5-7B-Instruct-abliterated-GGUF",
                   "Chat umum, penulisan, analisis teks.",
                   "Mengurangi refusal.", "Menengah"),
    "Qwen2.5-Coder-7B": ("Qwen2.5 Coder 7B Abliterated",
                         "bartowski/Qwen2.5-Coder-7B-Instruct-abliterated-GGUF",
                         "Programming, debugging, coding, menjelaskan kode, membuat script.",
                         "Model khusus coding, mengurangi refusal.", "Menengah"),
    "Llama3.3-8B-Thinking": ("Llama 3.3 8B Thinking Heretic",
                             "mradermacher/Llama3.3-8B-Instruct-Thinking-Heretic-Uncensored-Claude-4.5-Opus-High-Reasoning-i1-GGUF",
                             "Reasoning, analisis, pemecahan masalah.",
                             "Thinking dan uncensored.", "Menengah"),
    "DeepSeek-V4-Qwen3.5-9B": ("DeepSeek V4 Pro Qwen3.5 9B",
                               "mradermacher/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic-GGUF",
                               "Reasoning, matematika, STEM, analisis dan eksperimen.",
                               "Uncensored / Heretic.", "Menengah"),
    "Cyber-Ornith-9B": ("Cyber-Ornith 1.5 9B",
                        "mradermacher/Cyber-Ornith-1.5-9B-OBLITERATED-i1-GGUF",
                        "Cybersecurity, terminal, coding, tool-use dan agentic workflow.",
                        "Abliterated.", "Menengah"),
}

if PILIH not in CATALOG:
    raise RuntimeError(f"'{PILIH}' nggak ada di CATALOG: {list(CATALOG)}")
judul, repo, _, _, ukuran = CATALOG[PILIH]

# Gagal cepat: UI-nya publik, jadi jangan sampai jalan tanpa password
if not SECRETS.get("UI_PASSWORD"):
    raise RuntimeError("UI_PASSWORD kosong. Isi di SECRETS, UI publik wajib pakai password.")


# ---------- Helper ----------
def show(status, label, detail):
    # Format seragam: [OK  ] GPU     : ...
    print(f"[{status:<4}] {label:<8}: {detail}")


def run(cmd):
    # Jalanin perintah shell, tahan outputnya. Kalau gagal, cetak 2000 karakter terakhir
    # (biasanya error-nya ada di ujung) lalu hentikan script.
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if r.returncode != 0:
        print((r.stdout + r.stderr)[-2000:])
        raise RuntimeError(f"Gagal: {cmd}")
    return r.stdout


# ---------- 1) Cek runtime ----------
# GPU wajib: nvidia-smi gagal = runtime bukan GPU, langsung berhenti.
try:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    ).stdout.splitlines()[0]   # GPU pertama saja (Colab cuma kasih 1)
    GPU_NAME, mem = [x.strip() for x in out.split(",")]   # mem dalam MiB
    VRAM_GIB = int(mem) / 1024   # dipakai UI buat label kecocokan model
    show("OK", "GPU", f"{GPU_NAME}, VRAM {VRAM_GIB:.1f} GiB")
except Exception:
    show("FAIL", "GPU", "nggak kedetek. Runtime > Change runtime type > T4 GPU")
    raise RuntimeError("Preflight gagal: GPU")

# RAM pakai "available" (yang beneran bisa dipakai). Di bawah 8 GiB, offload layer ke CPU gampang gagal.
# Disk /content itu storage sementara; satu model GGUF bisa 3-15 GiB.
ram = psutil.virtual_memory().available / 2**30
disk = shutil.disk_usage("/content").free / 2**30
show("OK" if ram >= 8 and disk >= 20 else "WARN", "Sistem",
     f"RAM {ram:.0f} GiB, disk {disk:.0f} GiB bebas, Python {platform.python_version()}")

# ---------- 2) Ollama (skip kalau udah ada) ----------
if not shutil.which("ollama"):
    # Installer butuh curl + zstd (ekstrak paket); pciutils (lspci) dan lshw buat deteksi GPU.
    missing = [p for p in ("curl", "zstd", "lspci", "lshw") if not shutil.which(p)]
    if missing:
        run("apt-get update -qq && apt-get install -y -qq zstd curl pciutils lshw")
    run("curl -fsSL https://ollama.com/install.sh | sh")   # script resmi, jalan sebagai root di Colab

OLLAMA_BIN = shutil.which("ollama")
if not OLLAMA_BIN:
    raise RuntimeError("Ollama binary nggak ketemu setelah install.")

# ---------- 3) Hugging Face (opsional, tapi kalau diset harus valid) ----------
# Token cuma buat hindari rate limit HF. Token salah sengaja dibikin FAIL:
# lebih baik ketahuan sekarang daripada error 401 yang membingungkan pas tarik model.
token = SECRETS.get("HF_TOKEN")
if not token:
    show("WARN", "HF", "HF_TOKEN kosong, lanjut tanpa token (repo public tetap bisa)")
else:
    try:
        from huggingface_hub import HfApi
        who = HfApi().whoami(token=token)
        show("OK", "HF", f"login sebagai {who['name']}")
    except Exception as e:
        raise RuntimeError(
            f"HF_TOKEN ditolak/nggak bisa divalidasi ({e}). Bikin token baru atau kosongkan."
        ) from e
HF_HEADERS = {"Authorization": f"Bearer {token}"} if token else {}   # dipakai UI buat API HF
del token   # token mentah dihapus; yang tersisa cuma HF_HEADERS

# ---------- 4) Jalankan server ----------
env = os.environ.copy()
env["OLLAMA_HOST"] = "0.0.0.0:11434"   # Ekspos ke Cloudflare
env["OLLAMA_CONTEXT_LENGTH"] = str(CTX_DEFAULT)
env["OLLAMA_MAX_LOADED_MODELS"] = str(MAX_LOADED_MODELS)
env["OLLAMA_KEEP_ALIVE"] = KEEP_ALIVE
env["OLLAMA_FLASH_ATTENTION"] = "1"    # dibutuhkan KV cache terkuantisasi
if KV_CACHE_Q8:
    env["OLLAMA_KV_CACHE_TYPE"] = "q8_0"

subprocess.run(["pkill", "-x", "ollama"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(2)

with open(LOG, "w") as log_file:   # child mewarisi file descriptor, aman ditutup di sini
    proc = subprocess.Popen(
        [OLLAMA_BIN, "serve"], env=env,
        stdout=log_file, stderr=subprocess.STDOUT, start_new_session=True,
    )

ready = False
for _ in range(STARTUP_TIMEOUT):
    if proc.poll() is not None:   # proses sudah mati, nggak usah nunggu terus
        break
    try:
        if requests.get(f"{OLLAMA}/api/version", timeout=3).status_code == 200:
            ready = True
            break
    except requests.RequestException:
        pass
    time.sleep(1)

if not ready:
    print("Log Ollama:")
    with open(LOG) as f:
        print(f.read()[-5000:])
    raise RuntimeError("Ollama gagal dijalankan.")

ver = requests.get(f"{OLLAMA}/api/version", timeout=10).json().get("version")
show("OK", "Ollama", f"v{ver} jalan")

# ---------- 5) Tarik model default ----------
model = f"hf.co/{repo}" + (f":{QUANT}" if QUANT != "auto" else "")

with requests.post(f"{OLLAMA}/api/pull", json={"model": model}, stream=True, timeout=(10, 600)) as r:
    for line in r.iter_lines():
        if not line:
            continue
        d = json.loads(line)
        if "error" in d:
            raise RuntimeError(f"Pull gagal: {d['error']}\nCek apakah repo punya GGUF / coba quant lain atau 'auto'.")
        if d.get("total") and d.get("completed") is not None:
            print(f"\r[....] Pull    : {d['completed'] * 100 // d['total']}%", end="", flush=True)
print("\r", end="")   # hapus baris progress, diganti baris status di bawah
show("OK", "Model", judul)

# ---------- 6) Cloudflare Tunnel (opsional) ----------
if USE_TUNNEL:
    tunnel_token = SECRETS.get("CLOUDFLARE_TUNNEL_TOKEN")
    if not tunnel_token:
        raise RuntimeError("CLOUDFLARE_TUNNEL_TOKEN kosong. Isi di SECRETS atau set USE_TUNNEL = False.")

    if not shutil.which("cloudflared"):
        run("curl -fsSL -o /usr/local/bin/cloudflared "
            "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 "
            "&& chmod +x /usr/local/bin/cloudflared")

    subprocess.run(["pkill", "-x", "cloudflared"], check=False)   # matikan tunnel lama
    time.sleep(2)
    tunnel = subprocess.Popen(
        ["cloudflared", "tunnel", "--no-autoupdate", "run"],
        env={**os.environ, "TUNNEL_TOKEN": tunnel_token},   # token lewat env, nggak muncul di daftar proses
        stdout=open(TUNNEL_LOG, "w"), stderr=subprocess.STDOUT, start_new_session=True)
    del tunnel_token

    for _ in range(40):
        logs = open(TUNNEL_LOG).read()
        if tunnel.poll() is not None:
            raise RuntimeError("cloudflared berhenti:\n" + logs[-1000:])
        if "Registered tunnel connection" in logs:
            break
        time.sleep(1)
    else:
        raise RuntimeError("Tunnel belum registered setelah 40 detik:\n" + logs[-1000:])

    # Tes lewat domain publik
    try:
        for _ in range(10):   # 530 sesaat setelah register = edge belum siap, coba lagi
            r = requests.get(f"{HOSTNAME}/api/version", timeout=30, allow_redirects=False)
            if r.status_code != 530:
                break
            time.sleep(3)
        if r.status_code == 200:
            show("OK", "Tunnel", HOSTNAME)
        elif r.status_code in (301, 302, 401, 403):
            # Bedakan penyebab: kirim Host publik langsung ke Ollama lokal. 403 = Ollama yang menolak Host header.
            host = HOSTNAME.split("://", 1)[-1]
            local = requests.get(f"{OLLAMA}/api/version", headers={"Host": host}, timeout=5).status_code
            if local == 403:
                show("WARN", "Tunnel", f"HTTP {r.status_code}, Ollama menolak Host header")
                show("INFO", "Saran", "Public Hostname > HTTP Settings: HTTP Host Header = 127.0.0.1:11434, lalu run ulang")
            else:
                show("WARN", "Tunnel", f"HTTP {r.status_code}, kemungkinan kena Cloudflare Access")
                show("INFO", "Saran", "Cek Zero Trust > Access, atau Security > Events di dashboard")
        else:
            show("WARN", "Tunnel", f"HTTP {r.status_code}: {r.text[:80]!r}")
    except requests.RequestException as e:
        show("WARN", "Tunnel", f"gagal ({type(e).__name__})")
        show("INFO", "Saran", "Cek Public Hostname, DNS, dan Access di dashboard")

# ---------- 7) UI Gradio: kelola model (pull/hapus) + chat debug ----------
run(f"{sys.executable} -m pip -q install -U gradio")
import gradio as gr

if "demo" in globals():     # re-run: tutup UI lama biar port bebas
    try:
        demo.close()
    except Exception:
        pass

# Ambil label quant dari nama file, misal "model-UD-Q4_K_XL.gguf" -> "UD-Q4_K_XL"
QUANT_RE = re.compile(r"((?:UD-)?(?:IQ|Q)\d+(?:_[A-Z0-9]+)*|BF16|F16|F32)$", re.I)
# Model split ("-00001-of-00003") butuh digabung dulu, jadi dilewati
SPLIT_RE = re.compile(r"-\d{5}-of-\d{5}", re.I)
# Saran awal di dropdown repo: semua model di CATALOG, label = (judul \u2014 fungsi), nilai = repo HF
SARAN = [(f"{c[0]} \u2014 {c[2]}", c[1]) for c in CATALOG.values()]


def hf_json(path, **params):
    r = requests.get(f"{HF}{path}", params=params, headers=HF_HEADERS, timeout=20)
    r.raise_for_status()
    return r.json()


def resolve_repo(picked, manual):
    # Input manual menang atas dropdown. Boleh isi URL HF penuh, hasilnya dinormalisasi jadi "user/repo"
    repo = (manual or "").strip() or (picked or "").strip()
    repo = re.sub(r"^(?:https?://)?(?:www\.)?(?:huggingface\.co|hf\.co)/", "", repo).strip("/")
    repo = "/".join(repo.split("/")[:2])
    return repo if re.fullmatch(r"[\w.-]+/[\w.-]+", repo) else ""


def fit_label(quant, size):
    # Estimasi kasar dari UKURAN FILE vs VRAM, bukan jaminan (konteks panjang butuh VRAM tambahan)
    gib = size / 2**30
    usable = VRAM_GIB - OVERHEAD_GIB
    if gib <= usable:
        label = "\u2705 muat di GPU"
    elif gib <= usable + OFFLOAD_EXTRA_GIB:
        label = "\u26a0\ufe0f sebagian di CPU (lambat)"
    else:
        return "\u274c kegedean"
    if quant.upper() == "BF16":
        label = "\u26a0\ufe0f BF16 lambat di T4 (nggak native)"
    return label


def installed():
    # Nama model yang udah ke-pull di Ollama; list kosong kalau server nggak jawab
    try:
        return sorted(m["name"] for m in requests.get(f"{OLLAMA}/api/tags", timeout=5).json()["models"])
    except Exception:
        return []


def text_of(c):
    # Gradio kadang ngirim isi pesan sebagai list/dict (multimodal); ratakan jadi teks biasa
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "".join(p.get("text", "") for p in c if isinstance(p, dict))
    return str(c)


def find_repos(author, query, sort):
    # Cari repo GGUF di HF (maks 100, urut sesuai pilihan)
    params = {"filter": "gguf", "sort": sort, "direction": -1, "limit": 100}
    if (author or "").strip():
        params["author"] = author.strip()
    if (query or "").strip():
        params["search"] = query.strip()
    try:
        repos = [m["id"] for m in hf_json("/api/models", **params)]
    except Exception as e:
        return gr.Dropdown(choices=[]), f"Gagal ambil daftar repo dari HF: {e}"
    return (gr.Dropdown(choices=repos, value=repos[0] if repos else None),
            f"{len(repos)} repo GGUF ditemukan (urut {sort}).")


def load_quants(picked, manual):
    # Daftar quant di satu repo + ukuran + label kecocokan GPU
    repo = resolve_repo(picked, manual)
    if not repo:
        return gr.Dropdown(choices=[]), "Repo nggak valid. Format: user/repo"
    try:
        tree = hf_json(f"/api/models/{repo}/tree/main")
    except requests.HTTPError as e:
        code = e.response.status_code
        hint = {401: "repo private/gated", 404: "repo nggak ada",
                429: "kena rate limit HF, isi HF_TOKEN di SECRETS"}.get(code, "")
        return gr.Dropdown(choices=[]), f"HF error {code} {hint}".strip()
    except Exception as e:
        return gr.Dropdown(choices=[]), f"Gagal: {e}"

    items = []
    for f in tree:
        path = f.get("path", "")
        if f.get("type") != "file" or not path.lower().endswith(".gguf"):
            continue
        if "mmproj" in path.lower() or SPLIT_RE.search(path):   # mmproj = encoder vision, bukan model utama
            continue
        m = QUANT_RE.search(path[:-5])   # [:-5] buang ".gguf"
        if not m:
            continue
        size = (f.get("lfs") or {}).get("size") or f.get("size") or 0   # file besar: ukuran asli ada di "lfs"
        items.append((m.group(1), size))
    if not items:
        return gr.Dropdown(choices=[]), "Nggak ada file GGUF single-file dengan label quant yang dikenali."

    items.sort(key=lambda x: x[1])   # kecil -> besar
    choices = [(f"{q} \u2014 {s / 2**30:.1f} GiB \u2014 {fit_label(q, s)}", q) for q, s in items]
    # Default: Q4 terbesar yang masih \u2705. Kalau nggak ada Q4, quant \u2705 terbesar, lalu yang paling kecil
    ok = [q for q, s in items if fit_label(q, s).startswith("\u2705")]
    q4 = [q for q in ok if "Q4" in q.upper()]
    default = (q4 or ok or [items[0][0]])[-1]
    free = shutil.disk_usage("/content").free / 2**30
    return (gr.Dropdown(choices=choices, value=default),
            f"{repo}: {len(items)} quant. Disk bebas {free:.0f} GiB, VRAM {VRAM_GIB:.0f} GiB.")


def pull_model(picked, manual, quant):
    # Generator: tiap yield ngupdate status; yang terakhir ngerefresh dropdown model.
    # gr.Dropdown() kosong = "jangan ubah komponen ini" selama progress
    keep = gr.Dropdown()
    repo = resolve_repo(picked, manual)
    if not repo or not quant:
        yield "Pilih repo dan quant dulu.", keep, keep
        return
    ref = f"hf.co/{repo}:{quant}"   # format Ollama buat narik langsung dari HF
    last = 0.0
    try:
        with requests.post(f"{OLLAMA}/api/pull", json={"model": ref, "name": ref, "stream": True},
                           stream=True, timeout=(10, None)) as r:   # tanpa read-timeout: download bisa lama
            if r.status_code != 200:
                yield f"Error {r.status_code}: {r.text[:300]}", keep, keep
                return
            for line in r.iter_lines():
                if not line:
                    continue
                d = json.loads(line)
                if "error" in d:
                    yield f"Gagal: {d['error']}", keep, keep
                    return
                msg = d.get("status", "")
                if d.get("total"):
                    done = d.get("completed", 0)
                    msg += f" {done / d['total'] * 100:.0f}% ({done / 2**30:.1f}/{d['total'] / 2**30:.1f} GiB)"
                if time.time() - last > 1:   # batasi update UI maksimal 1x per detik
                    last = time.time()
                    yield f"{ref}\n{msg}", keep, keep
    except requests.RequestException as e:
        yield f"Koneksi ke Ollama putus: {e}", keep, keep
        return
    names = installed()
    # Cocokin case-insensitive: Ollama bisa nyimpen nama dengan huruf besar/kecil berbeda
    sel = next((n for n in names if n.lower() == ref.lower()), names[0] if names else None)
    yield f"\u2705 Selesai: {ref}", gr.Dropdown(choices=names, value=sel), gr.Dropdown(choices=names)


def delete_model(name):
    # Hapus model dari disk, lalu refresh dropdown di tab Chat dan tab Model
    if not name:
        return "Pilih model yang mau dihapus.", gr.Dropdown(), gr.Dropdown()
    r = requests.delete(f"{OLLAMA}/api/delete", json={"model": name, "name": name}, timeout=30)
    names = installed()
    msg = f"\U0001f5d1\ufe0f {name} dihapus." if r.ok else f"Gagal ({r.status_code}): {r.text[:200]}"
    return (msg, gr.Dropdown(choices=names, value=names[0] if names else None),
            gr.Dropdown(choices=names, value=None))


def chat(message, history, model, system, use_params, temperature, top_p, top_k,
         max_tokens, repeat_penalty, seed, num_ctx):
    # Urutan argumen = urutan additional_inputs di ChatInterface (jangan ditukar)
    if not model:
        yield "Belum ada model. Buka tab **Model**, pilih repo + quant, lalu Pull."
        return
    # Susun riwayat ke format messages Ollama (support format dict baru dan tuple lama)
    convo = []
    for h in history:
        if isinstance(h, dict):
            convo.append({"role": h["role"], "content": text_of(h["content"])})
        else:  # format tuple lama
            u, a = h
            convo.append({"role": "user", "content": text_of(u)})
            if a:
                convo.append({"role": "assistant", "content": text_of(a)})
    convo.append({"role": "user", "content": text_of(message)})

    # num_ctx SELALU dikirim biar nggak jatuh ke default 4096. Parameter sampling cuma kalau di-override
    options = {"num_ctx": int(num_ctx)}
    if use_params:   # kalau dimatiin, pakai default bawaan model
        options.update({"temperature": float(temperature), "top_p": float(top_p), "top_k": int(top_k),
                        "repeat_penalty": float(repeat_penalty), "num_predict": int(max_tokens)})
        if seed is not None and int(seed) >= 0:   # -1 = acak, jadi seed nggak dikirim
            options["seed"] = int(seed)
    msgs = ([{"role": "system", "content": system}] if (system or "").strip() else []) + convo
    payload = {"model": model, "messages": msgs, "stream": True, "options": options}

    out, thinking_shown = "", False
    try:
        with requests.post(f"{OLLAMA}/api/chat", json=payload, stream=True, timeout=(10, 600)) as r:
            if r.status_code != 200:
                yield f"Error {r.status_code}: {r.text[:300]}"
                return
            for line in r.iter_lines():
                if not line:
                    continue
                d = json.loads(line)
                if "error" in d:
                    yield f"Error: {d['error']}"
                    return
                m = d.get("message", {})
                # Model thinking ngirim token "thinking" dulu; tampilin indikator sampai jawaban mulai
                if m.get("thinking") and not out and not thinking_shown:
                    thinking_shown = True
                    yield "\U0001f4ad _berpikir..._"
                if m.get("content"):
                    out += m["content"]
                    yield out   # yield teks kumulatif, bukan potongan
    except requests.RequestException as e:
        yield f"Gagal konek ke Ollama: {e}"


names0 = installed()   # snapshot awal; dropdown di-refresh lewat pull_model / delete_model
with gr.Blocks(title="Ollama Google Colab") as demo:
    gr.Markdown(f"### Ollama di {GPU_NAME} ({VRAM_GIB:.0f} GiB VRAM)")

    with gr.Tab("Chat"):
        # render=False: komponen dibuat di sini tapi ditaruh ChatInterface di accordion "Model & parameter"
        model_dd = gr.Dropdown(choices=names0, value=names0[0] if names0 else None,
                               label="Model terpasang", render=False)
        system_tb = gr.Textbox(label="System prompt (opsional)", lines=2, render=False)
        use_params = gr.Checkbox(False, render=False,
                                 label="Override parameter (matikan = pakai default bawaan model)")
        # Nilai awal slider = rekomendasi Gemma; baru kepakai kalau checkbox override dicentang
        temperature = gr.Slider(0.0, 2.0, value=1.0, step=0.05, render=False, label="Temperature")
        top_p = gr.Slider(0.0, 1.0, value=0.95, step=0.05, render=False, label="Top-p")
        top_k = gr.Slider(1, 200, value=64, step=1, render=False, label="Top-k")
        max_tokens = gr.Slider(128, 32768, value=8192, step=128, render=False, label="Max token jawaban")
        repeat_penalty = gr.Slider(1.0, 2.0, value=1.0, step=0.05, render=False,
                                   label="Repeat penalty (1.0 = off)")
        seed = gr.Number(-1, precision=0, render=False, label="Seed (-1 = acak)")
        ctx = gr.Slider(1024, 32768, value=CTX_DEFAULT, step=1024, render=False,
                        label="Context (num_ctx), makin besar makin makan VRAM")
        chatbot = gr.Chatbot(height=520, render=False)
        gr.ChatInterface(
            chat,
            chatbot=chatbot,
            additional_inputs=[model_dd, system_tb, use_params, temperature, top_p, top_k,
                               max_tokens, repeat_penalty, seed, ctx],   # urutan harus sama dengan argumen chat()
            additional_inputs_accordion=gr.Accordion("Model & parameter", open=False, render=False),
        )
        gr.ClearButton([chatbot], value="\U0001f5d1\ufe0f Hapus obrolan")   # kosongin tampilan chat

    with gr.Tab("Model"):
        with gr.Row():
            author = gr.Textbox(DEFAULT_AUTHOR, label="Author/org HF (kosongin = semua)")
            query = gr.Textbox(label="Cari (mis. gemma, qwen, llama)")
            sort = gr.Dropdown(["downloads", "lastModified", "likes"], value="downloads", label="Urutkan")
        find_btn = gr.Button("Cari repo GGUF lain (realtime dari HF)")
        # Awalnya berisi 10 model saran dari CATALOG (default = model PILIH); hasil pencarian menggantinya
        repo_dd = gr.Dropdown(label="Repo (saran awal, atau hasil pencarian)", choices=SARAN, value=repo)
        manual = gr.Textbox(label="Repo manual (opsional, menimpa pilihan di atas)",
                            placeholder="bartowski/Qwen2.5-7B-Instruct-GGUF")
        quant_btn = gr.Button("Lihat quant")
        quant_dd = gr.Dropdown(label="Quant (ukuran + kecocokan di GPU)", choices=[])
        pull_btn = gr.Button("Pull model", variant="primary")
        status = gr.Textbox(label="Status", lines=5, interactive=False)
        with gr.Accordion("Hapus model (bebasin disk)", open=False):
            del_dd = gr.Dropdown(choices=names0, label="Model terpasang")
            del_btn = gr.Button("Hapus")

    # Sambungan tombol -> fungsi (inputs, outputs)
    find_btn.click(find_repos, [author, query, sort], [repo_dd, status])
    quant_btn.click(load_quants, [repo_dd, manual], [quant_dd, status])
    pull_btn.click(pull_model, [repo_dd, manual, quant_dd], [status, model_dd, del_dd])
    del_btn.click(delete_model, [del_dd], [status, model_dd, del_dd])

# share=True: bikin link publik gradio.live, dilindungi auth. prevent_thread_lock=True: script lanjut selesai,
# UI tetap hidup selama kernel Colab hidup. quiet=True: URL dicetak manual di bawah biar output ramping.
# stdout ditangkap supaya baris "* Running on public URL" dari Gradio nggak dobel sama baris UI di bawah.
with contextlib.redirect_stdout(io.StringIO()):
    demo.queue().launch(server_name="127.0.0.1", server_port=PORT, prevent_thread_lock=True,
                        share=True, auth=(UI_USER, SECRETS["UI_PASSWORD"]), inline=False, quiet=True)
share_url = getattr(demo, "share_url", None)
if share_url:
    show("OK", "UI", share_url)
else:
    show("WARN", "UI", "link share gagal terbentuk, cek koneksi lalu run ulang")

print("READY")

# Cara kerja: cell ini sengaja nggak selesai (loop sleep), jadi kernel berstatus busy.
# Taruh PALING AKHIR. Berhenti: klik Stop, atau otomatis setelah MAKS_JAM.
# Batasan: nggak ngejamin runtime nggak diputus (batas umur VM tetap berlaku).
import time, datetime

MAKS_JAM = 42         # auto-stop biar nggak nyala selamanya dan makan kuota GPU
INTERVAL_MENIT = 10   # jeda antar heartbeat

mulai = time.time()
print("Keep-alive jalan. Klik Stop buat berhenti.")
try:
    while time.time() - mulai < MAKS_JAM * 3600:
        print(f"Heartbeat {datetime.datetime.now():%H:%M:%S}: runtime aktif")
        time.sleep(INTERVAL_MENIT * 60)
    print("Batas MAKS_JAM tercapai, berhenti.")
except KeyboardInterrupt:
    # Klik Stop memicu ini, jadi cell berakhir dengan bersih tanpa error merah
    print("Keep-alive dihentikan.")
