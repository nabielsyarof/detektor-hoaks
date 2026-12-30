"""
Detektor Hoaks Bahasa Indonesia - Dashboard Streamlit v2
UAS Deep Learning - Nabiel Syarof Azzaky
Pure Deep Learning, tanpa Computer Vision.

Alur proyek (dari awal sampai dashboard):
  1. Dataset: pauwdanny/indonesian_hoax_news_dataset (~8.700 baris)
  2. Bersihkan tag bocor [SALAH]/[HOAKS], dedup, split 80/10/10, seed 42
  3. Training IndoBERT: indobenchmark/indobert-base-p1, 128 token,
     3 epoch, batch 16, LR 1e-5, weight decay 0.01, warmup 10%, fp16
  4. Pembanding BiLSTM (Sesi 8): vocab 20.000, max_len 128,
     Embedding 128, BiLSTM 128, 10 epoch, batch 64, LR 1e-3
  5. Dashboard ini: cek teks, cek batch CSV, evaluasi jujur

Model yang dipakai dashboard ini:
  - Default: model HF theonegareth/IndoHoaxDetector (sudah jadi, ~500 MB)
  - Kalau kamu sudah training sendiri dan folder indobert-hoaks-uas/
    ada di sebelah app.py ini, pilih "Model hasil training saya"
    di sidebar. Kalau folder itu tidak ada, pilihan itu tidak muncul.

Jalankan di laptop:
  pip install -r requirements.txt
  streamlit run app.py

Jalankan di Colab (lihat notebook 00_proyek_hoax_dari_awal_sampai_dashboard.ipynb):
  Cell install, lalu cell yang menulis app.py ini, lalu:
    !streamlit run app.py --server.port 8501 &
    serve_kernel_port_as_iframe(8501, height=800)
"""

import os
import re

import streamlit as st

MODEL_HF = "theonegareth/IndoHoaxDetector"
MODEL_LOKAL = "indobert-hoaks-uas"

KATA_MENCURIGAKAN = [
    "gratis", "segera", "viral", "sebarkan", "jangan sampai",
    "bantuan langsung", "klik link", "hadiah", "menang",
    "darurat", "wajib", "terbukti", "rahasia", "bocor",
]

CONTOH = {
    "Hoaks - pesan WA bansos": (
        "SEGERA DAFTAR! Bantuan bansos Rp600 ribu cair hari ini, "
        "klik link ini dan isi data KTP kamu sebelum kuota habis. "
        "Sebarkan ke semua grup biar dapat!"
    ),
    "Faktual - berita": (
        "Badan Meteorologi, Klimatologi, dan Geofisika memprakirakan "
        "hujan ringan hingga sedang di wilayah Jakarta pada sore hari. "
        "Masyarakat diimbau tetap waspada terhadap genangan di sejumlah titik."
    ),
    "Hoaks - kesehatan": (
        "VIRAL! Minum air rebusan ini bisa sembuhkan semua penyakit "
        "dalam semalam, sudah terbukti dan disembunyikan dokter. "
        "Sebarkan sebelum dihapus!"
    ),
}


def pilih_model():
    """Pilih model: HF kalau belum training, lokal kalau sudah training."""
    if os.path.isdir(MODEL_LOKAL) and os.path.exists(os.path.join(MODEL_LOKAL, "config.json")):
        pilihan = st.sidebar.selectbox(
            "Model yang dipakai",
            ["Model HF (siap pakai)", "Model hasil training saya"],
        )
        return MODEL_LOKAL if pilihan == "Model hasil training saya" else MODEL_HF
    return MODEL_HF


@st.cache_resource(show_spinner=False)
def load_model(model_id):
    from transformers import pipeline

    import torch

    device = 0 if torch.cuda.is_available() else -1
    clf = pipeline(
        "text-classification",
        model=model_id,
        tokenizer=model_id,
        device=device,
        truncation=True,
        max_length=128,
    )
    return clf, device


def bersihkan_teks(teks):
    teks = teks.strip()
    teks = re.sub(r"\s+", " ", teks)
    return teks


def kata_mencurigakan(teks):
    rendah = teks.lower()
    return [k for k in KATA_MENCURIGAKAN if k in rendah]


def label_dari_hasil(hasil, threshold=0.5):
    skor = {h["label"]: float(h["score"]) for h in hasil}
    prob_hoaks = skor.get("LABEL_1", 0.0)
    if prob_hoaks >= threshold:
        return "HOAKS", prob_hoaks
    return "FAKTA", prob_hoaks


def zona_keputusan(prob_hoaks):
    if 0.40 <= prob_hoaks <= 0.60:
        return "Perlu Verifikasi Manusia", "warning"
    if prob_hoaks > 0.60:
        return "Cenderung Hoaks", "error"
    return "Cenderung Faktual", "success"


st.set_page_config(
    page_title="Detektor Hoaks Bahasa Indonesia",
    page_icon="🔍",
    layout="wide",
)

st.title("🔍 Detektor Hoaks Bahasa Indonesia")
st.caption(
    "UAS Deep Learning | IndoBERT fine-tuned | "
    "Ini detektor gaya bahasa, bukan verifikator kebenaran. "
    "Selalu cek ke sumber resmi sebelum menyebarkan."
)

st.sidebar.header("Pengaturan")
model_id = pilih_model()
st.sidebar.write(f"Model: `{model_id}`")

if "riwayat" not in st.session_state:
    st.session_state.riwayat = []

tab_cek, tab_batch, tab_evaluasi = st.tabs(
    ["Cek Teks", "Cek Batch (CSV)", "Evaluasi & Batasan"]
)

# ---------------- Tab 1: Cek Teks ----------------
with tab_cek:
    col_kiri, col_kanan = st.columns([1.6, 1])

    with col_kiri:
        st.subheader("Tempel teks berita / pesan")
        contoh_pilih = st.selectbox(
            "Contoh cepat",
            ["-- Pilih contoh --"] + list(CONTOH.keys()),
        )
        teks_default = CONTOH.get(contoh_pilih, "")
        teks = st.text_area(
            "Teks",
            value=teks_default,
            height=180,
            placeholder="Contoh: Beredar pesan bantuan Rp600 ribu, klik link ini...",
            label_visibility="collapsed",
        )
        threshold = st.slider(
            "Threshold hoaks (naikkan kalau mau lebih hati-hati menuduh hoaks)",
            0.30,
            0.80,
            0.50,
            0.05,
        )
        tombol = st.button("🔍 Cek Sekarang", type="primary", use_container_width=True)

    with col_kanan:
        st.subheader("Hasil")
        if tombol:
            teks_bersih = bersihkan_teks(teks)
            if len(teks_bersih) < 10:
                st.warning("Teks terlalu pendek. Minimal 10 karakter.")
            else:
                with st.spinner("Model IndoBERT sedang menganalisis..."):
                    try:
                        clf, device = load_model(model_id)
                        hasil = clf(teks_bersih)
                        label, prob_hoaks = label_dari_hasil(hasil, threshold)
                        zona, _ = zona_keputusan(prob_hoaks)
                    except Exception as e:  # noqa: BLE001
                        st.error(
                            "Model belum bisa dimuat. Cek koneksi internet "
                            "atau coba lagi. Detail: " + str(e)
                        )
                        label, prob_hoaks, zona = None, None, None

                if label is not None:
                    if zona == "Perlu Verifikasi Manusia":
                        st.warning(f"⚠️ **{zona}** — skor hoaks {prob_hoaks:.0%}")
                    elif label == "HOAKS":
                        st.error(f"🚨 **{label}** — skor hoaks {prob_hoaks:.0%}")
                    else:
                        st.success(f"✅ **{label}** — skor hoaks {prob_hoaks:.0%}")

                    st.progress(prob_hoaks, text=f"Skor hoaks: {prob_hoaks:.1%}")
                    st.write(f"Skor faktual: {1 - prob_hoaks:.1%}")
                    st.write(f"Perangkat: {'GPU' if device == 0 else 'CPU'}")

                    jumlah_kata = len(teks_bersih.split())
                    if jumlah_kata < 20:
                        st.warning(
                            "Teks sangat pendek. Di dataset latih, hoaks "
                            "rata-rata 43 token dan faktual 137 token, jadi "
                            "model cenderung curiga ke teks pendek. "
                            "Jangan jadikan ini satu-satunya patokan."
                        )

                    ketemu = kata_mencurigakan(teks_bersih)
                    if ketemu:
                        st.write("Kata pemicu yang ditemukan: " + ", ".join(ketemu))

                    st.session_state.riwayat.insert(
                        0,
                        {
                            "Teks": teks_bersih[:120],
                            "Hasil": label,
                            "Skor Hoaks": round(prob_hoaks, 3),
                            "Zona": zona,
                        },
                    )
        else:
            st.info("Tempel teks di kiri, lalu tekan Cek Sekarang.")

    if st.session_state.riwayat:
        st.subheader("Riwayat cek di sesi ini")
        st.dataframe(st.session_state.riwayat, use_container_width=True)
        if st.button("Hapus riwayat"):
            st.session_state.riwayat = []
            st.rerun()

# ---------------- Tab 2: Cek Batch ----------------
with tab_batch:
    st.subheader("Cek banyak teks sekaligus dari CSV")
    st.write("CSV harus punya kolom `text`. Contoh: satu kolom, satu baris satu teks.")
    file_csv = st.file_uploader("Upload CSV", type=["csv"])
    if file_csv is not None:
        import pandas as pd

        try:
            df = pd.read_csv(file_csv)
        except Exception as e:  # noqa: BLE001
            st.error("CSV tidak bisa dibaca. Detail: " + str(e))
            df = None
        if df is not None:
            if "text" not in df.columns:
                st.error("Kolom `text` tidak ditemukan. Kolom yang ada: " + ", ".join(df.columns))
            else:
                st.write(f"{len(df)} baris ditemukan.")
                if st.button("Jalankan cek batch", type="primary"):
                    clf, _ = load_model(model_id)
                    hasil_batch = []
                    bar = st.progress(0)
                    for i, teks_row in enumerate(df["text"].astype(str)):
                        hasil = clf(bersihkan_teks(teks_row))
                        label, prob_hoaks = label_dari_hasil(hasil, 0.5)
                        hasil_batch.append((label, round(prob_hoaks, 3)))
                        bar.progress((i + 1) / len(df))
                    df["prediksi"] = [h[0] for h in hasil_batch]
                    df["skor_hoaks"] = [h[1] for h in hasil_batch]
                    st.dataframe(df, use_container_width=True)
                    st.download_button(
                        "Download hasil CSV",
                        df.to_csv(index=False).encode("utf-8"),
                        file_name="hasil_cek_hoaks.csv",
                        mime="text/csv",
                    )

# ---------------- Tab 3: Evaluasi ----------------
with tab_evaluasi:
    st.subheader("Evaluasi jujur, bukan cuma angka bagus")
    st.write(
        "Model: `theonegareth/IndoHoaxDetector`, fine-tuned dari "
        "`indobenchmark/indobert-base-p1`, 124 juta parameter, "
        "latih 3 epoch, 128 token, data 62.934 dokumen "
        "(33.597 faktual, 29.337 hoaks) di repo asli. "
        "Training di proyek ini memakai dataset HF yang bisa dijalankan, "
        "sekitar 8.700 baris — jangan klaim 62.934 kalau training-mu "
        "pakai dataset 8.700 itu."
    )
    st.table(
        {
            "Pengujian": [
                "Test internal repo asli (12.587 dokumen)",
                "Benchmark eksternal Pratiwi et al. (600 artikel)",
                "Model klasik TF-IDF + SVM (test internal repo asli)",
            ],
            "Akurasi": ["99,75%", "45%", "97,62%"],
            "Macro-F1 / ROC-AUC": [
                "99,74% / 0,9999",
                "0,44 / 0,501",
                "97,61% / -",
            ],
        }
    )
    st.warning(
        "Pelajaran utama: skor 99% itu skor di dalam korpus yang sama. "
        "Di benchmark independen berlabel manusia, model ini hampir "
        "seperti tebak-tebakan (ROC-AUC 0,50). Label di dataset mengikuti "
        "sumber dokumen, bukan periksa fakta per dokumen, dan tidak ada "
        "postingan media sosial di data latih."
    )
    st.write("**Batasan yang harus ditulis di laporan:**")
    st.write("- Bukan verifikator kebenaran, hanya detektor gaya bahasa.")
    st.write("- Bias panjang teks: hoaks lebih pendek dari faktual.")
    st.write("- Turun drastis di penerbit / topik / waktu yang belum pernah dilihat.")
    st.write("- Butuh verifikasi manusia untuk skor di zona abu-abu 40-60%.")
    st.write("**Sumber:** repo asli IndoHoaxDetector, lisensi MIT. "
             "Bagian yang saya buat sendiri: aplikasi Streamlit ini, "
             "zona abu-abu, peringatan teks pendek, cek batch, dan evaluasi jujur.")
