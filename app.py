"""Polished Streamlit web interface for Indonesian Kredivo Review Sentiment Analysis (BiLSTM)."""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from sentiment_core import SentimentPredictor, preprocess_text

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "model"

st.set_page_config(
    page_title="Analisis Sentimen Kredivo — Deep Learning BiLSTM",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .hero-box {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 100%);
        color: #f8fafc;
        padding: 1.25rem 1.5rem;
        border-radius: 12px;
        margin-bottom: 1rem;
        border: 1px solid #334155;
    }
    .hero-title {
        font-size: 1.55rem;
        font-weight: 700;
        margin-bottom: 0.25rem;
    }
    .hero-sub {
        font-size: 0.92rem;
        color: #cbd5e1;
        margin: 0;
    }
    .result-card-pos {
        background-color: #ecfdf5;
        border: 1.5px solid #10b981;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        color: #065f46;
    }
    .result-card-neg {
        background-color: #fef2f2;
        border: 1.5px solid #ef4444;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        color: #991b1b;
    }
    .result-label {
        font-size: 1.5rem;
        font-weight: 800;
        margin: 0.15rem 0;
    }
    .info-pill {
        display: inline-block;
        background: rgba(255,255,255,0.12);
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.8rem;
        margin-right: 0.4rem;
        margin-top: 0.45rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_predictor() -> SentimentPredictor:
    return SentimentPredictor(MODEL_DIR)


@st.cache_data
def load_artifacts():
    metrics = json.loads((MODEL_DIR / "metrics.json").read_text(encoding="utf-8"))
    config = json.loads((MODEL_DIR / "config.json").read_text(encoding="utf-8"))
    vocab = json.loads((MODEL_DIR / "vocab.json").read_text(encoding="utf-8"))
    labeled_df = pd.read_csv(DATA_DIR / "dataset_kredivo_labeled.csv")
    test_preds = pd.read_csv(MODEL_DIR / "test_predictions.csv")
    return metrics, config, vocab, labeled_df, test_preds


predictor = load_predictor()
metrics, config, vocab, labeled_df, test_preds = load_artifacts()
tm = metrics["test_metrics"]
ds_info = metrics["dataset"]

# Sidebar: Ringkasan Sistem & Informasi Tugas
with st.sidebar:
    st.header("Informasi Sistem")
    st.markdown(
        "**Mata Kuliah:** Informatika Sosial  \n"
        "**Mahasiswa:** Kurniawan Candra Mahardika  \n"
        "**NIM:** `L200240210`  \n"
        "**Dataset:** Ulasan Play Store Kredivo"
    )
    st.divider()
    st.subheader("Spesifikasi Model")
    st.markdown(
        f"- **Algoritma:** `{config['architecture']}`\n"
        f"- **Best Checkpoint:** Epoch `{config['best_epoch']}`\n"
        f"- **Ukuran Kosakata:** `{config['vocab_size']:,}` token\n"
        f"- **Panjang Sekuens Maks:** `{config['max_len']}` kata\n"
        f"- **Embedding / Hidden:** `{config['embed_dim']}` / `{config['hidden_dim']}` (2 arah)\n"
        f"- **Test Accuracy:** `{tm['accuracy']*100:.2f}%`"
    )
    st.divider()
    st.subheader("Aturan Pelabelan")
    st.markdown(
        "- **Bintang 5** → `positive`\n"
        "- **Bintang 1** → `negative`\n"
        f"- Data mentah: `{ds_info['raw_shape'][0]:,}` baris\n"
        f"- Data unik bersih: `{ds_info['after_deduplication']:,}` ulasan"
    )

# Hero Banner
st.markdown(
    f"""
    <div class="hero-box">
        <div class="hero-title">Sistem Analisis Sentimen Ulasan Aplikasi Kredivo</div>
        <p class="hero-sub">
            Klasifikasi opini pengguna Play Store (Positif vs Negatif) berbasis Deep Learning PyTorch BiLSTM
        </p>
        <div>
            <span class="info-pill">Arsitektur: 2-Layer BiLSTM</span>
            <span class="info-pill">Dataset Bersih: {ds_info['after_deduplication']:,} Ulasan</span>
            <span class="info-pill">Akurasi Uji: {tm['accuracy']*100:.2f}%</span>
            <span class="info-pill">F1-Score (Macro): {tm['f1_macro']*100:.2f}%</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_pred, tab_eval, tab_data = st.tabs(
    ["1. Prediksi Sentimen", "2. Evaluasi & Confusion Matrix", "3. Dataset & Alur Preprocessing"]
)

# ==============================================================================
# TAB 1: PREDIKSI SENTIMEN LANGSUNG + BATCH
# ==============================================================================
with tab_pred:
    if "input_text" not in st.session_state:
        st.session_state["input_text"] = ""

    st.subheader("Uji Prediksi Teks Baru")
    st.write("Pilih salah satu contoh cepat di bawah atau ketik ulasan Anda sendiri dalam Bahasa Indonesia:")

    quick_examples = [
        ("Contoh Positif 1", "Aplikasi sangat membantu, proses pencairan cepat dan mudah digunakan."),
        ("Contoh Positif 2", "Mantap sekali Kredivo, limit besar dan cicilan lancar tanpa kendala."),
        ("Contoh Negatif 1", "Parah aplikasi sering error, bunga mencekik dan pencairan dipersulit!"),
        ("Uji Negasi", "Aplikasi tidak bagus, pelayanan lambat dan susah login setelah update."),
    ]
    btn_cols = st.columns(len(quick_examples))
    for col, (btn_label, sample_txt) in zip(btn_cols, quick_examples):
        if col.button(btn_label, use_container_width=True):
            st.session_state["input_text"] = sample_txt

    user_text = st.text_area(
        "Masukkan teks ulasan:",
        key="input_text",
        height=115,
        placeholder="Contoh: Aplikasinya sangat membantu untuk kebutuhan mendadak, pencairan cepat...",
    )

    col_act1, col_act2 = st.columns([1, 4])
    predict_clicked = col_act1.button("Prediksi Sentimen", type="primary", use_container_width=True)
    if col_act2.button("Bersihkan Teks"):
        st.session_state["input_text"] = ""
        st.rerun()

    if predict_clicked or (user_text.strip() and any(user_text == ex[1] for ex in quick_examples)):
        if not user_text.strip():
            st.warning("Silakan masukkan teks ulasan terlebih dahulu.")
        else:
            res = predictor.predict(user_text)
            label = str(res["label"]).upper()
            conf_pct = float(res["confidence"]) * 100.0
            pos_pct = float(res["prob_positive"]) * 100.0
            neg_pct = float(res["prob_negative"]) * 100.0

            res_col1, res_col2 = st.columns([1.2, 1.8])
            with res_col1:
                if res["label"] == "positive":
                    st.markdown(
                        f"""
                        <div class="result-card-pos">
                            <div>Hasil Prediksi Sentimen</div>
                            <div class="result-label">POSITIVE (Bintang 5)</div>
                            <div>Tingkat Keyakinan: <strong>{conf_pct:.2f}%</strong></div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f"""
                        <div class="result-card-neg">
                            <div>Hasil Prediksi Sentimen</div>
                            <div class="result-label">NEGATIVE (Bintang 1)</div>
                            <div>Tingkat Keyakinan: <strong>{conf_pct:.2f}%</strong></div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

            with res_col2:
                st.write("**Distribusi Probabilitas Keluaran Model (`Softmax`):**")
                st.write(f"Positive: **{pos_pct:.2f}%**")
                st.progress(min(max(float(res["prob_positive"]), 0.0), 1.0))
                st.write(f"Negative: **{neg_pct:.2f}%**")
                st.progress(min(max(float(res["prob_negative"]), 0.0), 1.0))

            clean_str = str(res["clean_text"])
            tokens = clean_str.split() if clean_str else []
            known_tokens = [t for t in tokens if t in vocab]
            unknown_tokens = [t for t in tokens if t not in vocab]

            with st.expander("Detail Proses Preprocessing & Tokenisasi BiLSTM", expanded=True):
                st.markdown(
                    f"- **Teks Asli:** `{res['raw_text']}`\n"
                    f"- **Hasil Preprocessing (`clean_text`):** `{clean_str or '(kosong)'}`\n"
                    f"- **Token Dikenali Vocabulary (`{len(known_tokens)}/{len(tokens)}`):** "
                    f"`{', '.join(known_tokens) if known_tokens else '-'}`\n"
                    f"- **Token di Luar Vocabulary (`<UNK>`):** "
                    f"`{', '.join(unknown_tokens) if unknown_tokens else 'Tidak ada'}`"
                )

    st.divider()
    with st.expander("Uji Banyak Kalimat Sekaligus (Batch Prediction)"):
        batch_default = (
            "Aplikasi cepat cair dan sangat membantu!\n"
            "Kecewa sekali limit tiba-tiba hilang dan cs lambat.\n"
            "Bunga terlalu tinggi dan aplikasi sering error."
        )
        batch_text = st.text_area(
            "Masukkan beberapa ulasan (1 baris = 1 ulasan):",
            value=batch_default,
            height=110,
        )
        if st.button("Proses Prediksi Batch"):
            lines = [ln.strip() for ln in batch_text.splitlines() if ln.strip()]
            if not lines:
                st.warning("Minimal masukkan 1 baris teks.")
            else:
                batch_rows = []
                for ln in lines:
                    p = predictor.predict(ln)
                    batch_rows.append(
                        {
                            "Teks Ulasan": p["raw_text"],
                            "Teks Bersih": p["clean_text"],
                            "Prediksi": str(p["label"]).upper(),
                            "Confidence": f"{float(p['confidence'])*100:.2f}%",
                            "P(Positive)": f"{float(p['prob_positive'])*100:.2f}%",
                            "P(Negative)": f"{float(p['prob_negative'])*100:.2f}%",
                        }
                    )
                st.dataframe(pd.DataFrame(batch_rows), use_container_width=True)

# ==============================================================================
# TAB 2: EVALUASI MODEL & CONFUSION MATRIX
# ==============================================================================
with tab_eval:
    st.subheader("Metrik Evaluasi Model pada Data Uji (Held-Out Test Set)")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", f"{tm['accuracy']*100:.2f}%", help="Total prediksi benar dibagi seluruh data uji (200/224)")
    c2.metric("Precision (Macro)", f"{tm['precision_macro']*100:.2f}%", help="Rata-rata ketepatan prediksi kelas Positive & Negative")
    c3.metric("Recall (Macro)", f"{tm['recall_macro']*100:.2f}%", help="Rata-rata kemampuan menangkap data aktual tiap kelas")
    c4.metric("F1-Score (Macro)", f"{tm['f1_macro']*100:.2f}%", help="Rata-rata harmonik Precision dan Recall")

    st.markdown("#### Rincian Performa per Sentimen")
    per_class_df = pd.DataFrame(
        [
            {
                "Kelas Sentimen": "Negative (Rating 1)",
                "Jumlah Data Uji": 141,
                "Precision": f"{tm['precision_negative']*100:.2f}%",
                "Recall": f"{tm['recall_negative']*100:.2f}%",
                "F1-Score": f"{tm['f1_negative']*100:.2f}%",
            },
            {
                "Kelas Sentimen": "Positive (Rating 5)",
                "Jumlah Data Uji": 83,
                "Precision": f"{tm['precision_positive']*100:.2f}%",
                "Recall": f"{tm['recall_positive']*100:.2f}%",
                "F1-Score": f"{tm['f1_positive']*100:.2f}%",
            },
        ]
    )
    st.dataframe(per_class_df, use_container_width=True, hide_index=True)

    col_cm, col_curve = st.columns([1, 1.35])
    with col_cm:
        st.image(str(MODEL_DIR / "confusion_matrix.png"), caption="Confusion Matrix Test Set (224 Ulasan)")
        cm = tm["confusion_matrix"]
        st.info(
            f"**Pembacaan Confusion Matrix:**\n"
            f"- True Negative (Negatif benar): **{cm[0][0]}**\n"
            f"- False Positive (Negatif salah ditebak Positif): **{cm[0][1]}**\n"
            f"- False Negative (Positif salah ditebak Negatif): **{cm[1][0]}**\n"
            f"- True Positive (Positif benar): **{cm[1][1]}**"
        )
    with col_curve:
        st.image(str(MODEL_DIR / "training_curve.png"), caption="Kurva Loss & Accuracy Selama 18 Epoch")
        st.info(
            f"**Best Checkpoint di Epoch {config['best_epoch']}:** "
            f"Bobot model disimpan pada `val_loss` terendah untuk mencegah *overfitting* saat memprediksi kalimat baru."
        )

    st.subheader("Bukti Uji Prediksi Kalimat Baru (6/6 Sesuai Ekspektasi)")
    sample_df = pd.DataFrame(metrics["sample_predictions"])[
        ["raw_text", "clean_text", "expected", "label", "confidence", "prob_positive", "prob_negative"]
    ].copy()
    sample_df["confidence"] = (sample_df["confidence"] * 100).map(lambda x: f"{x:.2f}%")
    sample_df["prob_positive"] = (sample_df["prob_positive"] * 100).map(lambda x: f"{x:.2f}%")
    sample_df["prob_negative"] = (sample_df["prob_negative"] * 100).map(lambda x: f"{x:.2f}%")
    sample_df.columns = [
        "Teks Input",
        "Hasil Cleaning",
        "Ekspektasi",
        "Prediksi",
        "Confidence",
        "P(Positive)",
        "P(Negative)",
    ]
    st.dataframe(sample_df, use_container_width=True, hide_index=True)

    with st.expander("Lihat Classification Report Teknis Lengkap"):
        st.code(metrics["classification_report"], language="text")

# ==============================================================================
# TAB 3: DATASET & ALUR PREPROCESSING
# ==============================================================================
with tab_data:
    st.subheader("Tahapan Pengolahan Dataset & Arsitektur Deep Learning")

    p1, p2, p3, p4 = st.columns(4)
    p1.metric("1. Data Mentah", f"{ds_info['raw_shape'][0]:,}", "1.000 ★5 & 1.000 ★1")
    p2.metric("2. Bersih & Unik", f"{ds_info['after_deduplication']:,}", "Hapus kosong & duplikat")
    p3.metric("3. Split Latih / Val", f"{ds_info['split']['train']:,} / {ds_info['split']['val']}", "75% / 10% terstratifikasi")
    p4.metric("4. Split Uji", f"{ds_info['split']['test']}", "15% terstratifikasi")

    col_d1, col_d2 = st.columns([1.45, 1])
    with col_d1:
        st.markdown(
            "**Langkah Preprocessing yang Diterapkan:**\n"
            "1. **Pelabelan:** Rating bintang `5` $\\rightarrow$ `positive`, rating bintang `1` $\\rightarrow$ `negative`.\n"
            "2. **Cleaning:** Konversi huruf kecil (*case folding*), hapus URL, mention/hashtag, angka, emoji, dan tanda baca.\n"
            "3. **Normalisasi Bahasa Gaul:** Mengubah singkatan umum (`gk/gak/tdk` $\\rightarrow$ `tidak`, `bgt` $\\rightarrow$ `banget`, `cepet` $\\rightarrow$ `cepat`, dll.) dan pengulangan huruf (`bagusss` $\\rightarrow$ `bagus`).\n"
            "4. **Stopword Selektif:** Menghapus kata penghubung netral sambil **mempertahankan kata negasi** (`tidak`, `bukan`, `jangan`, `belum`) agar arti kebalikan tidak hilang.\n"
            "5. **Deduplikasi:** Menghapus duplikat `clean_text` untuk mencegah kebocoran data latih ke data uji."
        )
        filter_lbl = st.radio("Filter tampilan dataset berlabel:", ["Semua", "positive", "negative"], horizontal=True)
        view_df = labeled_df if filter_lbl == "Semua" else labeled_df[labeled_df["label"] == filter_lbl]
        st.dataframe(
            view_df[["rating", "label", "komentar", "clean_text"]].head(40),
            use_container_width=True,
            hide_index=True,
        )
    with col_d2:
        st.image(str(MODEL_DIR / "class_distribution.png"), caption="Distribusi Kelas Dataset Bersih")

    st.subheader("Penelusuran Hasil Prediksi pada 224 Data Uji")
    filter_err = st.radio("Filter hasil prediksi test set:", ["Semua", "Benar Saja", "Salah Prediksi Saja"], horizontal=True)
    if filter_err == "Benar Saja":
        tp_view = test_preds[test_preds["benar"] == True]
    elif filter_err == "Salah Prediksi Saja":
        tp_view = test_preds[test_preds["benar"] == False]
    else:
        tp_view = test_preds
    st.dataframe(tp_view, use_container_width=True, hide_index=True)
