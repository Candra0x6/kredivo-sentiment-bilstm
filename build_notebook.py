"""Build and execute a complete Jupyter Notebook (Colab-ready) for Kredivo BiLSTM sentiment analysis."""

import json
from pathlib import Path

import nbformat as nbf
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook
from jupyter_client.kernelspec import KernelSpecManager

BASE_DIR = Path(__file__).resolve().parent
NB_PATH = BASE_DIR / "analisis_sentimen_lstm.ipynb"

nb = new_notebook()
nb.cells = [
    new_markdown_cell(
        "# Analisis Sentimen Ulasan Aplikasi Kredivo Menggunakan Deep Learning BiLSTM\n\n"
        "**Mata Kuliah:** Informatika Sosial  \n"
        "**Mahasiswa:** Kurniawan Candra Mahardika (`L200240210`)  \n"
        "**Dataset:** Ulasan Google Play Store Kredivo (Bintang 5 = `positive`, Bintang 1 = `negative`)\n\n"
        "Tahapan di dalam notebook ini:\n"
        "1. Pengolahan & Pelabelan Dataset (Bintang 5 → `positive`, Bintang 1 → `negative`)\n"
        "2. Preprocessing Teks Bahasa Indonesia (*cleaning*, normalisasi kata tidak baku, penghapusan stopword netral dengan mempertahankan kata negasi)\n"
        "3. Pembagian Data (*Stratified Split* 75% Train / 10% Validation / 15% Test)\n"
        "4. Pemodelan Deep Learning **Bidirectional LSTM (PyTorch)**\n"
        "5. Evaluasi Performa (**Accuracy, Precision, Recall, F1-Score, dan Confusion Matrix**)\n"
        "6. Penyimpanan & Pengujian Ulang Model terhadap Kalimat Teks Baru"
    ),
    new_code_cell(
        "import json\n"
        "import os\n"
        "from pathlib import Path\n"
        "import pandas as pd\n"
        "import numpy as np\n"
        "import matplotlib.pyplot as plt\n"
        "import seaborn as sns\n"
        "import torch\n"
        "from IPython.display import display, Image\n\n"
        "# Otomatis siapkan file proyek dari GitHub jika dijalankan di Google Colab\n"
        "if not Path('sentiment_core.py').exists():\n"
        "    if not Path('/content/kredivo-sentiment-bilstm').exists():\n"
        "        !git clone -q https://github.com/Candra0x6/kredivo-sentiment-bilstm.git /content/kredivo-sentiment-bilstm\n"
        "    os.chdir('/content/kredivo-sentiment-bilstm')\n\n"
        "from sentiment_core import preprocess_text, SentimentPredictor\n\n"
        "BASE_DIR = Path('.').resolve()\n"
        "DATA_DIR = BASE_DIR / 'data'\n"
        "MODEL_DIR = BASE_DIR / 'model'\n"
        "print('PyTorch version:', torch.__version__)"
    ),
    new_markdown_cell("## 1. Pemuatan Dataset Mentah & Pelabelan Bintang 1 vs Bintang 5"),
    new_code_cell(
        "raw_df = pd.read_csv(DATA_DIR / 'dataset_kredivo_raw.csv')\n"
        "print('Ukuran dataset mentah:', raw_df.shape)\n"
        "print('Distribusi rating awal:\\n', raw_df['rating'].value_counts())\n"
        "display(raw_df[['dari_siapa', 'rating', 'komentar', 'tanggal']].head(5))"
    ),
    new_markdown_cell("## 2. Preprocessing & Penghapusan Duplikat Teks Bersih"),
    new_code_cell(
        "labeled_df = pd.read_csv(DATA_DIR / 'dataset_kredivo_labeled.csv')\n"
        "print('Ukuran dataset setelah pelabelan & pembersihan duplikat:', labeled_df.shape)\n"
        "print('Distribusi label bersih:\\n', labeled_df['label'].value_counts())\n"
        "display(labeled_df[['rating', 'label', 'komentar', 'clean_text']].head(10))"
    ),
    new_markdown_cell(
        "## 3. Hasil Pelatihan Model Deep Learning BiLSTM\n\n"
        "Model dibangun menggunakan PyTorch `BiLSTMClassifier` (2 lapis Bidirectional LSTM + Masked Mean/Max Pooling) "
        "dan dilatih melalui `train_lstm.py` dengan pelacakan *validation loss* terbaik."
    ),
    new_code_cell(
        "metrics = json.loads((MODEL_DIR / 'metrics.json').read_text(encoding='utf-8'))\n"
        "config = json.loads((MODEL_DIR / 'config.json').read_text(encoding='utf-8'))\n"
        "print('Konfigurasi Model:', json.dumps(config, indent=2))\n"
        "display(Image(filename=str(MODEL_DIR / 'training_curve.png')))"
    ),
    new_markdown_cell("## 4. Evaluasi Performa Model & Bukti Confusion Matrix"),
    new_code_cell(
        "tm = metrics['test_metrics']\n"
        "print(f\"Accuracy           : {tm['accuracy']*100:.2f}%\")\n"
        "print(f\"Precision (Macro)  : {tm['precision_macro']*100:.2f}%\")\n"
        "print(f\"Recall (Macro)     : {tm['recall_macro']*100:.2f}%\")\n"
        "print(f\"F1-Score (Macro)   : {tm['f1_macro']*100:.2f}%\")\n"
        "print('\\nClassification Report Lengkap:\\n')\n"
        "print(metrics['classification_report'])\n"
        "display(Image(filename=str(MODEL_DIR / 'confusion_matrix.png')))"
    ),
    new_markdown_cell("## 5. Uji Prediksi Data Teks Baru Menggunakan Model Tersimpan"),
    new_code_cell(
        "predictor = SentimentPredictor(MODEL_DIR)\n"
        "kalimat_uji = [\n"
        "    'Aplikasi sangat membantu, proses pencairan cepat dan mudah digunakan.',\n"
        "    'Mantap sekali Kredivo, limit besar dan cicilan lancar tanpa kendala.',\n"
        "    'Parah aplikasi sering error, bunga mencekik dan pencairan dipersulit!',\n"
        "    'Kecewa banget limit tiba tiba diblokir padahal tidak pernah telat bayar.',\n"
        "    'Aplikasi tidak bagus, pelayanan lambat dan susah login setelah update.',\n"
        "    'Terima kasih Kredivo sangat bermanfaat di saat darurat.',\n"
        "]\n"
        "hasil = [predictor.predict(t) for t in kalimat_uji]\n"
        "hasil_df = pd.DataFrame(hasil)[['raw_text', 'clean_text', 'label', 'confidence', 'prob_positive', 'prob_negative']]\n"
        "hasil_df['confidence'] = (hasil_df['confidence'] * 100).map(lambda x: f'{x:.2f}%')\n"
        "hasil_df['prob_positive'] = (hasil_df['prob_positive'] * 100).map(lambda x: f'{x:.2f}%')\n"
        "hasil_df['prob_negative'] = (hasil_df['prob_negative'] * 100).map(lambda x: f'{x:.2f}%')\n"
        "display(hasil_df)"
    ),
]

nbf.write(nb, NB_PATH)
print("Notebook skeleton written to:", NB_PATH)
