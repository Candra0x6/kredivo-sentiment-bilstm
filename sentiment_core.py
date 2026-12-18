"""Shared preprocessing, vocabulary encoding, and BiLSTM model for Indonesian sentiment analysis."""

import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn

# Negation and sentiment-bearing words must NOT be removed as stopwords.
NEGATION_WORDS = {"tidak", "bukan", "jangan", "belum", "kurang", "tanpa", "gagal", "susah"}

STOPWORDS_ID = {
    "yang", "dan", "di", "ke", "dari", "ini", "itu", "untuk", "dengan", "pada",
    "atau", "juga", "saya", "aku", "kamu", "anda", "kita", "mereka", "nya",
    "ya", "yah", "si", "sih", "nih", "deh", "dong", "kok", "lah", "kah",
    "pun", "adalah", "ialah", "merupakan", "sebagai", "tersebut", "dalam",
    "oleh", "akan", "sudah", "telah", "sedang", "masih", "agar", "supaya",
    "karena", "sebab", "kalau", "jika", "bila", "saat", "ketika", "waktu",
    "lagi", "saja", "aja", "doang", "cuma", "hanya", "memang", "emang",
    "banget", "sangat", "sekali", "lebih", "paling", "bisa", "dapat",
    "mau", "ingin", "buat", "bikin", "pakai", "pake", "ada", "jadi",
    "sama", "lain", "semua", "setiap", "tiap", "para", "antara", "serta",
    "hal", "apa", "siapa", "mana", "kapan", "kenapa", "mengapa", "gimana",
    "bagaimana", "tolong", "mohon", "min", "admin", "kak", "gan", "bro",
    "mas", "mbak", "pak", "bu", "om",
} - NEGATION_WORDS

SLANG_MAP = {
    "gk": "tidak", "ga": "tidak", "gak": "tidak", "nggak": "tidak", "ngga": "tidak",
    "enggak": "tidak", "tdk": "tidak", "tak": "tidak", "kagak": "tidak", "kgk": "tidak",
    "bkn": "bukan", "blm": "belum", "blum": "belum", "jgn": "jangan", "krg": "kurang",
    "yg": "yang", "dgn": "dengan", "dg": "dengan", "utk": "untuk", "u": "untuk",
    "dr": "dari", "dlm": "dalam", "pd": "pada", "krn": "karena", "karna": "karena",
    "soalnya": "karena", "tp": "tapi", "tpi": "tapi", "tetapi": "tapi", "pdhl": "padahal",
    "sdh": "sudah", "udh": "sudah", "uda": "sudah", "udah": "sudah", "dh": "sudah",
    "klo": "kalau", "kl": "kalau", "klw": "kalau", "kalo": "kalau",
    "sy": "saya", "gw": "saya", "gue": "saya", "gua": "saya", "aq": "saya", "ak": "saya",
    "km": "kamu", "loe": "kamu", "lu": "kamu", "dy": "dia",
    "jg": "juga", "jga": "juga", "sm": "sama", "sma": "sama",
    "lg": "lagi", "lgi": "lagi", "aj": "saja", "ajah": "saja",
    "bgt": "banget", "bngt": "banget", "bgtt": "banget", "sgt": "sangat",
    "skali": "sekali", "bener": "benar", "bnr": "benar", "beneran": "benar",
    "bgus": "bagus", "bgs": "bagus", "mntp": "mantap", "mantab": "mantap",
    "mantul": "mantap", "keren": "bagus", "ok": "oke", "okay": "oke", "sip": "bagus",
    "good": "bagus", "nice": "bagus", "best": "terbaik", "great": "bagus",
    "helpful": "membantu", "recomended": "rekomendasi", "recommended": "rekomendasi",
    "mksh": "terima kasih", "makasih": "terima kasih", "makasi": "terima kasih",
    "trmksh": "terima kasih", "thx": "terima kasih", "thanks": "terima kasih",
    "tq": "terima kasih", "trimakasih": "terima kasih",
    "apk": "aplikasi", "app": "aplikasi", "apps": "aplikasi", "aplikasinya": "aplikasi",
    "lemot": "lambat", "lelet": "lambat", "loding": "loading", "loadingnya": "loading",
    "eror": "error", "err": "error", "bug": "error", "force": "keluar",
    "jlk": "jelek", "buruk": "jelek", "ampas": "jelek", "sampah": "jelek",
    "parah": "buruk", "payah": "buruk", "kecewa": "kecewa", "nyesel": "menyesal",
    "kapok": "menyesal", "rugi": "rugi", "penipu": "tipu", "nipu": "tipu",
    "scam": "tipu", "ilegal": "ilegal", "mencekik": "berat", "mahal": "mahal",
    "cepet": "cepat", "cpt": "cepat", "cair": "cair", "pencairan": "cair",
    "acc": "setuju", "diacc": "setuju", "ditolak": "tolak", "tolak": "tolak",
    "susah": "sulit", "ssh": "sulit", "ribet": "rumit", "mbulet": "rumit",
    "gampang": "mudah", "mdh": "mudah", "simpel": "mudah", "simple": "mudah",
    "mbantu": "membantu", "mmbantu": "membantu", "bermanfaat": "manfaat",
    "cs": "layanan", "pelayanan": "layanan", "respon": "respons",
    "knp": "kenapa", "np": "kenapa", "gmn": "bagaimana", "gmna": "bagaimana",
    "bisa": "bisa", "bs": "bisa", "bsa": "bisa", "malah": "malah",
    "dtg": "datang", "tlp": "telepon", "telp": "telepon", "wa": "whatsapp",
    "dc": "penagih", "debt": "penagih", "collector": "penagih",
    "tagih": "tagihan", "nagih": "tagihan", "jt": "juta", "rb": "ribu",
    "bln": "bulan", "thn": "tahun", "hr": "hari", "jam": "jam",
    "limit": "limit", "limitnya": "limit", "bunga": "bunga", "bunganya": "bunga",
    "cicilan": "cicilan", "tenor": "tenor", "denda": "denda", "blokir": "blokir",
    "diblokir": "blokir", "keblokir": "blokir", "verifikasi": "verifikasi",
    "login": "masuk", "log": "masuk", "daftar": "daftar", "update": "pembaruan",
}

LABEL_TO_ID = {"negative": 0, "positive": 1}
ID_TO_LABEL = {0: "negative", 1: "positive"}


def normalize_repeated_chars(token: str) -> str:
    """Reduce exaggerated character repetitions (e.g. 'bagusss' -> 'bagus')."""
    return re.sub(r"(.)\1{2,}", r"\1", token)


def preprocess_text(text: str) -> str:
    """Clean, normalize slang, and remove neutral stopwords while keeping negations."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[@#]\w+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    tokens: List[str] = []
    for raw_tok in text.split():
        tok = normalize_repeated_chars(raw_tok)
        mapped = SLANG_MAP.get(tok, tok)
        for sub_tok in mapped.split():
            if len(sub_tok) >= 2 and sub_tok not in STOPWORDS_ID:
                tokens.append(sub_tok)
    return " ".join(tokens)


def build_vocab(texts: List[str], min_freq: int = 2, max_vocab: int = 6000) -> Dict[str, int]:
    """Build word-to-index vocabulary with <PAD>=0 and <UNK>=1."""
    counts: Dict[str, int] = {}
    for t in texts:
        for tok in t.split():
            counts[tok] = counts.get(tok, 0) + 1
    sorted_words = sorted(
        [(w, c) for w, c in counts.items() if c >= min_freq],
        key=lambda x: (-x[1], x[0]),
    )[: max_vocab - 2]
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for idx, (word, _) in enumerate(sorted_words, start=2):
        vocab[word] = idx
    return vocab


def encode_text(clean_text: str, vocab: Dict[str, int], max_len: int = 64) -> List[int]:
    """Convert cleaned text to fixed-length token ID sequence."""
    ids = [vocab.get(tok, 1) for tok in clean_text.split()[:max_len]]
    if len(ids) < max_len:
        ids.extend([0] * (max_len - len(ids)))
    return ids


class BiLSTMClassifier(nn.Module):
    """Bidirectional LSTM sentiment classifier with masked mean+max pooling."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 96,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.35,
        num_classes: int = 2,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.embed_drop = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        feat_dim = hidden_dim * 4  # mean + max pooling over bidirectional hidden states
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feat_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mask = (x != 0).unsqueeze(-1).float()  # (B, L, 1)
        emb = self.embed_drop(self.embedding(x))
        out, _ = self.lstm(emb)  # (B, L, 2*H)

        # Masked mean pooling
        lengths = mask.sum(dim=1).clamp(min=1.0)
        mean_pool = (out * mask).sum(dim=1) / lengths

        # Masked max pooling
        out_masked = out.masked_fill(mask == 0, -1e9)
        max_pool = out_masked.max(dim=1).values
        # Guard against all-padding input
        all_pad = (mask.sum(dim=1) == 0).expand_as(max_pool)
        max_pool = torch.where(all_pad, torch.zeros_like(max_pool), max_pool)

        features = torch.cat([mean_pool, max_pool], dim=1)
        return self.classifier(features)


class SentimentPredictor:
    """Inference wrapper loading saved BiLSTM weights, vocabulary, and config."""

    def __init__(self, model_dir: Path):
        self.model_dir = Path(model_dir)
        self.config = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        self.vocab = json.loads((self.model_dir / "vocab.json").read_text(encoding="utf-8"))
        self.model = BiLSTMClassifier(
            vocab_size=len(self.vocab),
            embed_dim=self.config["embed_dim"],
            hidden_dim=self.config["hidden_dim"],
            num_layers=self.config["num_layers"],
            dropout=self.config["dropout"],
            num_classes=2,
        )
        state = torch.load(
            self.model_dir / "bilstm_sentiment.pt",
            map_location="cpu",
            weights_only=True,
        )
        self.model.load_state_dict(state)
        self.model.eval()

    def predict(self, text: str) -> Dict[str, object]:
        clean = preprocess_text(text)
        ids = encode_text(clean, self.vocab, max_len=self.config["max_len"])
        tensor = torch.tensor([ids], dtype=torch.long)
        with torch.no_grad():
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=-1).squeeze(0).tolist()
        neg_prob, pos_prob = float(probs[0]), float(probs[1])
        pred_id = 1 if pos_prob >= neg_prob else 0
        pred_label = ID_TO_LABEL[pred_id]
        confidence = max(neg_prob, pos_prob)
        return {
            "raw_text": text,
            "clean_text": clean,
            "label": pred_label,
            "confidence": confidence,
            "prob_negative": neg_prob,
            "prob_positive": pos_prob,
        }
