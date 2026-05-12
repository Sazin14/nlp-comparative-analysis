


# cse440_project.py
import os
import gc
import time
import random
import string
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
# sklearn
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import accuracy_score, f1_score
# nltk + gensim
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk import word_tokenize
import gensim
import gensim.downloader as api
from gensim.models import Word2Vec
# torch
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
# classical ML models
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.ensemble import RandomForestClassifier
from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification,
    Trainer,
    TrainingArguments
)






class Cfg:
    # data
    DATA_DIR = "./data"
    OUT_DIR = "./outputs"
    # preprocessing
    EXTRA_STOPWORDS = ['question', 'best', 'answer']
    DO_LEMMA = True
    REMOVE_PUNCT = True
    # vectorization / ml
    MAX_FEATURES = 10000
    SVD_DIM = 256
    # vocab / sequences
    VOCAB_SIZE = 10000
    MAX_LEN = 50
    # training
    BATCH_SIZE = 128
    EPOCHS_MLP = 10
    EPOCHS_NN = 6
    ML_HIDDEN = 256
    DO_DISTILBERT = True
    BERT_MODEL = "distilbert-base-uncased"
    BERT_EPOCHS = 3
    BERT_BATCH_SIZE = 8
    BERT_MAX_LEN = 128
    # embedding
    GLOVE_PATH = "./glove/glove.6B.300d.txt"
    GLOVE_DIM = 300
    # toggles
    DO_BOW_TFIDF = True
    DO_LOGREG = True
    DO_NB = True
    DO_RF = True
    DO_MLP = True
    DO_EMBED_MODELS = True
    DO_GLOVE = True
    DO_SKIPGRAM = True
    RUN_ALL = True

# apply run_all
if Cfg.RUN_ALL:
    Cfg.DO_BOW_TFIDF = True
    Cfg.DO_LOGREG = True
    Cfg.DO_NB = True
    Cfg.DO_RF = True
    Cfg.DO_MLP = True
    Cfg.DO_EMBED_MODELS = True
    Cfg.DO_GLOVE = True
    Cfg.DO_SKIPGRAM = True
    Cfg.DO_DISTILBERT = True
# -------------------------
# Seeds & device
# -------------------------
SEED = 2025
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
# -------------------------
# Utilities
# -------------------------
def safe_mkdir(p):
    Path(p).mkdir(parents=True, exist_ok=True)
def ensure_nltk():
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        nltk.download('punkt', quiet=True)
    try:
        nltk.data.find('corpora/stopwords')
    except LookupError:
        nltk.download('stopwords', quiet=True)
    try:
        nltk.data.find('corpora/wordnet')
    except LookupError:
        nltk.download('wordnet', quiet=True)
    try:
        nltk.data.find('corpora/omw-1.4')
    except LookupError:
        nltk.download('omw-1.4', quiet=True)
# -------------------------
# Preprocessor (merged)
# -------------------------
class Preprocessor:
    def __init__(self, do_lower=True, remove_punct=True, rm_stop=True, do_lemma=True, extra_stopwords=None):
        ensure_nltk()
        self.do_lower = do_lower
        self.remove_punct = remove_punct
        base_stop = set(stopwords.words('english')) if rm_stop else set()
        if extra_stopwords:
            base_stop = base_stop.union(set(extra_stopwords))
        self.stop_words = base_stop if rm_stop else None
        self.lemmatizer = WordNetLemmatizer() if do_lemma else None
        self.punc_tbl = str.maketrans('', '', string.punctuation)
    def normalize_token(self, tok):
        if self.lemmatizer:
            tok = self.lemmatizer.lemmatize(tok)
        return tok
    def __call__(self, text: str):
        if not isinstance(text, str):
            text = str(text)
        if self.do_lower:
            text = text.lower()
        if self.remove_punct:
            text = text.translate(self.punc_tbl)
        toks = word_tokenize(text)
        if self.stop_words is not None:
            toks = [t for t in toks if t not in self.stop_words]
        if self.lemmatizer:
            toks = [self.normalize_token(t) for t in toks]
        toks = [t for t in toks if t.isalnum()]
        return toks
    def join(self, toks):
        return " ".join(toks)
# -------------------------
# Simple EDA
# -------------------------
def run_eda(df_train, df_test, text_col, label_col, out_dir):
    safe_mkdir(out_dir)
    # Label distribution
    fig = plt.figure(figsize=(8, 5))
    df_train[label_col].value_counts().plot(kind='bar')
    plt.title('Class Distribution (Train)')
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, 'eda_train_label_dist.png'), dpi=150)
    plt.close(fig)
    # Text length distribution
    train_lengths = df_train[text_col].astype(str).apply(lambda s: len(s.split()))
    fig = plt.figure(figsize=(8, 5))
    plt.hist(train_lengths, bins=40)
    plt.title('Token Count per Sample (Train)')
    plt.xlabel('tokens')
    plt.ylabel('freq')
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, 'eda_train_length_hist.png'), dpi=150)
    plt.close(fig)
    # Top n-grams (uni/bi)
    pre = Preprocessor(do_lower=True, remove_punct=True, rm_stop=True, do_lemma=False)
    tokens = df_train[text_col].astype(str).apply(pre).tolist()
    uni = Counter([t for toks in tokens for t in toks])
    bigrams = Counter([f"{toks[i]}_{toks[i+1]}" for toks in tokens for i in range(len(toks)-1)]) if len(tokens)>0 else Counter()
    uni_top = pd.DataFrame(uni.most_common(30), columns=['token', 'count'])
    bi_top = pd.DataFrame(bigrams.most_common(30), columns=['bigram', 'count'])
    uni_top.to_csv(os.path.join(out_dir, 'eda_top_unigrams.csv'), index=False)
    bi_top.to_csv(os.path.join(out_dir, 'eda_top_bigrams.csv'), index=False)
# -------------------------
# Vectorizer builder (uses preprocessor as tokenizer)
# -------------------------
def build_vectorizer(kind: str, preproc: Preprocessor, max_features=10000, ngram_range=(1,2)):
    assert kind in {"bow", "tfidf"}
    kwargs = dict(max_features=max_features, ngram_range=ngram_range, tokenizer=preproc, lowercase=False, preprocessor=None)
    if kind == 'bow':
        return CountVectorizer(**kwargs)
    else:
        return TfidfVectorizer(**kwargs)
# -------------------------
# Classical ML trainers
# -------------------------
def train_eval_ml(Xtr, ytr, Xval, yval, Xte, yte, model_name: str, **kwargs):
    if model_name == 'logreg':
        clf = LogisticRegression(max_iter=2000, n_jobs=-1, solver='saga', **kwargs)
    elif model_name == 'nb':
        clf = ComplementNB(**kwargs)
    elif model_name == 'rf':
        clf = RandomForestClassifier(n_estimators=300, n_jobs=-1, **kwargs)
    else:
        raise ValueError('Unknown ML model')
    t0 = time.time()
    clf.fit(Xtr, ytr)
    tr_time = time.time() - t0
    def eval_split(X, y):
        pred = clf.predict(X)
        acc = accuracy_score(y, pred)
        f1m = f1_score(y, pred, average='macro')
        f1w = f1_score(y, pred, average='weighted')
        return acc, f1m, f1w, pred
    acc_val, f1m_val, f1w_val, _ = eval_split(Xval, yval)
    acc_te, f1m_te, f1w_te, yhat = eval_split(Xte, yte)
    return clf, {
        'train_time_s': round(tr_time, 2),
        'val_acc': acc_val, 'val_f1_macro': f1m_val, 'val_f1_weighted': f1w_val,
        'test_acc': acc_te, 'test_f1_macro': f1m_te, 'test_f1_weighted': f1w_te,
        'y_pred_test': yhat
    }
# -------------------------
# Dense MLP for reduced BoW/TFIDF via SVD
# -------------------------
class MLP(nn.Module):
    def __init__(self, in_dim, n_classes, hidden=256, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden//2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden//2, n_classes)
        )
    def forward(self, x):
        return self.net(x)
def train_eval_mlp(Xtr, ytr, Xval, yval, Xte, yte, n_classes, epochs=10, lr=3e-3, hidden=256, device='cpu'):
    scaler = torch.amp.GradScaler(enabled=(device!='cpu'))
    model = MLP(Xtr.shape[1], n_classes, hidden=hidden).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss()
    Xtr_t = torch.tensor(Xtr, dtype=torch.float32)
    ytr_t = torch.tensor(ytr, dtype=torch.long)
    Xval_t = torch.tensor(Xval, dtype=torch.float32)
    yval_t = torch.tensor(yval, dtype=torch.long)
    Xte_t = torch.tensor(Xte, dtype=torch.float32)
    best_f1 = -1
    best_state = None
    t0 = time.time()
    for ep in range(1, epochs+1):
        model.train()
        idx = torch.randperm(Xtr_t.size(0))
        for i in range(0, Xtr_t.size(0), 256):
            sel = idx[i:i+256]
            xb = Xtr_t[sel].to(device)
            yb = ytr_t[sel].to(device)
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=(device!='cpu')):
                logits = model(xb)
                loss = crit(logits, yb)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        model.eval()
        with torch.no_grad():
            logits = model(Xval_t.to(device))
            yhat = logits.argmax(-1).detach().cpu().numpy()
            f1m = f1_score(yval, yhat, average='macro')
        if f1m > best_f1:
            best_f1 = f1m
            best_state = model.state_dict()
        else:
            if ep >= 3 and f1m < best_f1:
                break
    tr_time = time.time() - t0
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        yhat = model(Xte_t.to(device)).argmax(-1).cpu().numpy()
    acc_te = accuracy_score(yte, yhat)
    f1m_te = f1_score(yte, yhat, average='macro')
    f1w_te = f1_score(yte, yhat, average='weighted')
    return model, {
        'train_time_s': round(tr_time, 2),
        'test_acc': acc_te, 'test_f1_macro': f1m_te, 'test_f1_weighted': f1w_te,
        'y_pred_test': yhat
    }
# -------------------------
# Sequence models & training
# -------------------------
class TextDataset(Dataset):
    def __init__(self, sequences, labels):
        self.sequences = sequences
        self.labels = labels
    def __len__(self):
        return len(self.sequences)
    def __getitem__(self, idx):
        seq = self.sequences[idx]
        return torch.tensor(seq, dtype=torch.long), torch.tensor(int(self.labels[idx]), dtype=torch.long)
    

class TransformerDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {
            key: torch.tensor(val[idx])
            for key, val in self.encodings.items()
        }
        item['labels'] = torch.tensor(self.labels[idx])
        return item


def collate_pad(batch):
    xs, ys = zip(*batch)
    xs = nn.utils.rnn.pad_sequence([torch.tensor(x, dtype=torch.long) if not isinstance(x, torch.Tensor) else x for x in xs],
                                   batch_first=True, padding_value=0)
    return xs, torch.stack(ys)
class EmbedClassifier(nn.Module):
    def __init__(self, emb_matrix, n_classes, dropout=0.2):
        super().__init__()
        num_embeddings, emb_dim = emb_matrix.shape
        self.emb = nn.Embedding(num_embeddings, emb_dim, padding_idx=0)
        with torch.no_grad():
            self.emb.weight.copy_(torch.tensor(emb_matrix))
        self.emb.weight.requires_grad = True
        self.fc = nn.Sequential(
            nn.Linear(emb_dim, emb_dim//2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(emb_dim//2, n_classes)
        )
    def forward(self, x):
        emb = self.emb(x)
        mask = (x != 0).unsqueeze(-1).float()
        summed = (emb * mask).sum(dim=1)
        denom = mask.sum(dim=1).clamp(min=1.0)
        mean = summed / denom
        return self.fc(mean)
class RNNClassifier(nn.Module):
    def __init__(self, emb_matrix, n_classes, cell='lstm', hidden=128, num_layers=1, bidirectional=False, dropout=0.2):
        super().__init__()
        num_embeddings, emb_dim = emb_matrix.shape
        self.emb = nn.Embedding(num_embeddings, emb_dim, padding_idx=0)
        with torch.no_grad():
            self.emb.weight.copy_(torch.tensor(emb_matrix))
        self.emb.weight.requires_grad = True
        self.bidirectional = bidirectional
        self.cell_type = cell
        self.hidden = hidden
        if cell == 'rnn':
            self.rnn = nn.RNN(emb_dim, hidden, num_layers=num_layers, batch_first=True, bidirectional=bidirectional)
        elif cell == 'gru':
            self.rnn = nn.GRU(emb_dim, hidden, num_layers=num_layers, batch_first=True, bidirectional=bidirectional)
        elif cell == 'lstm':
            self.rnn = nn.LSTM(emb_dim, hidden, num_layers=num_layers, batch_first=True, bidirectional=bidirectional)
        else:
            raise ValueError('Unknown cell type')
        out_dim = hidden * (2 if bidirectional else 1)
        self.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(out_dim, out_dim//2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(out_dim//2, n_classes)
        )
    def forward(self, x):
        emb = self.emb(x)
        if self.cell_type == 'lstm':
            out, (h, c) = self.rnn(emb)
            h_last = h
        else:
            out, h_last = self.rnn(emb)
        if self.bidirectional:
            if isinstance(h_last, tuple):
                # LSTM tuple
                h0 = h_last[0]
            else:
                h0 = h_last
            h_out = torch.cat([h0[-2], h0[-1]], dim=-1)
        else:
            h_out = h_last[-1]
        return self.fc(h_out)
@torch.no_grad()
def evaluate_torch(model, loader, device):
    model.eval()
    preds = []
    gts = []
    for xb, yb in loader:
        xb = xb.to(device)
        logits = model(xb)
        preds.append(logits.argmax(-1).cpu().numpy())
        gts.append(yb.numpy())
    if len(preds) == 0:
        return 0.0, 0.0, 0.0, np.array([])
    preds = np.concatenate(preds)
    gts = np.concatenate(gts)
    acc = accuracy_score(gts, preds)
    f1m = f1_score(gts, preds, average='macro') if len(np.unique(gts))>1 else 0.0
    f1w = f1_score(gts, preds, average='weighted') if len(np.unique(gts))>1 else 0.0
    return acc, f1m, f1w, preds
def train_torch(model, train_loader, val_loader, epochs=6, lr=2e-3, device='cpu', early_stop=2):
    scaler = torch.amp.GradScaler(enabled=(device!='cpu'))
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss()
    best_state = None
    best_f1 = -1
    no_improve = 0
    t0 = time.time()
    model.to(device)
    for ep in range(1, epochs+1):
        model.train()
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=(device!='cpu')):
                logits = model(xb)
                loss = crit(logits, yb)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        acc, f1m, _, _ = evaluate_torch(model, val_loader, device)
        if f1m > best_f1:
            best_f1 = f1m
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= early_stop:
                break
    train_time = time.time() - t0
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, round(train_time, 2)
# -------------------------
# vocab & embedding builders
# -------------------------
def build_vocab(tokenized_texts, min_freq=2, max_size=50000):
    cnt = Counter([t for toks in tokenized_texts for t in toks])
    itos = ['<PAD>', '<UNK>']
    for w, c in cnt.most_common():
        if c < min_freq: break
        if len(itos) >= max_size: break
        itos.append(w)
    stoi = {w:i for i,w in enumerate(itos)}
    return stoi, itos
def texts_to_sequences(tokenized_texts, stoi, max_len=50):
    unk = stoi.get('<UNK>', 1)
    seqs = []
    for toks in tokenized_texts:
        ids = [stoi.get(t, unk) for t in toks][:max_len]
        seqs.append(ids)
    return seqs
def build_embedding_matrix(itos, keyed_vectors, emb_dim=100):
    matrix = np.random.normal(scale=0.6, size=(len(itos), emb_dim)).astype(np.float32)
    matrix[0] = 0.0  # PAD
    for i, w in enumerate(itos):
        if w in ('<PAD>', '<UNK>'): continue
        if w in keyed_vectors:
            vec = keyed_vectors[w]
            if isinstance(vec, np.ndarray):
                matrix[i] = vec.astype(np.float32)
            else:
                matrix[i] = np.array(vec, dtype=np.float32)
    return matrix
def load_glove_kv(name='glove-wiki-gigaword-100'):
    try:
        kv = api.load(name)
    except Exception as e:
        raise RuntimeError("Failed to load GloVe via gensim.downloader.") from e
    return kv
def load_glove_local(glove_path, emb_dim=300):
    if not os.path.exists(glove_path):
        raise FileNotFoundError(f"GloVe file not found: {glove_path}")
    embeddings_index = {}
    with open(glove_path, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            parts = line.rstrip().split(' ')
            word = parts[0]
            vals = [v for v in parts[1:] if v != '']
            if len(vals) != emb_dim:
                continue
            embeddings_index[word] = np.asarray(vals, dtype=np.float32)
    return embeddings_index
# -------------------------
# run_all_nn_variants (adapted)
# -------------------------
def run_all_nn_variants(emb_matrix, tr_loader, val_loader, te_loader, n_classes, device, tag_rep='GloVe', epochs=6):
    results = []
    variants = [
        ('DNN', None),
        ('SimpleRNN', 'rnn'),
        ('GRU', 'gru'),
        ('LSTM', 'lstm'),
        ('BiSimpleRNN', ('rnn', True)),
        ('BiGRU', ('gru', True)),
        ('BiLSTM', ('lstm', True)),
    ]
    for v in variants:
        name = v[0]
        if name == 'DNN':
            model = EmbedClassifier(emb_matrix, n_classes, dropout=0.2).to(device)
            model, t_tr = train_torch(model, tr_loader, val_loader, epochs=epochs, lr=2e-3, device=device, early_stop=2)
            acc, f1m, f1w, preds = evaluate_torch(model, te_loader, device)
            results.append({'rep': tag_rep, 'model': name, 'train_time_s': t_tr, 'test_acc': acc, 'test_f1_macro': f1m, 'test_f1_weighted': f1w})
        else:
            if isinstance(v[1], tuple):
                cell, bid = v[1]
            else:
                cell, bid = v[1], False
            model = RNNClassifier(emb_matrix, n_classes, cell=cell, hidden=128, num_layers=1, bidirectional=bid, dropout=0.2).to(device)
            model, t_tr = train_torch(model, tr_loader, val_loader, epochs=epochs, lr=1e-3, device=device, early_stop=2)
            acc, f1m, f1w, preds = evaluate_torch(model, te_loader, device)
            results.append({'rep': tag_rep, 'model': name, 'train_time_s': t_tr, 'test_acc': acc, 'test_f1_macro': f1m, 'test_f1_weighted': f1w})
        del model
        torch.cuda.empty_cache()
        gc.collect()
    return results

def run_distilbert(
    Xtr_txt,
    ytr,
    Xval_txt,
    yval,
    Xtest_txt,
    ytest,
    num_classes,
    cfg
):
    print("Running DistilBERT...")

    tokenizer = DistilBertTokenizerFast.from_pretrained(
        cfg.BERT_MODEL
    )

    train_encodings = tokenizer(
        Xtr_txt,
        truncation=True,
        padding=True,
        max_length=cfg.BERT_MAX_LEN
    )

    val_encodings = tokenizer(
        Xval_txt,
        truncation=True,
        padding=True,
        max_length=cfg.BERT_MAX_LEN
    )

    test_encodings = tokenizer(
        Xtest_txt,
        truncation=True,
        padding=True,
        max_length=cfg.BERT_MAX_LEN
    )

    train_dataset = TransformerDataset(train_encodings, ytr)
    val_dataset = TransformerDataset(val_encodings, yval)
    test_dataset = TransformerDataset(test_encodings, ytest)

    model = DistilBertForSequenceClassification.from_pretrained(
        cfg.BERT_MODEL,
        num_labels=num_classes
    )

    training_args = TrainingArguments(
        output_dir='./bert_output',
        num_train_epochs=cfg.BERT_EPOCHS,
        per_device_train_batch_size=cfg.BERT_BATCH_SIZE,
        per_device_eval_batch_size=cfg.BERT_BATCH_SIZE,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        logging_steps=50,
        load_best_model_at_end=True
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset
    )

    t0 = time.time()

    trainer.train()

    train_time = time.time() - t0

    preds = trainer.predict(test_dataset)

    yhat = np.argmax(preds.predictions, axis=1)

    acc = accuracy_score(ytest, yhat)

    f1m = f1_score(ytest, yhat, average='macro')

    f1w = f1_score(ytest, yhat, average='weighted')

    return {
        'rep': 'Transformer',
        'model': 'DistilBERT',
        'train_time_s': round(train_time, 2),
        'test_acc': acc,
        'test_f1_macro': f1m,
        'test_f1_weighted': f1w
    }
# -------------------------
# Orchestrator
# -------------------------
def run_experiments(cfg: Cfg):
    seed_everything(SEED)
    device = DEVICE
    print(f"Using device: {device}")
    safe_mkdir(cfg.OUT_DIR)
    # load data (paths like code#1)
    train_path = os.path.join(cfg.DATA_DIR, 'train.csv')
    test_path = os.path.join(cfg.DATA_DIR, 'test.csv')
    if not os.path.exists(train_path) or not os.path.exists(test_path):
        raise FileNotFoundError(f"Expected train.csv and test.csv in {cfg.DATA_DIR}. Found: {os.listdir(cfg.DATA_DIR) if os.path.exists(cfg.DATA_DIR) else 'DIR MISSING'}")
    df_train = pd.read_csv(train_path)
    df_test = pd.read_csv(test_path)
    # detect text & label columns
    def detect_columns(df):
        cols = [c.lower() for c in df.columns]
        mapping = {c.lower(): c for c in df.columns}
        text_col = None
        label_col = None
        for cand in ["text", "sentence", "review", "content", "body", "comment", "qa text", "qa_text"]:
            if cand in cols:
                text_col = mapping[cand]
                break
        if text_col is None:
            for c in df.columns:
                if df[c].dtype == object:
                    text_col = c
                    break
        for cand in ["label", "category", "class", "target", "y"]:
            if cand in cols:
                label_col = mapping[cand]
                break
        if label_col is None:
            non_text = [c for c in df.columns if c != text_col]
            label_col = non_text[-1] if non_text else df.columns[1]
        return text_col, label_col
    text_col, label_col = detect_columns(df_train)
    print(f"Detected text column: {text_col} | label column: {label_col}")
    # label encoding
    classes = sorted(df_train[label_col].unique())
    cls2id = {c:i for i,c in enumerate(classes)}
    id2cls = {i:c for c,i in cls2id.items()}
    y_train = df_train[label_col].map(cls2id).values
    y_test = df_test[label_col].map(cls2id).values
    # small eda
    run_eda(df_train, df_test, text_col, label_col, cfg.OUT_DIR)
    # Preprocess merged approach
    pre = Preprocessor(do_lower=True, remove_punct=cfg.REMOVE_PUNCT, rm_stop=True, do_lemma=cfg.DO_LEMMA, extra_stopwords=cfg.EXTRA_STOPWORDS)
    df_train[text_col] = df_train[text_col].astype(str)
    df_test[text_col] = df_test[text_col].astype(str)
    X_train_tokens = df_train[text_col].apply(pre).tolist()
    X_test_tokens = df_test[text_col].apply(pre).tolist()
    X_train_text = [pre.join(t) for t in X_train_tokens]
    X_test_text = [pre.join(t) for t in X_test_tokens]
    # train/val split (stratified)
    Xtr_txt, Xval_txt, ytr, yval = train_test_split(X_train_text, y_train, test_size=0.1, random_state=SEED, stratify=y_train)
    X_tokens_tr, X_tokens_val, _, _ = train_test_split(X_train_tokens, y_train, test_size=0.1, random_state=SEED, stratify=y_train)
    results = []
    # -----------------
    # BoW / TF-IDF + classical ML + MLP
    # -----------------
    if cfg.DO_BOW_TFIDF:
        for rep in ['bow', 'tfidf']:
            vect = build_vectorizer(rep if rep=='bow' else 'tfidf', pre, max_features=cfg.MAX_FEATURES, ngram_range=(1,2))
            print(f"Fitting {rep} vectorizer...")
            Xtr = vect.fit_transform(Xtr_txt)
            Xval = vect.transform(Xval_txt)
            Xte = vect.transform(X_test_text)
            if cfg.DO_LOGREG:
                clf, info = train_eval_ml(Xtr, ytr, Xval, yval, Xte, y_test, 'logreg', C=2.0)
                results.append({'rep': rep.upper(), 'model': 'LogReg', **info})
            if cfg.DO_NB:
                clf, info = train_eval_ml(Xtr, ytr, Xval, yval, Xte, y_test, 'nb')
                results.append({'rep': rep.upper(), 'model': 'ComplementNB', **info})
            if cfg.DO_RF:
                clf, info = train_eval_ml(Xtr, ytr, Xval, yval, Xte, y_test, 'rf')
                results.append({'rep': rep.upper(), 'model': 'RandomForest', **info})
            if cfg.DO_MLP:
                svd = TruncatedSVD(n_components=cfg.SVD_DIM, random_state=SEED)
                Xtr_s = svd.fit_transform(Xtr)
                Xval_s = svd.transform(Xval)
                Xte_s = svd.transform(Xte)
                model, info = train_eval_mlp(Xtr_s, ytr, Xval_s, yval, Xte_s, y_test, n_classes=len(classes),
                                             epochs=cfg.EPOCHS_MLP, lr=3e-3, hidden=cfg.ML_HIDDEN, device=DEVICE)
                results.append({'rep': rep.upper(), 'model': f"MLP_SVD{cfg.SVD_DIM}", **info})
            del vect, Xtr, Xval, Xte
            gc.collect()
    # -----------------
    # Embedding-based NN models (GloVe + SkipGram)
    # -----------------
    if cfg.DO_EMBED_MODELS:
        # Build vocab
        stoi, itos = build_vocab(X_train_tokens, min_freq=2, max_size=cfg.VOCAB_SIZE)
        print(f"Vocab size built: {len(itos)} (includes PAD & UNK)")
        # sequences
        tr_seqs = texts_to_sequences(X_tokens_tr, stoi, max_len=cfg.MAX_LEN)
        val_seqs = texts_to_sequences(X_tokens_val, stoi, max_len=cfg.MAX_LEN)
        test_seqs = texts_to_sequences(X_test_tokens, stoi, max_len=cfg.MAX_LEN)
        # loaders factory
        def make_seq_loaders(trs, vals, tes):
            tr_ds = TextDataset(trs, ytr)
            val_ds = TextDataset(vals, yval)
            test_ds = TextDataset(tes, y_test)
            num_workers = max(2, os.cpu_count()//2)
            tr_loader = DataLoader(tr_ds, batch_size=cfg.BATCH_SIZE, shuffle=True, num_workers=num_workers, pin_memory=(DEVICE!='cpu'), collate_fn=collate_pad)
            val_loader = DataLoader(val_ds, batch_size=cfg.BATCH_SIZE, shuffle=False, num_workers=num_workers, pin_memory=(DEVICE!='cpu'), collate_fn=collate_pad)
            te_loader = DataLoader(test_ds, batch_size=cfg.BATCH_SIZE, shuffle=False, num_workers=num_workers, pin_memory=(DEVICE!='cpu'), collate_fn=collate_pad)
            return tr_loader, val_loader, te_loader
        # GloVe
        if cfg.DO_GLOVE:
            print("Preparing GloVe embeddings...")
            if cfg.GLOVE_PATH:
                kv = load_glove_local(cfg.GLOVE_PATH, emb_dim=cfg.GLOVE_DIM)
            else:
                kv = load_glove_kv('glove-wiki-gigaword-100')
            emb_dim = cfg.GLOVE_DIM if cfg.GLOVE_PATH else 100
            emb_glove = build_embedding_matrix(itos, kv, emb_dim=emb_dim)
            tr_loader, val_loader, te_loader = make_seq_loaders(tr_seqs, val_seqs, test_seqs)
            results += run_all_nn_variants(emb_glove, tr_loader, val_loader, te_loader, n_classes=len(classes), device=DEVICE, tag_rep='GloVe', epochs=cfg.EPOCHS_NN)
            del kv, emb_glove
            gc.collect()
        # SkipGram (Word2Vec trained locally)
        if cfg.DO_SKIPGRAM:
            print("Training Skip-gram (Word2Vec) locally...")
            token_lists = X_train_tokens
            w2v = Word2Vec(sentences=token_lists, vector_size=100, window=5, min_count=2, workers=max(1, os.cpu_count()//2), sg=1, epochs=8)
            emb_sg = build_embedding_matrix(itos, w2v.wv, emb_dim=100)
            tr_loader, val_loader, te_loader = make_seq_loaders(tr_seqs, val_seqs, test_seqs)
            results += run_all_nn_variants(emb_sg, tr_loader, val_loader, te_loader, n_classes=len(classes), device=DEVICE, tag_rep='SkipGram', epochs=cfg.EPOCHS_NN)
            del w2v, emb_sg
            gc.collect()

    # -----------------
    # DistilBERT
    # -----------------

    if cfg.DO_DISTILBERT:

        bert_result = run_distilbert(
            Xtr_txt,
            ytr,
            Xval_txt,
            yval,
            X_test_text,
            y_test,
            num_classes=len(classes),
            cfg=cfg
    )

    results.append(bert_result)

    # -----------------
    # Save & visualize
    # -----------------
    res_df = pd.DataFrame(results)
    res_path = os.path.join(cfg.OUT_DIR, 'results_summary.csv')
    res_df.to_csv(res_path, index=False)
    print(f"Saved results -> {res_path}")
    if len(res_df):
        fig = plt.figure(figsize=(12,6))
        labels = [f"{r['rep']}\n{r['model']}" for _, r in res_df.iterrows()]
        scores = res_df['test_f1_macro'].fillna(0).values
        plt.bar(range(len(scores)), scores)
        plt.xticks(range(len(scores)), labels, rotation=60, ha='right')
        plt.ylabel('Test F1 (macro)')
        plt.title('Model Comparison')
        plt.tight_layout()
        fig.savefig(os.path.join(cfg.OUT_DIR, 'results_f1_macro_bar.png'), dpi=150)
        plt.close(fig)
    print("All experiments finished.")
# -------------------------
# Run
# -------------------------
if __name__ == '__main__':
    # create output dir
    safe_mkdir(Cfg.OUT_DIR)
    seed_everything(SEED)
    run_experiments(Cfg)

