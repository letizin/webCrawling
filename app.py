import os
import json
import re
from collections import Counter
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from wordcloud import WordCloud

# ── 페이지 설정 ──────────────────────────────────────────────────────────────
st.set_page_config(page_title="Steam 리뷰 감성 분석기", layout="wide")
st.title("🎮 Steam 리뷰 감성 분석 대시보드")

# ── 한글 폰트 설정 ────────────────────────────────────────────────────────────
def set_korean_font():
    candidates = ["Malgun Gothic", "AppleGothic", "NanumGothic", "DejaVu Sans"]
    available = {f.name for f in fm.fontManager.ttflist}
    for font in candidates:
        if font in available:
            plt.rcParams["font.family"] = font
            plt.rcParams["axes.unicode_minus"] = False
            return
    plt.rcParams["axes.unicode_minus"] = False

set_korean_font()

# ── 모델 설정 ─────────────────────────────────────────────────────────────────
HF_MODEL_ID = "lxyuan/distilbert-base-multilingual-cased-sentiments-student"

# DistilBERT 다국어 라벨 → 한글 변환
HF_LABEL_MAP = {
    "positive": "긍정", "negative": "부정", "neutral": "중립",
    "POSITIVE": "긍정", "NEGATIVE": "부정", "NEUTRAL": "중립",
}

# ── 키워드 기반 감성 보정 (구어체/슬랭 대응) ──────────────────────────────────
_POS_KEYWORDS = [
    # 한국어 - 재미
    "재밌", "재미있", "잼있", "잼ㅇ", "존잼", "핵잼", "꿀잼", "재미잇","잼씀","재밌쒀","왕잼","재밋닿", "ㄱㅌ", "재밋서여", "재ㅔ미","할만함", "꾸르잼", "잼슴"
    # 한국어 - 추천
    "추천", "강추", "강력추천", "추천함", "추천합니다","맛있음","해봐","만 하고","시간가는줄"
    # 한국어 - 좋음
    "좋아", "좋음", "좋네", "좋습니다", "좋은", "굿", "굳", "ㄱㅊ", "갓", "즐기고"
    # 한국어 - 가치/만족
    "할만", "할만하", "할만합니다", "할만해", "해볼만", "살만", "가성비",
    "만족", "만족스", "돈값", "값어치", "인생게임"
    # 한국어 - 긍정 감탄
    "갓겜", "명작", "최고", "완벽", "역대급", "대박", "미쳤다", "미침", "흐뭇",
    # 한국어 - 계속 함
    "계속하게", "또하고싶", "또하고 싶", "중독", "손에서못", "멈출수없",
    # 영어 - fun/enjoy
    "fun", "funny", "enjoy", "enjoyed", "enjoying", "enjoyable",
    "addictive", "addicting", "love it", "love this", "loved it", "good"
    # 영어 - 추천
    "recommend", "recommended", "worth it", "worth buying", "worth the",
    "must buy", "must play", "must have",
    # 영어 - 좋음
    "great", "amazing", "awesome", "excellent", "fantastic", "wonderful",
    "good game", "good stuff", "best game", "10/10", "5/5", "5 star",
    "masterpiece", "perfect", "outstanding", "brilliant",
    # 영어 - 가성비
    "good value", "value for money", "worth the price", "cheap", "affordable",
    # 영어 - 계속
    "can't stop", "cant stop", "hours in", "hours of fun", "keep playing",
]

_NEG_KEYWORDS = [
    # 한국어 - 비추천
    "비추", "비추천", "비추합니다", "비추천합니다", "하지마", "사지마",
    # 한국어 - 나쁨
    "별로", "별루", "최악", "쓰레기", "구림", "구려", "구리다",
    # 한국어 - 돈아까움
    "돈낭비", "돈아까", "돈이아까", "환불",
    # 한국어 - 실망
    "실망", "실망스", "후회", "후회함",
    # 한국어 - 망겜
    "망겜", "노잼", "핵노잼", "재미없", "재미 없", "재미없다",
    # 영어 - 비추천
    "not recommend", "don't recommend", "do not recommend", "avoid",
    "stay away", "don't buy", "do not buy", "waste of money", "waste of time",
    "refund", "refunded", "requested a refund",
    # 영어 - 나쁨
    "terrible", "awful", "horrible", "worst", "garbage", "trash", "rubbish",
    "broken", "unplayable", "unfinished", "bad game", "disappointing",
    "disappointment", "disaster", "scam", "rip off", "ripoff",
    # 영어 - 실망
    "boring", "bored", "tedious", "frustrating", "frustrated",
    "regret", "regrets", "not worth", "overpriced",
]

def _is_english(text: str) -> bool:
    """텍스트의 절반 이상이 ASCII이면 영어 리뷰로 판단."""
    if not text:
        return False
    ascii_count = sum(1 for c in text if ord(c) < 128 and c.isalpha())
    korean_count = sum(1 for c in text if "가" <= c <= "힣")
    return ascii_count > korean_count

def _keyword_override(text: str):
    """키워드가 명확히 감지되면 감성 반환, 아니면 None."""
    t = text.lower()
    pos = sum(1 for kw in _POS_KEYWORDS if kw in t)
    neg = sum(1 for kw in _NEG_KEYWORDS if kw in t)
    if pos > neg and pos > 0:
        return "긍정"
    if neg > pos and neg > 0:
        return "부정"
    return None

def apply_keyword_correction(text: str, model_sentiment: str, model_score: float):
    """
    - 영어 리뷰: 한국어 모델은 신뢰도 낮으므로 키워드 감지 시 무조건 덮어쓰기
    - 한국어 리뷰: 모델 확신도가 낮거나 짧은 텍스트일 때만 키워드로 보정
    """
    override = _keyword_override(text)
    if override is None:
        return model_sentiment, model_score

    if _is_english(text):
        # 영어 리뷰는 한국어 모델 결과를 믿지 않고 키워드 우선
        return override, max(model_score, 0.82)

    # 한국어: 모델이 불확실하거나 짧은 리뷰면 키워드 우선
    if model_score < 0.75 or len(text.strip()) < 30:
        return override, max(model_score, 0.80)

    return model_sentiment, model_score

@st.cache_resource
def load_hf_model():
    from transformers import pipeline
    return pipeline("text-classification", model=HF_MODEL_ID, truncation=True, max_length=512)

# ══════════════════════════════════════════════════════════════════════════════
# Bi-LSTM 모델
# ══════════════════════════════════════════════════════════════════════════════
LSTM_MODEL_PATH = "data/lstm_sentiment.pt"
LSTM_VOCAB_PATH = "data/lstm_vocab.json"
LSTM_MAX_LEN = 64
LSTM_MAX_VOCAB = 15000

class _SimpleTokenizer:
    def __init__(self):
        self.word2idx = {"<PAD>": 0, "<UNK>": 1}

    def build_vocab(self, texts):
        counter = Counter()
        for t in texts:
            tokens = re.findall(r"[가-힣]+|[a-zA-Z]+|\d+", t.lower())
            counter.update(tokens)
        for word, _ in counter.most_common(LSTM_MAX_VOCAB - 2):
            if word not in self.word2idx:
                self.word2idx[word] = len(self.word2idx)

    def encode(self, text):
        tokens = re.findall(r"[가-힣]+|[a-zA-Z]+|\d+", text.lower())[:LSTM_MAX_LEN]
        ids = [self.word2idx.get(t, 1) for t in tokens]
        ids += [0] * (LSTM_MAX_LEN - len(ids))
        return ids

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.word2idx, f, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        tok = cls()
        with open(path, encoding="utf-8") as f:
            tok.word2idx = json.load(f)
        return tok


class _BiLSTM:
    """PyTorch Bi-LSTM 래퍼 (torch 없으면 조용히 실패)."""

    def __init__(self, vocab_size, embed_dim=64, hidden_dim=128, n_layers=1, dropout=0.3):
        try:
            import torch
            import torch.nn as nn
            self._torch = torch
            self._nn = nn

            class Net(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.emb = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
                    self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers=n_layers,
                                        batch_first=True, bidirectional=True)
                    self.drop = nn.Dropout(dropout)
                    self.fc = nn.Linear(hidden_dim * 2, 3)

                def forward(self, x):
                    emb = self.drop(self.emb(x))
                    _, (h, _) = self.lstm(emb)
                    h = torch.cat([h[-2], h[-1]], dim=1)
                    return self.fc(self.drop(h))

            self.net = Net()
            self._ok = True
        except ImportError:
            self._ok = False

    def train_model(self, texts, labels, epochs=3, lr=1e-3, tokenizer=None):
        import torch
        import torch.nn as nn
        from torch.utils.data import TensorDataset, DataLoader

        X = torch.tensor([tokenizer.encode(t) for t in texts], dtype=torch.long)
        y = torch.tensor(labels, dtype=torch.long)
        ds = TensorDataset(X, y)
        loader = DataLoader(ds, batch_size=256, shuffle=True)

        opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()
        self.net.train()

        prog = st.progress(0)
        status = st.empty()
        total_steps = epochs * len(loader)
        step = 0

        for epoch in range(epochs):
            epoch_loss = 0
            for xb, yb in loader:
                opt.zero_grad()
                out = self.net(xb)
                loss = criterion(out, yb)
                loss.backward()
                opt.step()
                epoch_loss += loss.item()
                step += 1
                prog.progress(step / total_steps)
            status.text(f"Epoch {epoch+1}/{epochs}  loss: {epoch_loss/len(loader):.4f}")

        prog.empty()
        status.empty()

    def predict(self, texts, tokenizer):
        import torch
        self.net.eval()
        X = torch.tensor([tokenizer.encode(t) for t in texts], dtype=torch.long)
        with torch.no_grad():
            logits = self.net(X)
            probs = torch.softmax(logits, dim=1)
            preds = probs.argmax(dim=1).tolist()
            scores = probs.max(dim=1).values.tolist()
        label_map = {0: "부정", 1: "중립", 2: "긍정"}
        return [{"sentiment": label_map[p], "score": s, "reason": ""} for p, s in zip(preds, scores)]

    def save(self, path):
        import torch
        torch.save(self.net.state_dict(), path)

    def load_weights(self, path):
        import torch
        self.net.load_state_dict(torch.load(path, map_location="cpu"))
        self.net.eval()


def train_lstm(df: pd.DataFrame):
    """voted_up 컬럼으로 Bi-LSTM 학습 후 저장."""
    if "voted_up" not in df.columns:
        st.error("voted_up 컬럼이 없어 LSTM을 학습할 수 없습니다.")
        return False

    df_train = df.dropna(subset=["voted_up"])
    # 최대 5,000개 샘플로 제한 (긍정/부정 균형)
    pos = df_train[df_train["voted_up"] == True]
    neg = df_train[df_train["voted_up"] == False]
    n = min(2500, len(pos), len(neg))
    df_train = pd.concat([pos.sample(n, random_state=42), neg.sample(n, random_state=42)]).sample(frac=1, random_state=42)

    texts = df_train["review_text"].astype(str).tolist()
    labels = [2 if v else 0 for v in df_train["voted_up"]]

    tok = _SimpleTokenizer()
    tok.build_vocab(texts)

    model = _BiLSTM(vocab_size=len(tok.word2idx))
    if not model._ok:
        st.error("torch가 설치되어 있지 않습니다.")
        return False

    st.info(f"Bi-LSTM 학습 시작 — 리뷰 {len(texts):,}개 (긍정/부정 균형), 어휘 {len(tok.word2idx):,}개")
    model.train_model(texts, labels, epochs=5, tokenizer=tok)

    os.makedirs("data", exist_ok=True)
    model.save(LSTM_MODEL_PATH)
    tok.save(LSTM_VOCAB_PATH)
    st.session_state["lstm_model"] = model
    st.session_state["lstm_tokenizer"] = tok
    return True


def analyze_with_lstm(texts: list[str]) -> list[dict]:
    model = st.session_state.get("lstm_model")
    tok = st.session_state.get("lstm_tokenizer")

    # 저장된 파일에서 복원 시도
    if model is None and os.path.exists(LSTM_MODEL_PATH) and os.path.exists(LSTM_VOCAB_PATH):
        tok = _SimpleTokenizer.load(LSTM_VOCAB_PATH)
        model = _BiLSTM(vocab_size=len(tok.word2idx))
        model.load_weights(LSTM_MODEL_PATH)
        st.session_state["lstm_model"] = model
        st.session_state["lstm_tokenizer"] = tok

    if model is None:
        st.error("LSTM 모델이 없습니다. 먼저 학습해주세요.")
        return [{"sentiment": "중립", "score": 0.5, "reason": ""} for _ in texts]

    BATCH_SIZE = 128
    all_results = []
    n_batches = (len(texts) + BATCH_SIZE - 1) // BATCH_SIZE
    prog = st.progress(0)
    status = st.empty()
    for i in range(n_batches):
        batch = texts[i * BATCH_SIZE:(i + 1) * BATCH_SIZE]
        results = model.predict(batch, tok)
        for r, t in zip(results, batch):
            r["sentiment"], r["score"] = apply_keyword_correction(t, r["sentiment"], r["score"])
        all_results.extend(results)
        prog.progress((i + 1) / n_batches)
        status.text(f"배치 {i+1}/{n_batches} 완료")
    prog.empty()
    status.empty()
    return all_results

# ── 감성 분석 함수 (DistilBERT) ───────────────────────────────────────────────
def analyze_with_hf(texts: list[str]) -> list[dict]:
    BATCH_SIZE = 32
    with st.spinner("다국어 감성 모델 로드 중..."):
        pipe = load_hf_model()

    all_results = []
    total = len(texts)
    n_batches = (total + BATCH_SIZE - 1) // BATCH_SIZE
    progress_bar = st.progress(0)
    status_text = st.empty()

    for b_idx in range(n_batches):
        start = b_idx * BATCH_SIZE
        batch = texts[start : start + BATCH_SIZE]
        try:
            outputs = pipe(batch)
            for text, out in zip(batch, outputs):
                label_raw = str(out.get("label", ""))
                sentiment = HF_LABEL_MAP.get(label_raw, "중립")
                score = float(out.get("score", 0.5))
                sentiment, score = apply_keyword_correction(text, sentiment, score)
                all_results.append({
                    "sentiment": sentiment,
                    "score": score,
                    "reason": "",
                })
        except Exception as e:
            st.warning(f"배치 {b_idx + 1} 오류: {e}")
            for _ in batch:
                all_results.append({"sentiment": "중립", "score": 0.5, "reason": ""})

        progress_bar.progress((b_idx + 1) / n_batches)
        status_text.text(f"배치 {b_idx + 1}/{n_batches} 완료")

    progress_bar.empty()
    status_text.empty()
    return all_results

def run_analysis(df_input: pd.DataFrame, max_rows: int, model_choice: str = "DistilBERT") -> pd.DataFrame:
    df_sample = df_input.copy().head(max_rows)
    df_sample = df_sample[df_sample["review_text"].astype(str).str.strip() != ""].reset_index(drop=True)
    texts = df_sample["review_text"].astype(str).tolist()

    if model_choice == "Bi-LSTM":
        st.info(f"총 {len(texts)}개 리뷰 분석 중... (Bi-LSTM)")
        results = analyze_with_lstm(texts)
    else:
        st.info(f"총 {len(texts)}개 리뷰 분석 중... (DistilBERT 다국어)")
        results = analyze_with_hf(texts)

    df_sample["sentiment"] = [r["sentiment"] for r in results]
    df_sample["score"] = [r["score"] for r in results]
    df_sample["reason"] = [r["reason"] for r in results]
    return df_sample

# ── 컬럼명 정규화 ────────────────────────────────────────────────────────────
def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """다양한 JSONL/CSV 컬럼명을 앱 내부 표준명으로 통일."""
    rename = {}
    col_set = set(df.columns)
    if "review" in col_set and "review_text" not in col_set:
        rename["review"] = "review_text"
    if "game" in col_set and "game_name" not in col_set:
        rename["game"] = "game_name"
    if "lang" in col_set and "language" not in col_set:
        rename["lang"] = "language"
    if rename:
        df = df.rename(columns=rename)
    # review_text가 없으면 빈 컬럼 생성 (오류 방지)
    if "review_text" not in df.columns:
        df["review_text"] = ""
    if "game_name" not in df.columns:
        df["game_name"] = "Unknown"
    return df

# ── JSONL / CSV 로드 (자동 감지) ─────────────────────────────────────────────
def load_jsonl(file_or_path) -> pd.DataFrame:
    # 파일 이름 추출
    if hasattr(file_or_path, "name"):
        fname = file_or_path.name
    else:
        fname = str(file_or_path)

    # CSV이면 pandas로 바로 읽기
    if fname.lower().endswith(".csv"):
        if hasattr(file_or_path, "read"):
            return _normalize_columns(pd.read_csv(file_or_path, encoding="utf-8-sig"))
        return _normalize_columns(pd.read_csv(file_or_path, encoding="utf-8-sig"))

    # JSONL 처리 — 인코딩 자동 감지
    if hasattr(file_or_path, "read"):
        raw = file_or_path.read()
        for enc in ("utf-8-sig", "utf-8", "cp949", "euc-kr"):
            try:
                text = raw.decode(enc)
                break
            except (UnicodeDecodeError, LookupError):
                continue
        else:
            text = raw.decode("utf-8", errors="replace")
    else:
        text = None
        for enc in ("utf-8-sig", "utf-8", "cp949", "euc-kr"):
            try:
                with open(file_or_path, "r", encoding=enc) as f:
                    text = f.read()
                break
            except (UnicodeDecodeError, LookupError):
                continue
        if text is None:
            with open(file_or_path, "r", encoding="utf-8", errors="replace") as f:
                text = f.read()

    records = []
    bad_lines = []
    for i, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as e:
            bad_lines.append((i, str(e), line[:80]))

    if bad_lines:
        with st.expander(f"⚠️ {len(bad_lines)}개 줄 파싱 실패 (클릭해서 확인)"):
            for lineno, err, preview in bad_lines:
                st.code(f"줄 {lineno}: {err}\n내용: {preview}")
    if not records:
        st.error("파일에서 유효한 데이터를 읽지 못했습니다.")
        return pd.DataFrame()
    return _normalize_columns(pd.DataFrame(records))

# ── 크롤링 ────────────────────────────────────────────────────────────────────
def crawl_data(genre: str, n_games: int, n_reviews: int) -> pd.DataFrame:
    from steam import get_games_by_genre, get_reviews
    games = get_games_by_genre(genre, n_games)
    if not games:
        return pd.DataFrame()
    records = []
    progress = st.progress(0, text=f"게임 {len(games)}개 리뷰 수집 중...")
    for i, game in enumerate(games):
        appid = game.get("appid")
        name = game.get("name", "Unknown")
        if not appid:
            continue
        for r in get_reviews(appid, n_reviews, language="korean"):
            records.append({
                "appid": appid,
                "game": name,
                "genre": genre,
                "lang": "koreana",
                "review": (r.get("review") or "").replace("\n", " ").strip(),
                "voted_up": r.get("voted_up"),
            })
        progress.progress((i + 1) / len(games), text=f"{name} 완료 ({i+1}/{len(games)})")
    progress.empty()
    return _normalize_columns(pd.DataFrame(records))

# ── 시각화 ────────────────────────────────────────────────────────────────────
COLORS = {"긍정": "#4CAF50", "부정": "#F44336", "중립": "#9E9E9E", "분석실패": "#BDBDBD"}

# ── 불용어 ────────────────────────────────────────────────────────────────────
_STOPWORDS = {
    # 한국어 조사/어미/접속사
    "이", "가", "을", "를", "은", "는", "의", "에", "에서", "로", "으로",
    "과", "와", "도", "만", "나", "이나", "하고", "그리고", "그런데",
    "하지만", "그래서", "그냥", "좀", "더", "것", "수", "있", "없", "않",
    "되", "하", "게", "지", "고", "서", "어", "아", "야", "요", "죠",
    "네", "니", "다", "라", "며", "면", "여", "저", "제", "때", "들",
    "거", "건", "걸", "걸로", "같", "그", "이게", "그게", "제가", "저는",
    "진짜", "정말", "너무", "매우", "아주", "많이", "잘", "못", "안",
    # 영어 불용어
    "the", "a", "an", "is", "it", "i", "this", "that", "and", "or",
    "but", "in", "on", "at", "to", "for", "of", "with", "my", "me",
    "you", "we", "they", "he", "she", "was", "are", "be", "been",
    "have", "has", "had", "do", "did", "not", "so", "if", "as",
    # 게임 리뷰 공통 단어 (감성 판별에 도움 안 됨)
    "게임", "game", "steam", "플레이", "play", "시간", "time",
}

def _tokenize(text: str):
    """한국어: 2글자 이상 한글 단어, 영어: 3글자 이상 영문 단어 추출."""
    ko = re.findall(r"[가-힣]{2,}", text)
    en = re.findall(r"[a-zA-Z]{3,}", text.lower())
    tokens = ko + en
    return [t for t in tokens if t not in _STOPWORDS]

def get_word_freq(df: pd.DataFrame, sentiment: str = None, top_n: int = 20):
    """감성별 또는 전체 단어 빈도 Counter 반환."""
    if sentiment:
        texts = df[df["sentiment"] == sentiment]["review_text"].dropna().astype(str)
    else:
        texts = df["review_text"].dropna().astype(str)
    tokens = []
    for t in texts:
        tokens.extend(_tokenize(t))
    return Counter(tokens).most_common(top_n)

def _find_korean_font_path():
    candidates = ["Malgun Gothic", "AppleGothic", "NanumGothic"]
    for font in candidates:
        paths = [f.fname for f in fm.fontManager.ttflist if f.name == font]
        if paths:
            return paths[0]
    return None

def show_wordcloud(df: pd.DataFrame, sentiment: str = None, key_prefix: str = "wc"):
    freq = get_word_freq(df, sentiment, top_n=200)
    if not freq:
        st.info("단어 데이터가 부족합니다.")
        return
    freq_dict = dict(freq)
    font_path = _find_korean_font_path()
    color = COLORS.get(sentiment, "#4A90D9") if sentiment else "#4A90D9"

    wc = WordCloud(
        font_path=font_path,
        width=600, height=350,
        background_color="white",
        color_func=lambda *a, **kw: color,
        max_words=100,
    ).generate_from_frequencies(freq_dict)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    title = f"{sentiment} 워드클라우드" if sentiment else "전체 워드클라우드"
    ax.set_title(title, fontsize=13)
    st.pyplot(fig)
    plt.close(fig)

def show_word_freq_chart(df: pd.DataFrame, sentiment: str = None, top_n: int = 15, key_prefix: str = "wf"):
    freq = get_word_freq(df, sentiment, top_n=top_n)
    if not freq:
        st.info("단어 데이터가 부족합니다.")
        return
    words, counts = zip(*freq)
    color = COLORS.get(sentiment, "#4A90D9") if sentiment else "#4A90D9"
    fig, ax = plt.subplots(figsize=(6, max(3, top_n * 0.35)))
    ax.barh(list(reversed(words)), list(reversed(counts)), color=color, alpha=0.8)
    ax.set_xlabel("빈도")
    title = f"{sentiment} 상위 단어" if sentiment else "전체 상위 단어"
    ax.set_title(title)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

def show_overview(df: pd.DataFrame):
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("총 리뷰 수", f"{len(df):,}")
    c2.metric("게임 수", df["game_name"].nunique())
    c3.metric("긍정 비율", f"{(df['sentiment'] == '긍정').mean() * 100:.1f}%")
    c4.metric("부정 비율", f"{(df['sentiment'] == '부정').mean() * 100:.1f}%")

def show_sentiment_charts(df: pd.DataFrame):
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("전체 감성 분포")
        counts = df["sentiment"].value_counts()
        wedge_colors = [COLORS.get(s, "#BDBDBD") for s in counts.index]
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.pie(counts.values, labels=counts.index, colors=wedge_colors,
               autopct="%1.1f%%", startangle=90)
        ax.set_title("감성 비율")
        st.pyplot(fig)
        plt.close(fig)
    with col2:
        st.subheader("게임별 감성 분포")
        pivot = df.groupby(["game_name", "sentiment"]).size().unstack(fill_value=0)
        for c in ["긍정", "중립", "부정"]:
            if c not in pivot.columns:
                pivot[c] = 0
        pivot = pivot[["긍정", "중립", "부정"]]
        fig, ax = plt.subplots(figsize=(6, max(3, len(pivot) * 0.5 + 1)))
        pivot.plot(kind="barh", stacked=True, ax=ax, color=["#4CAF50", "#9E9E9E", "#F44336"])
        ax.set_xlabel("리뷰 수")
        ax.set_ylabel("")
        ax.legend(loc="lower right", fontsize=8)
        ax.set_title("게임별 감성 스택")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

def show_review_table(df: pd.DataFrame):
    st.subheader("리뷰 샘플")
    sf = st.multiselect("감성 필터", df["sentiment"].unique().tolist(),
                        default=df["sentiment"].unique().tolist(), key="main_sf")
    gf = st.multiselect("게임 필터", df["game_name"].unique().tolist(),
                        default=df["game_name"].unique().tolist()[:5], key="main_gf")
    filtered = df[df["sentiment"].isin(sf) & df["game_name"].isin(gf)]
    display_cols = [c for c in ["game_name", "review_text", "sentiment", "score", "reason"] if c in filtered.columns]
    st.dataframe(
        filtered[display_cols].head(100), use_container_width=True,
        column_config={
            "game_name": st.column_config.TextColumn("게임명", width="medium"),
            "review_text": st.column_config.TextColumn("리뷰", width="large"),
            "sentiment": st.column_config.TextColumn("감성", width="small"),
            "score": st.column_config.NumberColumn("확신도", format="%.2f", width="small"),
            "reason": st.column_config.TextColumn("이유", width="medium"),
        },
    )
    st.caption(f"표시: {len(filtered):,}개 / 전체: {len(df):,}개")

def _to_jsonl_records(df: pd.DataFrame) -> list:
    """앱 내부 컬럼명을 JSONL 표준 컬럼명으로 되돌려 저장용 레코드 생성."""
    out = []
    for row in df.to_dict(orient="records"):
        rec = {
            "appid": row.get("appid"),
            "game": row.get("game_name", row.get("game", "")),
            "genre": row.get("genre", ""),
            "lang": row.get("lang", row.get("language", "koreana")),
            "review": row.get("review_text", row.get("review", "")),
            "voted_up": row.get("voted_up"),
        }
        # 감성 분석 결과가 있으면 함께 저장
        for extra in ("sentiment", "score", "reason"):
            if extra in row:
                rec[extra] = row[extra]
        out.append(rec)
    return out

def show_save_buttons(df: pd.DataFrame, default_name: str, key_prefix: str):
    safe = "".join(c if c.isalnum() or c in " _-" else "_" for c in default_name).strip()
    filename = f"{safe}.jsonl"
    save_path = os.path.join("data", filename)
    jsonl_bytes = "\n".join(
        json.dumps(row, ensure_ascii=False) for row in _to_jsonl_records(df)
    ).encode("utf-8")
    b1, b2 = st.columns(2)
    with b1:
        st.download_button("📥 브라우저 다운로드", data=jsonl_bytes,
                           file_name=filename, mime="application/jsonl", key=f"{key_prefix}_dl")
    with b2:
        if st.button("💾 data 폴더에 저장", key=f"{key_prefix}_save"):
            os.makedirs("data", exist_ok=True)
            with open(save_path, "w", encoding="utf-8") as f:
                f.write("\n".join(json.dumps(row, ensure_ascii=False) for row in _to_jsonl_records(df)))
            st.success(f"저장 완료: `{save_path}` ({len(df):,}개 리뷰)")

# ════════════════════════════════════════════════════════════════════════════════
# 사이드바
# ════════════════════════════════════════════════════════════════════════════════
st.sidebar.header("⚙️ 설정")

# ── 감성 분석 모델 선택 ───────────────────────────────────────────────────────
st.sidebar.subheader("🤖 분석 모델")
model_choice = st.sidebar.radio(
    "모델",
    ["DistilBERT (다국어)", "Bi-LSTM (직접 학습)"],
    label_visibility="collapsed",
    key="model_choice",
)
model_choice_key = "Bi-LSTM" if "LSTM" in model_choice else "DistilBERT"

if model_choice_key == "Bi-LSTM":
    lstm_trained = os.path.exists(LSTM_MODEL_PATH) and os.path.exists(LSTM_VOCAB_PATH)
    lstm_in_session = "lstm_model" in st.session_state
    if lstm_trained or lstm_in_session:
        st.sidebar.success("✅ LSTM 모델 학습 완료 (사용 가능)")
    else:
        st.sidebar.warning("⚠️ 학습된 모델 없음 — 데이터 로드 후 학습해주세요")

st.sidebar.divider()


# ── 데이터 소스 ───────────────────────────────────────────────────────────────
st.sidebar.subheader("📁 데이터 소스")
data_source = st.sidebar.radio(
    "데이터 소스",
    ["📂 JSONL 불러오기", "🌐 실시간 크롤링"],
    label_visibility="collapsed",
)

df_raw = None

if data_source == "📂 JSONL 불러오기":
    # data 폴더의 jsonl/csv 파일 목록 자동 탐색
    _data_dir = "data"
    _local_files = []
    if os.path.isdir(_data_dir):
        _local_files = sorted(
            f for f in os.listdir(_data_dir)
            if f.endswith((".jsonl", ".json", ".csv"))
        )

    file_mode = st.sidebar.radio(
        "파일 선택 방식",
        ["📁 data 폴더에서 선택", "⬆️ 직접 업로드"],
        label_visibility="collapsed",
        key="file_mode",
    )

    if file_mode == "📁 data 폴더에서 선택":
        if _local_files:
            selected_file = st.sidebar.selectbox(
                "파일 선택", _local_files, key="local_file_sel"
            )
            selected_path = os.path.join(_data_dir, selected_file)
            st.sidebar.caption(f"`{selected_path}`")
            if st.sidebar.button("불러오기", key="load_local"):
                st.session_state["df_raw"] = load_jsonl(selected_path)
                st.session_state.pop("df_analyzed", None)
                st.sidebar.success(f"{len(st.session_state['df_raw']):,}개 로드 완료")
        else:
            st.sidebar.warning("data 폴더에 JSONL/CSV 파일이 없습니다.")
    else:
        uploaded = st.sidebar.file_uploader("JSONL / CSV 업로드", type=["jsonl", "json", "csv"])
        if uploaded and st.sidebar.button("불러오기", key="load_upload"):
            st.session_state["df_raw"] = load_jsonl(uploaded)
            st.session_state.pop("df_analyzed", None)
            st.sidebar.success(f"{len(st.session_state['df_raw']):,}개 로드 완료")

else:
    genre = st.sidebar.text_input("장르", "Action")
    n_games = st.sidebar.slider("게임 수", 1, 20, 3)
    n_reviews = st.sidebar.slider("게임당 리뷰 수", 10, 200, 30)
    if st.sidebar.button("크롤링 시작"):
        with st.spinner("Steam 크롤링 중..."):
            result = crawl_data(genre, n_games, n_reviews)
        if result.empty:
            st.sidebar.error("리뷰를 가져오지 못했습니다.")
        else:
            st.session_state["df_raw"] = result
            st.session_state.pop("df_analyzed", None)
            st.sidebar.success(f"{len(result):,}개 리뷰 수집 완료")

if "df_raw" in st.session_state:
    df_raw = st.session_state["df_raw"]

# ── 분석 실행 버튼 ────────────────────────────────────────────────────────────
run_btn = False
df_to_analyze = None

if df_raw is not None:
    st.sidebar.divider()
    st.sidebar.subheader("🎯 분석 대상 선택")

    has_game_col = "game_name" in df_raw.columns
    has_genre_col = "genre" in df_raw.columns

    # 장르 선택
    if has_genre_col:
        genres_sb = ["전체"] + sorted(df_raw["genre"].dropna().unique().tolist())
        sel_genre_sb = st.sidebar.selectbox("장르", genres_sb, key="sb_genre")
        df_genre_filtered = df_raw if sel_genre_sb == "전체" else df_raw[df_raw["genre"] == sel_genre_sb]
    else:
        sel_genre_sb = "전체"
        df_genre_filtered = df_raw

    # 게임 선택
    if has_game_col:
        games_sb = ["전체"] + sorted(df_genre_filtered["game_name"].dropna().unique().tolist())
        sel_game_sb = st.sidebar.selectbox("게임", games_sb, key="sb_game")
        if sel_game_sb == "전체":
            df_to_analyze = df_genre_filtered
        else:
            df_to_analyze = df_genre_filtered[df_genre_filtered["game_name"] == sel_game_sb]
    else:
        sel_game_sb = "전체"
        df_to_analyze = df_genre_filtered

    avail = len(df_to_analyze)
    st.sidebar.caption(f"선택된 리뷰: **{avail:,}개**")

    max_rows = st.sidebar.slider(
        "분석할 최대 리뷰 수",
        min_value=min(10, avail),
        max_value=avail,
        value=min(200, avail),
        step=10,
    )
    if model_choice_key == "Bi-LSTM":
        if st.sidebar.button("🏋️ LSTM 모델 학습", key="lstm_train_btn"):
            with st.spinner("Bi-LSTM 학습 중..."):
                ok = train_lstm(df_to_analyze if df_to_analyze is not None else df_raw)
            if ok:
                st.sidebar.success("✅ LSTM 학습 완료!")
                st.rerun()
    run_btn = st.sidebar.button("🔍 감성 분석 실행", type="primary")

# ════════════════════════════════════════════════════════════════════════════════
# 메인 영역
# ════════════════════════════════════════════════════════════════════════════════
if df_raw is None:
    st.info("왼쪽 사이드바에서 데이터 소스를 선택하고 데이터를 불러오세요.")
    st.stop()

tab_preview, tab_result, tab_validate = st.tabs(["📋 데이터 미리보기", "📊 감성 분석 결과", "🧪 모델 검증"])

if run_btn:
    with tab_result:
        df_analyzed = run_analysis(df_to_analyze, max_rows, model_choice_key)
        st.session_state["df_analyzed"] = df_analyzed
        model_label = "Bi-LSTM" if model_choice_key == "Bi-LSTM" else "DistilBERT 다국어"
        st.success(f"✅ {len(df_analyzed)}개 리뷰 감성 분석 완료! ({model_label})")

# ── 탭 1: 데이터 미리보기 ────────────────────────────────────────────────────
with tab_preview:
    if "df_analyzed" not in st.session_state:
        st.info("사이드바에서 '🔍 감성 분석 실행' 버튼을 눌러 분석을 시작하세요.")

    st.subheader(f"📋 로드된 데이터 ({len(df_raw):,}개 리뷰)")
    has_genre = "genre" in df_raw.columns and df_raw["genre"].notna().any()
    has_game  = "game_name" in df_raw.columns and df_raw["game_name"].notna().any()

    filter_col1, filter_col2, filter_col3 = st.columns([2, 2, 1])
    with filter_col1:
        if has_genre:
            genres = ["전체"] + sorted(df_raw["genre"].dropna().unique().tolist())
            sel_genre = st.selectbox("장르 필터", genres, key="preview_genre")
        else:
            sel_genre = "전체"
    with filter_col2:
        df_preview_base = df_raw if sel_genre == "전체" else df_raw[df_raw["genre"] == sel_genre]
        if has_game:
            games = ["전체"] + sorted(df_preview_base["game_name"].dropna().unique().tolist())
            sel_game = st.selectbox("게임 필터", games, key="preview_game")
        else:
            sel_game = "전체"
    with filter_col3:
        n_show = st.number_input("표시 행 수", min_value=10, max_value=5000, value=100, step=50, key="preview_n")

    df_preview = df_preview_base.copy()
    if sel_game != "전체" and has_game:
        df_preview = df_preview[df_preview["game_name"] == sel_game]

    s1, s2, s3 = st.columns(3)
    s1.metric("필터된 리뷰", f"{len(df_preview):,}")
    if has_game:
        s2.metric("게임 수", df_preview["game_name"].nunique())
    if has_genre:
        s3.metric("장르 수", df_preview["genre"].nunique())

    display_cols = [c for c in ["game_name", "genre", "review_text", "voted_up", "lang"] if c in df_preview.columns]
    st.dataframe(
        df_preview[display_cols].head(int(n_show)),
        use_container_width=True,
        column_config={
            "game_name":   st.column_config.TextColumn("게임명", width="medium"),
            "genre":       st.column_config.TextColumn("장르", width="small"),
            "review_text": st.column_config.TextColumn("리뷰", width="large"),
            "voted_up":    st.column_config.CheckboxColumn("추천", width="small"),
            "lang":        st.column_config.TextColumn("언어", width="small"),
        },
    )

# ── 탭 2: 감성 분석 결과 ─────────────────────────────────────────────────────
with tab_result:
    if "df_analyzed" not in st.session_state:
        st.info("사이드바에서 '🔍 감성 분석 실행' 버튼을 눌러 분석을 시작하세요.")
        st.stop()

df = st.session_state.get("df_analyzed")

with tab_result:
    if df is None:
        st.info("사이드바에서 '🔍 감성 분석 실행' 버튼을 눌러 분석을 시작하세요.")
    else:
        # ── 리뷰 직접 입력 분석 ───────────────────────────────────────────────
        with st.expander("✍️ 리뷰 직접 입력해서 감성 분석", expanded=False):
            input_text = st.text_area(
                "리뷰 입력",
                placeholder="분석할 리뷰를 입력하세요...\n예) 스토리가 너무 좋고 그래픽도 훌륭해요. 강추합니다!",
                height=120,
                key="manual_review_input",
            )
            if st.button("🔍 분석하기", key="manual_analyze_btn", type="primary"):
                if not input_text.strip():
                    st.warning("리뷰를 입력해주세요.")
                else:
                    with st.spinner("분석 중..."):
                        if model_choice_key == "Bi-LSTM":
                            results = analyze_with_lstm([input_text.strip()])
                        else:
                            results = analyze_with_hf([input_text.strip()])
                        r = results[0]
                    sentiment = r["sentiment"]
                    score = r["score"]
                    reason = r.get("reason", "")
                    color_map = {"긍정": "🟢", "부정": "🔴", "중립": "🟡"}
                    icon = color_map.get(sentiment, "⚪")
                    rc1, rc2 = st.columns(2)
                    rc1.metric("감성", f"{icon} {sentiment}")
                    rc2.metric("확신도", f"{score * 100:.1f}%")
                    if reason:
                        st.info(f"💬 {reason}")
                    bar_color = COLORS.get(sentiment, "#9E9E9E")
                    st.markdown(
                        f"""<div style="background:#eee;border-radius:8px;height:18px;width:100%;margin-top:4px">
                          <div style="background:{bar_color};width:{score*100:.0f}%;height:18px;border-radius:8px"></div>
                        </div><p style="text-align:right;font-size:12px;color:#888;margin:2px 0 0">확신도 {score*100:.1f}%</p>""",
                        unsafe_allow_html=True,
                    )

        st.subheader(f"📊 분석 결과 ({len(df):,}개 리뷰)")

        has_genre = "genre" in df.columns and df["genre"].notna().any()
        has_game  = "game_name" in df.columns and df["game_name"].notna().any()
        fc1, fc2, fc3 = st.columns([2, 2, 1])
        with fc1:
            if has_genre:
                genres = ["전체"] + sorted(df["genre"].dropna().unique().tolist())
                sel_genre = st.selectbox("장르 필터", genres, key="result_genre")
            else:
                sel_genre = "전체"
        with fc2:
            df_by_genre = df if sel_genre == "전체" else df[df["genre"] == sel_genre]
            if has_game:
                games = ["전체"] + sorted(df_by_genre["game_name"].dropna().unique().tolist())
                sel_game = st.selectbox("게임 필터", games, key="result_game")
            else:
                sel_game = "전체"
        with fc3:
            n_show_result = st.number_input("표시 행 수", min_value=10, max_value=5000,
                                            value=100, step=50, key="result_n")

        df_view = df_by_genre.copy()
        if sel_game != "전체" and has_game:
            df_view = df_view[df_view["game_name"] == sel_game]

        st.divider()
        counts = df_view["sentiment"].value_counts()
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("리뷰 수", f"{len(df_view):,}")
        m2.metric("긍정", f"{counts.get('긍정', 0):,}")
        m3.metric("부정", f"{counts.get('부정', 0):,}")
        m4.metric("중립", f"{counts.get('중립', 0):,}")
        m5.metric("긍정 비율", f"{(df_view['sentiment'] == '긍정').mean() * 100:.1f}%")

        ch1, ch2 = st.columns(2)
        with ch1:
            st.subheader("감성 분포")
            wedge_colors = [COLORS.get(s, "#BDBDBD") for s in counts.index]
            fig, ax = plt.subplots(figsize=(4, 4))
            ax.pie(counts.values, labels=counts.index, colors=wedge_colors,
                   autopct="%1.1f%%", startangle=90)
            title = sel_game if sel_game != "전체" else (sel_genre if sel_genre != "전체" else "전체")
            ax.set_title(f"{title} 감성 분포")
            st.pyplot(fig)
            plt.close(fig)
        with ch2:
            st.subheader("게임별 감성 분포")
            pivot = df_view.groupby(["game_name", "sentiment"]).size().unstack(fill_value=0)
            for c in ["긍정", "중립", "부정"]:
                if c not in pivot.columns:
                    pivot[c] = 0
            pivot = pivot[["긍정", "중립", "부정"]]
            fig, ax = plt.subplots(figsize=(6, max(3, len(pivot) * 0.5 + 1)))
            pivot.plot(kind="barh", stacked=True, ax=ax, color=["#4CAF50", "#9E9E9E", "#F44336"])
            ax.set_xlabel("리뷰 수")
            ax.set_ylabel("")
            ax.legend(loc="lower right", fontsize=8)
            ax.set_title("게임별 감성 스택")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        st.divider()
        st.subheader("🔤 단어 빈도 & 워드클라우드")
        wc_tab_all, wc_tab_pos, wc_tab_neg, wc_tab_neu = st.tabs(["전체", "긍정", "부정", "중립"])
        with wc_tab_all:
            w1, w2 = st.columns(2)
            with w1:
                st.markdown("**상위 단어 빈도**")
                show_word_freq_chart(df_view, sentiment=None, top_n=15, key_prefix="wf_all")
            with w2:
                st.markdown("**워드클라우드**")
                show_wordcloud(df_view, sentiment=None, key_prefix="wc_all")
        with wc_tab_pos:
            df_pos = df_view[df_view["sentiment"] == "긍정"]
            if df_pos.empty:
                st.info("긍정 리뷰가 없습니다.")
            else:
                w1, w2 = st.columns(2)
                with w1:
                    show_word_freq_chart(df_pos, sentiment="긍정", top_n=15, key_prefix="wf_pos")
                with w2:
                    show_wordcloud(df_pos, sentiment="긍정", key_prefix="wc_pos")
        with wc_tab_neg:
            df_neg = df_view[df_view["sentiment"] == "부정"]
            if df_neg.empty:
                st.info("부정 리뷰가 없습니다.")
            else:
                w1, w2 = st.columns(2)
                with w1:
                    show_word_freq_chart(df_neg, sentiment="부정", top_n=15, key_prefix="wf_neg")
                with w2:
                    show_wordcloud(df_neg, sentiment="부정", key_prefix="wc_neg")
        with wc_tab_neu:
            df_neu = df_view[df_view["sentiment"] == "중립"]
            if df_neu.empty:
                st.info("중립 리뷰가 없습니다.")
            else:
                w1, w2 = st.columns(2)
                with w1:
                    show_word_freq_chart(df_neu, sentiment="중립", top_n=15, key_prefix="wf_neu")
                with w2:
                    show_wordcloud(df_neu, sentiment="중립", key_prefix="wc_neu")

        st.divider()
        st.subheader("리뷰 테이블")
        sent_opts = df_view["sentiment"].unique().tolist()
        sent_sel = st.multiselect("감성 필터", sent_opts, default=sent_opts, key="result_sf")
        df_table = df_view[df_view["sentiment"].isin(sent_sel)]
        display_cols = [c for c in ["game_name", "genre", "review_text", "sentiment", "score", "reason"] if c in df_table.columns]
        st.dataframe(
            df_table[display_cols].head(int(n_show_result)),
            use_container_width=True,
            column_config={
                "game_name":   st.column_config.TextColumn("게임명", width="medium"),
                "genre":       st.column_config.TextColumn("장르", width="small"),
                "review_text": st.column_config.TextColumn("리뷰", width="large"),
                "sentiment":   st.column_config.TextColumn("감성", width="small"),
                "score":       st.column_config.NumberColumn("확신도", format="%.2f", width="small"),
                "reason":      st.column_config.TextColumn("이유", width="medium"),
            },
        )
        st.caption(f"표시: {min(len(df_table), int(n_show_result)):,}개 / 필터 결과: {len(df_table):,}개 / 전체: {len(df):,}개")
        st.divider()
        safe = "".join(c if c.isalnum() or c in " _-" else "_" for c in
                       (sel_game if sel_game != "전체" else sel_genre if sel_genre != "전체" else "steam_sentiment")).strip()
        show_save_buttons(df_table, f"{safe}_sentiment", key_prefix="result")

# ── 탭 3: 모델 검증 ──────────────────────────────────────────────────────────
with tab_validate:
    st.subheader("🧪 모델 검증")

    if df_raw is None or "voted_up" not in df_raw.columns:
        st.warning("voted_up 컬럼이 있는 데이터를 먼저 로드해주세요.")
    else:
        st.markdown("로드된 데이터의 `voted_up` 필드를 정답 레이블로 사용하여 모델 성능을 측정합니다.")

        vc1, vc2, vc3 = st.columns(3)
        with vc1:
            val_model = st.radio("검증 모델", ["DistilBERT (다국어)", "Bi-LSTM (직접 학습)"], key="val_model")
        with vc2:
            val_n = st.slider("검증 샘플 수", min_value=50, max_value=min(1000, len(df_raw)), value=min(200, len(df_raw)), step=50, key="val_n")
        with vc3:
            val_seed = st.number_input("랜덤 시드", min_value=0, max_value=999, value=42, step=1, key="val_seed")

        if st.button("▶️ 검증 실행", type="primary", key="val_run"):
            df_val = df_raw.dropna(subset=["voted_up", "review_text"])
            pos_v = df_val[df_val["voted_up"] == True]
            neg_v = df_val[df_val["voted_up"] == False]
            n_each = min(val_n // 2, len(pos_v), len(neg_v))
            df_val = pd.concat([
                pos_v.sample(n_each, random_state=int(val_seed)),
                neg_v.sample(n_each, random_state=int(val_seed)),
            ]).sample(frac=1, random_state=int(val_seed)).reset_index(drop=True)

            texts_v = df_val["review_text"].astype(str).tolist()
            true_labels = ["긍정" if v else "부정" for v in df_val["voted_up"]]

            with st.spinner("검증 중..."):
                if "LSTM" in val_model:
                    preds = analyze_with_lstm(texts_v)
                else:
                    preds = analyze_with_hf(texts_v)
            pred_labels = [p["sentiment"] for p in preds]
            # 중립 → 더 가까운 레이블로 처리 (정답은 긍/부 이진)
            pred_binary = ["긍정" if p in ("긍정", "중립") else "부정" for p in pred_labels]

            # 지표 계산
            total = len(true_labels)
            correct = sum(t == p for t, p in zip(true_labels, pred_binary))
            acc = correct / total

            tp = sum(t == "긍정" and p == "긍정" for t, p in zip(true_labels, pred_binary))
            fp = sum(t == "부정" and p == "긍정" for t, p in zip(true_labels, pred_binary))
            fn = sum(t == "긍정" and p == "부정" for t, p in zip(true_labels, pred_binary))
            tn = sum(t == "부정" and p == "부정" for t, p in zip(true_labels, pred_binary))

            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall    = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

            st.session_state["val_result"] = {
                "acc": acc, "precision": precision, "recall": recall, "f1": f1,
                "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                "true": true_labels, "pred": pred_binary, "pred_raw": pred_labels,
                "texts": texts_v, "total": total,
            }

        if "val_result" in st.session_state:
            vr = st.session_state["val_result"]
            st.divider()

            # 핵심 지표
            vm1, vm2, vm3, vm4 = st.columns(4)
            vm1.metric("정확도 (Accuracy)",  f"{vr['acc']*100:.1f}%")
            vm2.metric("정밀도 (Precision)", f"{vr['precision']*100:.1f}%")
            vm3.metric("재현율 (Recall)",    f"{vr['recall']*100:.1f}%")
            vm4.metric("F1 Score",           f"{vr['f1']*100:.1f}%")

            st.divider()
            vcol1, vcol2 = st.columns(2)

            # 혼동 행렬
            with vcol1:
                st.subheader("혼동 행렬 (Confusion Matrix)")
                tp, fp, fn, tn = vr["tp"], vr["fp"], vr["fn"], vr["tn"]
                fig, ax = plt.subplots(figsize=(4, 3))
                cm = [[tp, fn], [fp, tn]]
                im = ax.imshow(cm, cmap="Blues")
                ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
                ax.set_xticklabels(["긍정(예측)", "부정(예측)"])
                ax.set_yticklabels(["긍정(실제)", "부정(실제)"])
                for i in range(2):
                    for j in range(2):
                        ax.text(j, i, cm[i][j], ha="center", va="center",
                                color="white" if cm[i][j] > (tp + tn) / 4 else "black", fontsize=14)
                plt.colorbar(im, ax=ax)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

            # 지표 막대 차트
            with vcol2:
                st.subheader("성능 지표 요약")
                metrics = {"정확도": vr["acc"], "정밀도": vr["precision"],
                           "재현율": vr["recall"], "F1": vr["f1"]}
                fig, ax = plt.subplots(figsize=(4, 3))
                bars = ax.barh(list(metrics.keys()), list(metrics.values()),
                               color=["#4CAF50", "#2196F3", "#FF9800", "#9C27B0"])
                ax.set_xlim(0, 1)
                for bar, val in zip(bars, metrics.values()):
                    ax.text(val + 0.01, bar.get_y() + bar.get_height() / 2,
                            f"{val*100:.1f}%", va="center", fontsize=10)
                ax.set_xlabel("점수")
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

            # 오분류 샘플
            st.divider()
            st.subheader("❌ 오분류 샘플")
            wrong_idx = [i for i, (t, p) in enumerate(zip(vr["true"], vr["pred"])) if t != p]
            if wrong_idx:
                wrong_data = [{
                    "리뷰": vr["texts"][i][:120] + "..." if len(vr["texts"][i]) > 120 else vr["texts"][i],
                    "실제": vr["true"][i],
                    "예측": vr["pred_raw"][i],
                    "이진예측": vr["pred"][i],
                } for i in wrong_idx[:50]]
                st.dataframe(pd.DataFrame(wrong_data), use_container_width=True)
                st.caption(f"총 {len(wrong_idx)}개 오분류 / {vr['total']}개 중 (표시: 최대 50개)")
            else:
                st.success("오분류가 없습니다!")
