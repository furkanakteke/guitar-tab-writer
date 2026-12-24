import os
import re
import subprocess
import tempfile
import imageio_ffmpeg
import streamlit as st

from src.inference_and_coach import (
    ask_guitar_tutor,
    predict_tab_from_audio,
    predict_tab_with_basic_pitch,
)

DEFAULT_STEP_FRAMES = 12
DEFAULT_COLS_PER_BLOCK = 36
DEFAULT_LLM_MODEL = "llama3.2:3b"

PRESET_QUESTIONS = [
    ("Parmak Egzersizi", "Bu geçişleri temiz ve akıcı çalmak için kısa bir metronom önerisi ver."),
    ("Sade Yorum", "Çaldığım bu kısmı sade bir dille yorumla; şimdi neye odaklanayım?"),
    ("Şarkı Bilgileri", "Bu kayıttaki perde ve tel hareketine göre olası tempo/ritim hissini ve hangi tarz parçaya benzediğini sade anlat; net şarkı adı uydurma."),
]

NAME_TRIGGERS = (
    "benim adım ne",
    "benim adim ne",
    "adım ne",
    "adim ne",
    "ismim ne",
    "ben kimim",
    "adımı söyle",
    "adimi soyle",
    "ismimi söyle",
    "ismimi soyle",
)

NAME_CAPTURE_RE = re.compile(
    r"(?:\b(?:benim\s+adım|benim\s+adim|adım|adim|ismim|ben)\s*:?\s*([A-Za-zÇĞİÖŞÜçğıöşü]{2,25})|\b([A-Za-zÇĞİÖŞÜçğıöşü]{2,25})\s+(?:benim\s+adım|benim\s+adim|ismim)\b)",
    re.IGNORECASE,
)
INVALID_NAME_WORDS = {
    "bir", "şey", "sey", "kötü", "kotu", "iyi", "hoca", "öğrenci",
    "ogrenci", "burada", "hazır", "hazir", "kimim", "ne",
}

OFF_TOPIC_KEYWORDS = (
    "menemen", "tarif", "yemek", "nasıl yapılır", "nasil yapilir",
    "futbol", "maç", "mac", "siyaset", "seçim", "secim",
    "dolar", "borsa", "kripto", "hava durumu", "film", "dizi",
)
GUITAR_CONTEXT_KEYWORDS = (
    "gitar", "tab", "nota", "perde", "tel", "akor", "gam", "ton",
    "bpm", "metronom", "ritim", "tempo", "parmak", "egzersiz",
    "geçiş", "gecis", "çal", "cal", "şarkı", "sarki", "kayıt", "kayit",
)
OFF_TOPIC_REPLY = (
    "Bunu anlayamadım; ben yalnızca yüklenen gitar kaydı, tablatür, "
    "perde/tel geçişleri ve çalışma temposu hakkında yardımcı olabilirim."
)


def _is_off_topic_question(question: str) -> bool:
    q = (question or "").lower().strip()
    if not q:
        return False
    if any(k in q for k in GUITAR_CONTEXT_KEYWORDS):
        return False
    return any(k in q for k in OFF_TOPIC_KEYWORDS)


def extract_name_from_text(text: str):
    if not text:
        return None
    match = NAME_CAPTURE_RE.search(text)
    if not match:
        return None
    candidate = (match.group(1) or match.group(2) or "").strip(".,!?").capitalize()
    if not candidate or candidate.lower() in INVALID_NAME_WORDS:
        return None
    return candidate


def resolve_crnn_path() -> str:
    for p in ("models/best_crnn.pth", "models/best_crnn_v2.pth"):
        if os.path.exists(p):
            return p
    return "models/best_crnn.pth"


def format_tab_blocks(ascii_tab: str, cols_per_block: int = DEFAULT_COLS_PER_BLOCK) -> str:
    lines = [ln.rstrip() for ln in ascii_tab.strip().splitlines() if "|" in ln]
    if len(lines) != 6:
        return ascii_tab
    prefixes = [l[:3] for l in lines]
    bodies = [l[3:-2] if l.endswith("-|") else l[3:] for l in lines]
    total_len = max((len(b) for b in bodies), default=0)
    if total_len == 0:
        return ascii_tab
    step = max(12, cols_per_block - (cols_per_block % 3))
    blocks = []
    for s in range(0, total_len, step):
        rows = [f"{prefixes[i]}{bodies[i][s:s + step]}-|" for i in range(6) if bodies[i][s:s + step]]
        if rows:
            blocks.append("\n".join(rows))
    return "\n\n".join(blocks) or ascii_tab


def count_detected_notes(ascii_tab: str) -> int:
    if not ascii_tab:
        return 0
    lines = [ln.rstrip() for ln in ascii_tab.strip().splitlines() if "|" in ln]
    if len(lines) != 6:
        return 0
    total = 0
    for ln in lines:
        body = ln[3:-2] if ln.endswith("-|") else ln[3:]
        for i in range(0, len(body) - (len(body) % 3), 3):
            if body[i:i + 3].replace("-", "").strip().isdigit():
                total += 1
    return total


def _answer_note_count_directly(ascii_tab, events_summary):
    frets = []
    for ln in (ascii_tab or "").splitlines():
        if "|" not in ln:
            continue
        body = ln[3:-2] if ln.endswith("-|") else ln[3:]
        for i in range(0, len(body) - (len(body) % 3), 3):
            cell = body[i:i + 3].replace("-", "").strip()
            if cell.isdigit():
                frets.append(int(cell))

    note_names = []
    for ln in (events_summary or "").splitlines():
        if "(" in ln and ")" in ln:
            for part in ln.split("(")[1:]:
                n = part.split(")")[0].strip()
                if n:
                    note_names.append(n)

    unique_notes = sorted(set(note_names))
    if not frets:
        return "Tabda basılı perde tespit edilmedi (0 nota)."

    msg = f"Tabda {len(frets)} basılı perde hücresi var (perde aralığı: {min(frets)}–{max(frets)})."
    if unique_notes:
        msg += f" Zaman çizelgesinde geçen farklı notalar: {', '.join(unique_notes[:12])}."
    return msg


def call_tutor_safe(ascii_tab, events_summary, user_question, engine_label, chat_history=None):
    q_low = (user_question or "").lower()

    captured_name = extract_name_from_text(user_question or "")
    if captured_name:
        st.session_state.user_name = captured_name

    if any(k in q_low for k in NAME_TRIGGERS):
        saved_name = st.session_state.get("user_name")
        if not saved_name and chat_history:
            for m in chat_history:
                if m.get("role") == "user":
                    found = extract_name_from_text(m.get("content") or "")
                    if found:
                        saved_name = found
                        st.session_state.user_name = found
        if saved_name:
            return f"Adın {saved_name}."
        return "Henüz adını söylemedin; sohbete 'Ben ...' diyerek başlayabilirsin."

    if any(k in q_low for k in ("kaç nota", "kaç tane", "nota say", "kac nota", "kac tane")):
        return _answer_note_count_directly(ascii_tab, events_summary)

    if _is_off_topic_question(user_question):
        return OFF_TOPIC_REPLY

    enriched_history = [
        m for m in (chat_history or [])
        if not (m.get("role") == "user" and _is_off_topic_question(m.get("content") or ""))
        and not (m.get("role") == "assistant" and (m.get("content") or "").strip() == OFF_TOPIC_REPLY)
    ]
    saved_name = st.session_state.get("user_name")
    if saved_name and not any(
        m.get("role") == "user" and extract_name_from_text(m.get("content") or "")
        for m in enriched_history
    ):
        enriched_history.insert(0, {"role": "user", "content": f"Benim adım {saved_name}."})

    try:
        return ask_guitar_tutor(
            ascii_tab,
            events_summary,
            user_question=user_question,
            llm_model=DEFAULT_LLM_MODEL,
            engine_label=engine_label,
            chat_history=enriched_history,
        )
    except TypeError:
        return ask_guitar_tutor(
            ascii_tab,
            events_summary,
            user_question=user_question,
            llm_model=DEFAULT_LLM_MODEL,
        )


st.set_page_config(
    page_title="AI Gitar Eğitmeni & Tab Çıkarıcı",
    page_icon="🎸",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    [data-testid="stSidebar"], [data-testid="collapsedControl"] { display: none !important; }
    .stApp {
        background:
            radial-gradient(circle at 14% 10%, rgba(217, 119, 6, 0.22), transparent 38%),
            radial-gradient(circle at 86% 16%, rgba(190, 24, 93, 0.14), transparent 40%),
            linear-gradient(180deg, #120e0c 0%, #1a1312 55%, #0f0d10 100%);
    }
    .hero-card, .panel-card {
        background: rgba(28, 21, 20, 0.84);
        border: 1px solid rgba(251, 191, 36, 0.18);
        border-radius: 16px;
        padding: 16px 20px;
        margin-bottom: 14px;
    }
    .hero-badge {
        display: inline-block;
        font-size: 0.78rem;
        font-weight: 600;
        color: #fcd34d;
        background: rgba(217, 119, 6, 0.18);
        border: 1px solid rgba(251, 191, 36, 0.36);
        padding: 3px 10px;
        border-radius: 999px;
        margin-bottom: 8px;
    }
    .hero-title { font-size: 1.8rem; font-weight: 750; margin: 0; color: #fafaf9; }
    .hero-sub { color: #d6d3d1; margin: 6px 0 0 0; font-size: 0.95rem; }
    .guitar-tab-box pre {
        font-size: 1.04rem !important;
        line-height: 1.42 !important;
        background: #0d0908 !important;
        border: 1px solid rgba(251, 191, 36, 0.28) !important;
        border-radius: 12px !important;
    }
    div[data-testid="stMetric"] {
        background: rgba(28, 21, 20, 0.78);
        border: 1px solid rgba(251, 191, 36, 0.16);
        border-radius: 14px;
        padding: 10px 14px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

for k, v in [
    ("ascii_tab", None),
    ("events_summary", None),
    ("last_engine", "GuitarCRNN"),
    ("messages", []),
    ("user_name", None),
]:
    if k not in st.session_state:
        st.session_state[k] = v

st.markdown(
    """
    <div class="hero-card">
        <div class="hero-badge">CQT • 6×21 CRNN + Hibrit Yedek + Koç Sohbet</div>
        <h1 class="hero-title">🎸 Multimodal AI Gitar Eğitmeni & Tab Çıkarıcı</h1>
        <p class="hero-sub">Kayıt veya MP4 videodan 6 telli tab çıkar, zaman çizelgesini gör ve hazır kartlar ya da sohbetle koçtan destek al.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

m1, m2, m3 = st.columns(3)
m1.metric("Motor", st.session_state.last_engine)
m2.metric("Tespit Edilen Nota", count_detected_notes(st.session_state.ascii_tab))
m3.metric("Koç", "Sohbet")

col_l, col_r = st.columns([1.15, 0.95], gap="large")

with col_l:
    st.markdown('<div class="panel-card">', unsafe_allow_html=True)
    st.subheader("1. Kayıt Yükleme & Tab Çıktısı")
    engine_mode = st.radio(
        "Mod Seçimi",
        ["Özel Model (GuitarCRNN)", "Hibrit Yedek (Basic Pitch + Pozisyon)"],
        horizontal=True,
    )
    run_coach = st.checkbox("Çıkarım sonrası otomatik koç özeti üret", value=False)
    uploaded_file = st.file_uploader(
        "Gitar kaydı veya video (.wav, .mp3, .mp4, .m4a, .ogg)",
        type=["wav", "mp3", "mp4", "m4a", "ogg"],
    )

    if uploaded_file is not None:
        raw_bytes = uploaded_file.getvalue()
        ext = os.path.splitext(uploaded_file.name)[1].lower() or ".wav"
        if ext == ".mp4":
            st.video(raw_bytes)
        else:
            st.audio(raw_bytes, format=uploaded_file.type or "audio/wav")

        c1, c2 = st.columns([3, 1])
        with c1:
            run_clicked = st.button("🎵 Tab Çıkar ve Analiz Et", type="primary", use_container_width=True)
        with c2:
            if st.button("Sıfırla", use_container_width=True):
                st.session_state.ascii_tab = None
                st.session_state.events_summary = None
                st.session_state.messages = []
                st.session_state.user_name = None
                st.rerun()

        if run_clicked:
            use_hybrid = engine_mode.startswith("Hibrit")
            crnn_path = resolve_crnn_path()
            if not use_hybrid and not os.path.exists(crnn_path):
                st.error(f"Model dosyası bulunamadı: `{crnn_path}`")
            else:
                cleanup = set()
                try:
                    with st.spinner("Ses hazırlanıyor ve tab çıkarılıyor..."):
                        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
                            tmp.write(raw_bytes)
                            tmp_path = tmp.name
                        cleanup.add(tmp_path)

                        wav_path = tmp_path
                        if ext in [".mp4", ".m4a", ".mp3", ".ogg"]:
                            wav_path = tmp_path + ".wav"
                            cleanup.add(wav_path)
                            subprocess.run(
                                [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-i", tmp_path, "-vn", "-ac", "1", "-ar", "22050", wav_path],
                                stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL,
                                check=True,
                            )

                        if use_hybrid:
                            tab, events = predict_tab_with_basic_pitch(wav_path)
                            st.session_state.last_engine = "Basic Pitch (Yedek)"
                        else:
                            tab, events = predict_tab_from_audio(
                                wav_path,
                                model_path=crnn_path,
                                step_frames=DEFAULT_STEP_FRAMES,
                            )
                            st.session_state.last_engine = "GuitarCRNN"

                    st.session_state.ascii_tab = tab
                    st.session_state.events_summary = events
                    st.session_state.messages = []

                    if run_coach:
                        with st.spinner("Koç ilk analizi hazırlıyor..."):
                            reply = call_tutor_safe(
                                tab,
                                events,
                                PRESET_QUESTIONS[1][1],
                                st.session_state.last_engine,
                                chat_history=[],
                            )
                            st.session_state.messages.append({"role": "assistant", "content": reply})
                except subprocess.CalledProcessError:
                    st.error("Dosyadan ses ayıklanamadı.")
                except Exception as exc:
                    st.error(f"Hata: {exc}")
                finally:
                    for p in cleanup:
                        if p and os.path.exists(p):
                            try:
                                os.remove(p)
                            except OSError:
                                pass

    if st.session_state.ascii_tab:
        st.markdown("#### Tab")
        st.markdown('<div class="guitar-tab-box">', unsafe_allow_html=True)
        st.code(format_tab_blocks(st.session_state.ascii_tab, DEFAULT_COLS_PER_BLOCK), language="text")
        st.markdown("</div>", unsafe_allow_html=True)
        st.download_button(
            "⬇️ Tabı .txt Olarak İndir",
            data=st.session_state.ascii_tab,
            file_name="guitar_tab.txt",
            mime="text/plain",
            use_container_width=True,
        )
        with st.expander("🔍 Zaman Çizelgesi & Notalar", expanded=False):
            st.text(st.session_state.events_summary or "Nota bulunamadı.")
    st.markdown("</div>", unsafe_allow_html=True)

with col_r:
    st.markdown('<div class="panel-card">', unsafe_allow_html=True)
    hdr, clr = st.columns([3, 1])
    with hdr:
        st.subheader("2. AI Gitar Koçu")
    with clr:
        if st.session_state.messages and st.button("Temizle", use_container_width=True):
            st.session_state.messages = []
            st.session_state.user_name = None
            st.rerun()

    if not st.session_state.ascii_tab:
        st.info("Sol panelden bir kayıt veya MP4 yükleyip **Tab Çıkar ve Analiz Et** butonuna bas.")
    else:
        preset_cols = st.columns(3)
        selected_question = None
        for idx, (label, question_text) in enumerate(PRESET_QUESTIONS):
            if preset_cols[idx].button(label, key=f"preset_{idx}", use_container_width=True):
                selected_question = question_text

        typed_question = st.chat_input("Metronom, tel/perde veya geçiş hakkında sor...")
        active_question = selected_question or typed_question

        if active_question:
            st.session_state.messages.append({"role": "user", "content": active_question})
            with st.spinner("Koç yanıtlıyor..."):
                reply = call_tutor_safe(
                    st.session_state.ascii_tab,
                    st.session_state.events_summary,
                    active_question,
                    st.session_state.last_engine,
                    chat_history=st.session_state.messages[:-1],
                )
            st.session_state.messages.append({"role": "assistant", "content": reply})

        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
    st.markdown("</div>", unsafe_allow_html=True)
