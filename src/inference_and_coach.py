import os
import re
import librosa
import numpy as np
import torch
import ollama
from scipy.signal import butter, sosfiltfilt

try:
    from src.model import GuitarCRNN
except ImportError:
    from model import GuitarCRNN

# Ses ve Spektrogram Sabitleri (preprocess.py ve train.py ile birebir aynı)
SR = 22050
HOP_LENGTH = 512
N_BINS = 192
BINS_PER_OCTAVE = 24
SEQ_LEN = 128
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

STRING_NAMES = ["E (6. Tel - Kalin)", "A (5. Tel)", "D (4. Tel)", "G (3. Tel)", "B (2. Tel)", "e (1. Tel - Ince)"]
SHORT_STRINGS = ["E", "A", "D", "G", "B", "e"]
OPEN_MIDI = [40, 45, 50, 55, 59, 64]
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

_BAD_PHRASES = (
    "motorlu gitar",
    "ishal",
    "yay",
    "el bant",
    "sakinle tutun",
    "pause",
    "pauses",
    "continue",
    "bpm'",
    "metnonom",
)

_EN_TO_TR = {
    "pressure": "baskı",
    "evenly": "eşit",
    "subsequent": "sonraki",
    "pattern": "kalıp",
    "tempo": "hız",
    "chord": "akor",
    "fret": "perde",
    "string": "tel",
    "scale": "gam",
    "tone": "ton",
    "pause": "duraklama",
    "pauses": "duraklamalar",
    "continue": "devam et",
    "exercise": "egzersiz",
    "finger": "parmak",
    "metronome": "metronom",
    "clean": "temiz",
    "smooth": "akıcı",
}

_CJK_RE = re.compile(r"[\u3400-\u9fff\uf900-\ufaff]+")
_TIME_MATH_RE = re.compile(r"\[\s*\d+(?:\.\d+)?\s*(?:s|\+|-)[^\]]*\]")
_EN_WORD_RE = re.compile(
    r"\b(?:pause|pauses|continue|pressure|evenly|subsequent|pattern|tempo|chord|fret|string|scale|tone|finger|exercise|metronome)\b",
    re.IGNORECASE,
)
_NAME_PATTERN_RE = re.compile(
    r"\b(?:benim\s+adım|adım|ismim|ben)\s+([A-Za-zÇĞİÖŞÜçğıöşü]{2,25})",
    re.IGNORECASE,
)
_INVALID_NAME_WORDS = {"bir", "şey", "kötü", "iyi", "hoca", "öğrenci", "ogrenci", "burada", "hazır", "hazir"}


def run_crnn_short_recording_tuning(
    probs,
    rms,
    onset_env,
    conf_threshold=0.42,
    rms_ratio=0.04,
    onset_percentile=65,
):
    """
    GuitarCRNN olasılık çıktısı (T, 6, 21) üzerinden kısa ve net kayıtlar için
    daha hassas nota ve perde seçimi üretir.
    """
    rms_peak = float(np.max(rms)) if len(rms) > 0 else 0.0
    rms_floor = rms_peak * rms_ratio
    onset_thresh = float(np.percentile(onset_env, onset_percentile)) if len(onset_env) > 0 else 0.0

    selected_per_frame = []
    for t_idx in range(len(probs)):
        frame_rms = float(rms[t_idx]) if t_idx < len(rms) else rms_peak
        frame_onset = float(onset_env[t_idx]) if t_idx < len(onset_env) else 0.0

        if frame_rms < rms_floor:
            selected_per_frame.append(None)
            continue

        best_candidate = None
        for s_idx in range(6):
            fret_probs = probs[t_idx, s_idx, 1:]  # perde 0..19
            if len(fret_probs) == 0:
                continue
            max_p = float(np.max(fret_probs))
            fret_idx = int(np.argmax(fret_probs))  # 0..19
            if max_p >= conf_threshold:
                if best_candidate is None or max_p > best_candidate[2]:
                    best_candidate = (s_idx, fret_idx, max_p, frame_onset >= onset_thresh)

        selected_per_frame.append(best_candidate)

    return selected_per_frame


def midi_to_note_name(midi_num):
    note = NOTE_NAMES[midi_num % 12]
    octave = (midi_num // 12) - 1
    return f"{note}{octave}"


def clean_audio(y, sr=SR, cutoff=75.0):
    """
    75 Hz altındaki oda uğultusu / mikrofon dip sesini keser ve
    ses seviyesini normalize eder.
    """
    if len(y) == 0:
        return y
    sos = butter(4, cutoff, btype="highpass", fs=sr, output="sos")
    y_filtered = sosfiltfilt(sos, y)
    y_norm = librosa.util.normalize(y_filtered)
    return y_norm


def predict_in_chunks(model, cqt_norm, seq_len=SEQ_LEN, conf_threshold=0.58):
    """
    128-frame bloklar halinde tahmin alır; E-B tellerini 0.58'de korurken
    ince e telinin yüksek perdeleri için 0.48 eşiği uygular.
    """
    total_frames = cqt_norm.shape[0]
    all_preds = []
    all_probs = []

    # Tel sırası: [E, A, D, G, B, e] -> B teli 0.58'de sabit, sadece ince e teli 0.48
    string_thresholds = torch.tensor(
        [conf_threshold, conf_threshold, conf_threshold, conf_threshold, conf_threshold, 0.48],
        dtype=torch.float32,
        device=DEVICE,
    ).view(1, 1, 6)

    for start in range(0, total_frames, seq_len):
        chunk = cqt_norm[start:start + seq_len]
        orig_len = chunk.shape[0]

        if orig_len < seq_len:
            pad = np.zeros((seq_len - orig_len, cqt_norm.shape[1]), dtype=np.float32)
            chunk = np.vstack([chunk, pad])

        x_tensor = torch.tensor(chunk, dtype=torch.float32).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            logits = model(x_tensor)  # (1, seq_len, 6, 21)
            probs = torch.softmax(logits, dim=-1)
            max_probs, preds = torch.max(probs, dim=-1)

            preds = torch.where(max_probs >= string_thresholds, preds, torch.zeros_like(preds))
            all_preds.append(preds.squeeze(0).cpu().numpy()[:orig_len])
            all_probs.append(max_probs.squeeze(0).cpu().numpy()[:orig_len])

    if not all_preds:
        return np.zeros((0, 6), dtype=np.int64), np.zeros((0, 6), dtype=np.float32)
    return np.vstack(all_preds), np.vstack(all_probs)


def choose_best_position(midi_val, orig_s, last_pos, max_preferred_fret=12):
    """
    Verilen MIDI notası için modelin tahmin ettiği teli koruyarak
    elin önceki pozisyonuna en uyumlu (tel, perde) çiftini seçer.
    """
    best_s, best_fret, best_cost = None, None, float("inf")

    for s_idx, open_m in enumerate(OPEN_MIDI):
        fret = midi_val - open_m
        if not (0 <= fret <= 19):
            continue

        high_fret_penalty = 0.0
        if fret > max_preferred_fret:
            high_fret_penalty = (fret - max_preferred_fret) * 1.5

        if last_pos is None:
            cost = float(fret) + high_fret_penalty
        else:
            prev_s, prev_f = last_pos
            fret_dist = abs(fret - prev_f)
            string_dist = abs(s_idx - prev_s) * 1.5
            cost = fret_dist + string_dist + (fret * 0.1) + high_fret_penalty

        # CRNN kendi tel tahminini verdiyse (orig_s >= 0) onu güçlü biçimde koru
        if orig_s >= 0 and s_idx == orig_s:
            cost -= 2.5

        if cost < best_cost:
            best_cost = cost
            best_s, best_fret = s_idx, fret

    return best_s, best_fret


def predict_tab_from_audio(wav_path, model_path="models/best_crnn.pth", step_frames=12):
    """
    Ses dosyasından CRNN modeli ile 6 telli perde tahmini üretir;
    çift MIDI notalarını tekilleştirir, tekrarları bastırır ve el pozisyonunu takip eder.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model dosyasi bulunamadi: {model_path}")

    # 1. Sesi yükle, temizle, sondaki kısık tiz notaları kesmemek için top_db=28 kullan
    y, _ = librosa.load(wav_path, sr=SR)
    y = clean_audio(y, sr=SR, cutoff=75.0)
    y, _ = librosa.effects.trim(y, top_db=28)

    cqt = np.abs(librosa.cqt(
        y, sr=SR, hop_length=HOP_LENGTH,
        n_bins=N_BINS, bins_per_octave=BINS_PER_OCTAVE
    ))
    cqt_db = librosa.amplitude_to_db(cqt, ref=np.max)
    cqt_norm = ((cqt_db + 80.0) / 80.0).T

    onset_env = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP_LENGTH)
    onset_threshold = np.percentile(onset_env, 85) if len(onset_env) > 0 else 0.0

    # 2. Modeli yükle ve tahmin al
    model = GuitarCRNN(n_bins=N_BINS, num_strings=6, num_classes=21, hidden_size=128).to(DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.eval()

    preds, probs = predict_in_chunks(model, cqt_norm, seq_len=SEQ_LEN, conf_threshold=0.58)

    # Kısık çalınan yüksek perdelerin silinmemesi için RMS tabanını 0.04 tut
    rms = librosa.feature.rms(y=y, hop_length=HOP_LENGTH)[0]
    min_len = min(len(rms), len(preds))
    if min_len > 0 and np.max(rms) > 0:
        preds[:min_len][rms[:min_len] < (np.max(rms) * 0.04)] = 0

    # 3. Zaman adımlarını grupla, çift MIDI notalarını ele ve akıllı pozisyon seç
    tab_lines = {i: [] for i in range(6)}
    detected_events = []
    prev_class = [0] * 6
    last_written = {}  # {s_idx: (fret, step_idx)}
    last_pos = None

    step_idx = 0
    for start in range(0, preds.shape[0], step_frames):
        window = preds[start:start + step_frames]
        win_probs = probs[start:start + step_frames]
        win_len = len(window)
        if win_len == 0:
            continue

        win_onset = onset_env[start:start + win_len] if start < len(onset_env) else np.array([0.0])
        has_new_pluck = (np.max(win_onset) > onset_threshold) if len(win_onset) > 0 else False
        timestamp = round((start * HOP_LENGTH) / SR, 2)

        # Adım 3a: Tüm teller için en az 3 aktif kare şartını koru (2 karelik sıçramaları ele)
        candidates = {}
        for s_idx in range(6):
            col = window[:, s_idx]
            active_mask = col > 0
            if np.sum(active_mask) >= max(2, int(win_len * 0.25)):
                vals, counts = np.unique(col[active_mask], return_counts=True)
                dom_cls = int(vals[np.argmax(counts)])
                mean_conf = float(np.mean(win_probs[col == dom_cls, s_idx]))
                candidates[s_idx] = (dom_cls, mean_conf)

        # Adım 3b: Aynı MIDI notasını tekilleştir, harmonikleri ele ve pozisyon seç
        best_by_midi = {}
        for s_idx, (dom_cls, score) in candidates.items():
            midi_val = OPEN_MIDI[s_idx] + (dom_cls - 1)
            if midi_val not in best_by_midi or score > best_by_midi[midi_val][2]:
                best_by_midi[midi_val] = (s_idx, dom_cls, score)

        filtered_midi = {}
        for m_val, item in best_by_midi.items():
            is_harmonic = any(
                (m_val - other_m) in (7, 12, 19) and item[2] <= (other_item[2] + 0.05)
                for other_m, other_item in best_by_midi.items()
            )
            if not is_harmonic:
                filtered_midi[m_val] = item
        best_by_midi = filtered_midi

        final_step = {}
        for midi_val, (orig_s, _, _) in best_by_midi.items():
            best_s, best_fret = choose_best_position(midi_val, orig_s, last_pos)
            if best_s is not None:
                final_step[best_s] = best_fret + 1
                last_pos = (best_s, best_fret)

        # Adım 3c: Taba yaz
        step_notes = []
        for s_idx in range(6):
            dominant_class = final_step.get(s_idx, 0)

            if dominant_class == 0:
                tab_lines[s_idx].append("---")
            else:
                fret = dominant_class - 1
                prev_info = last_written.get(s_idx)
                is_recent_repeat = (
                    prev_info is not None
                    and prev_info[0] == fret
                    and (step_idx - prev_info[1]) <= 2
                )

                if (dominant_class == prev_class[s_idx] and not has_new_pluck) or is_recent_repeat:
                    tab_lines[s_idx].append("---")
                else:
                    cell = f"-{fret}-" if fret < 10 else f"{fret}-"
                    tab_lines[s_idx].append(cell)
                    last_written[s_idx] = (fret, step_idx)

                    note_name = midi_to_note_name(OPEN_MIDI[s_idx] + fret)
                    step_notes.append(f"{SHORT_STRINGS[s_idx]} teli {fret}. perde ({note_name})")

            prev_class[s_idx] = dominant_class

        if step_notes:
            detected_events.append(f"[{timestamp}s]: " + ", ".join(step_notes))
        step_idx += 1

    ascii_rows = []
    for s_idx in reversed(range(6)):
        row_str = f"{SHORT_STRINGS[s_idx]}|-" + "".join(tab_lines[s_idx][:120]) + "-|"
        ascii_rows.append(row_str)

    ascii_tab = "\n".join(ascii_rows)
    events_summary = "\n".join(detected_events[:45])

    return ascii_tab, events_summary


def predict_tab_with_basic_pitch(wav_path, step_sec=0.22):
    """
    Spotify Basic Pitch ile sesi MIDI notalarına çevirir,
    ardından Akıllı Pozisyon algoritmasıyla 6 telli ASCII tab üretir.
    """
    import tempfile
    import soundfile as sf
    from basic_pitch.inference import predict
    from basic_pitch import ICASSP_2022_MODEL_PATH

    y, _ = librosa.load(wav_path, sr=SR)
    y = clean_audio(y, sr=SR, cutoff=80.0)
    y, _ = librosa.effects.trim(y, top_db=24)

    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_clean:
        clean_wav_path = tmp_clean.name

    try:
        sf.write(clean_wav_path, y, SR)
        _, _, note_events = predict(
            clean_wav_path,
            ICASSP_2022_MODEL_PATH,
            onset_threshold=0.55,
            frame_threshold=0.40,
            minimum_note_length=80.0,
            minimum_frequency=80.0,
            maximum_frequency=1350.0,
        )
    finally:
        if os.path.exists(clean_wav_path):
            os.remove(clean_wav_path)

    if not note_events:
        empty_tab = "\n".join(f"{SHORT_STRINGS[s]}|-" + ("---" * 10) + "-|" for s in reversed(range(6)))
        return empty_tab, "Belirgin nota tespit edilemedi."

    note_events = sorted(note_events, key=lambda x: x[0])
    raw_guitar = [n for n in note_events if 40 <= int(n[2]) <= 83]

    if not raw_guitar:
        empty_tab = "\n".join(f"{SHORT_STRINGS[s]}|-" + ("---" * 10) + "-|" for s in reversed(range(6)))
        return empty_tab, "Gitar frekans aralığında nota bulunamadı."

    max_amp = max(float(n[3]) for n in raw_guitar)
    filtered_notes = [
        n for n in raw_guitar
        if float(n[3]) >= max_amp * 0.55 and (n[1] - n[0]) >= 0.095
    ]

    guitar_notes = []
    for _, n in enumerate(filtered_notes):
        s_t, e_t, pitch, amp, _ = n
        is_ghost = any(
            abs(s_t - other[0]) < 0.35
            and (int(other[2]) - int(pitch)) >= 12
            and float(amp) <= float(other[3]) * 0.85
            for other in filtered_notes
        )
        if not is_ghost:
            guitar_notes.append(n)

    if not guitar_notes:
        empty_tab = "\n".join(f"{SHORT_STRINGS[s]}|-" + ("---" * 10) + "-|" for s in reversed(range(6)))
        return empty_tab, "Belirgin gitar notası bulunamadı."

    t_start = guitar_notes[0][0]
    t_end = guitar_notes[-1][0]
    num_steps = min(120, int((t_end - t_start) / step_sec) + 2)

    grid = [{} for _ in range(num_steps)]
    for start_t, end_t, pitch, amp, _ in guitar_notes:
        idx = int(round((start_t - t_start) / step_sec))
        if 0 <= idx < num_steps:
            midi_val = int(pitch)
            if midi_val not in grid[idx] or amp > grid[idx][midi_val]:
                grid[idx][midi_val] = float(amp)

    tab_lines = {i: [] for i in range(6)}
    detected_events = []
    last_pos = None
    prev_step_frets = {}
    step_records = []

    for step_idx, notes_in_step in enumerate(grid):
        timestamp = round(t_start + step_idx * step_sec, 2)

        final_step = {}
        for midi_val in sorted(notes_in_step.keys()):
            best_s, best_fret = choose_best_position(midi_val, orig_s=-1, last_pos=last_pos)
            if best_s is not None and best_s not in final_step:
                final_step[best_s] = best_fret
                last_pos = (best_s, best_fret)

        active_this_step = {}
        for s_idx, fret in final_step.items():
            prev_info = prev_step_frets.get(s_idx)

            if prev_info is not None and prev_info[0] == fret and (timestamp - prev_info[1]) < 0.50:
                prev_step_frets[s_idx] = (fret, timestamp)
                continue

            active_this_step[s_idx] = fret
            prev_step_frets[s_idx] = (fret, timestamp)

        step_records.append((timestamp, active_this_step))

    for idx, (timestamp, active_map) in enumerate(step_records):
        prev_map = step_records[idx - 1][1] if idx > 0 else {}
        next_map = step_records[idx + 1][1] if idx + 1 < len(step_records) else {}

        step_notes = []
        for s_idx in range(6):
            if s_idx in active_map:
                fret = active_map[s_idx]

                is_mid_harmonic_glitch = (
                    s_idx in (2, 3)
                    and len(active_map) == 1
                    and s_idx not in prev_map
                    and s_idx not in next_map
                )
                if is_mid_harmonic_glitch:
                    tab_lines[s_idx].append("---")
                    continue

                cell = f"-{fret}-" if fret < 10 else f"{fret}-"
                tab_lines[s_idx].append(cell)
                note_name = midi_to_note_name(OPEN_MIDI[s_idx] + fret)
                step_notes.append(f"{SHORT_STRINGS[s_idx]} teli {fret}. perde ({note_name})")
            else:
                tab_lines[s_idx].append("---")

        if step_notes:
            detected_events.append(f"[{timestamp}s]: " + ", ".join(step_notes))

    ascii_rows = []
    for s_idx in reversed(range(6)):
        row_str = f"{SHORT_STRINGS[s_idx]}|-" + "".join(tab_lines[s_idx][:120]) + "-|"
        ascii_rows.append(row_str)

    return "\n".join(ascii_rows), "\n".join(detected_events[:45])


def _extract_user_name(chat_history, current_question=""):
    """
    Sohbet geçmişinden ve mevcut sorudan kullanıcının adını yakalar.
    """
    sources = []
    if chat_history:
        for m in chat_history:
            if m.get("role") == "user":
                txt = (m.get("content") or "").strip()
                if txt:
                    sources.append(txt)
    if current_question:
        sources.append(current_question.strip())

    detected = None
    for txt in sources:
        match = _NAME_PATTERN_RE.search(txt)
        if match:
            candidate = match.group(1).strip(".,!?").capitalize()
            if candidate.lower() not in _INVALID_NAME_WORDS:
                detected = candidate
    return detected


def _summarize_tab_facts(ascii_tab, events_summary):
    frets = []
    for ln in (ascii_tab or "").splitlines():
        if "|" not in ln:
            continue
        body = ln[3:-2] if ln.endswith("-|") else ln[3:]
        for i in range(0, len(body) - (len(body) % 3), 3):
            cell = body[i:i + 3].replace("-", "").strip()
            if cell.isdigit():
                frets.append(int(cell))

    note_count = len(frets)
    fret_range = f"{min(frets)}-{max(frets)}" if frets else "yok"
    lines = [l.strip() for l in (events_summary or "").splitlines() if l.strip()]
    sample_events = " | ".join(lines[:6]) if lines else "yok"
    return note_count, fret_range, sample_events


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


def _is_finger_exercise_question(user_question: str) -> bool:
    q = (user_question or "").lower()
    return any(k in q for k in ("parmak", "egzersiz", "drill", "çalışma", "calisma"))


def _default_finger_exercise(fret_range: str = "yok") -> str:
    range_note = f" ({fret_range} perde aralığı)" if fret_range and fret_range != "yok" else ""
    return (
        "1. Özet: Bu kayıt için geçişlerin temizliğine ve parmak kontrolüne odaklan.\n"
        f"2. Teknik Not: Sol elde 1=işaret, 2=orta, 3=yüzük, 4=serçe parmak düzenini koru{range_note}; telleri gereksiz kaldırma.\n"
        "3. Çalışma:\n"
        "- 60-70 BPM metronomla her notayı cızırtısız bas, temiz oturdukça +5 BPM artır.\n"
        "- Ardışık iki perde geçişini 3 dakika boyunca duraksamadan tekrar et."
    )


def _clean_coach_output(text: str, user_question: str = "", fret_range: str = "yok") -> str:
    raw = (text or "").strip()
    is_exercise = _is_finger_exercise_question(user_question)

    raw = _CJK_RE.sub("", raw)
    raw = _TIME_MATH_RE.sub("", raw)
    for en, tr in _EN_TO_TR.items():
        raw = re.sub(rf"\b{re.escape(en)}\b", tr, raw, flags=re.IGNORECASE)

    low = raw.lower()
    has_bad_bpm = ("120 bpm" in low) or ("120bpm" in low)
    has_time_leak = bool(re.search(r"\[\s*\d+(?:\.\d+)?s?\s*\]", raw)) or ("+" in raw and "s" in low)

    if (
        not raw
        or any(bad in low for bad in _BAD_PHRASES)
        or (is_exercise and (has_bad_bpm or has_time_leak or _EN_WORD_RE.search(raw)))
    ):
        q = (user_question or "").lower()
        if "şarkı" in q or "sarki" in q:
            return "Bu kayıt için net bir şarkı adı söylenemez; tel ve perde geçişlerini yavaş tempoda takip ederek ritim hissini oturtabilirsin."
        if is_exercise:
            return _default_finger_exercise(fret_range)
        return "Çaldığın kısmı sade bir dille takip et; önce geçişlerin temizliğine, sonra hızı kademeli artırmaya odaklan."

    seen = set()
    lines = []
    for ln in raw.splitlines():
        s = _EN_WORD_RE.sub("", ln).strip()
        if not s:
            continue
        key = "".join(ch for ch in s.lower() if ch.isalnum())[:60]
        if len(key) > 25 and key in seen:
            continue
        seen.add(key)
        lines.append(s)
    return "\n".join(lines[:10]) if lines else _default_finger_exercise(fret_range)


def ask_guitar_tutor(
    ascii_tab,
    events_summary,
    user_question=None,
    llm_model="llama3.2:3b",
    engine_label="GuitarCRNN",
    chat_history=None,
):
    q_low = (user_question or "").lower()
    user_name = _extract_user_name(chat_history, user_question or "")

    if any(k in q_low for k in ("adım ne", "adim ne", "ismim ne", "ben kimim")):
        if user_name:
            return f"Adın {user_name}."
        return "Henüz adını söylemedin; sohbete 'Ben Furkan' diye başlayabilirsin."

    if any(k in q_low for k in ("kaç nota", "kaç tane", "nota say", "kac nota", "kac tane")):
        return _answer_note_count_directly(ascii_tab, events_summary)

    note_count, fret_range, _ = _summarize_tab_facts(ascii_tab, events_summary)

    if _is_finger_exercise_question(user_question):
        return _default_finger_exercise(fret_range)

    history_lines = []
    if chat_history:
        for m in chat_history[-3:]:
            role = "Ogrenci" if m.get("role") == "user" else "Koc"
            txt = (m.get("content") or "").strip()
            if txt:
                history_lines.append(f"{role}: {txt[:180]}")
    history_block = ("\nGecmis:\n" + "\n".join(history_lines) + "\n") if history_lines else ""
    name_line = f"Ogrenci adi: {user_name}\n" if user_name else ""

    system_prompt = (
        "Sade ve net bir gitar calisma karti yaz. Sadece Turkce yaz, Ingilizce kelime veya "
        "zaman damgasi kullanma, hicbir cumleyi veya satiri tekrarlama. Agir muzik teorisi terimi kullanma; "
        "tel, perde, parmak ve metronom (BPM) diliyle kisa yaz. "
        "Verilen ozette olmayan gam, ton, akor, sarki adi veya BPM UYDURMA; emin degilsen 'Net ton cikmiyor' de. "
        "Tam 3 kisa bolum yaz:\n"
        "1. Ozet (1-2 cumle)\n"
        "2. Teknik Not (1-2 cumle)\n"
        "3. Calisma (tam 2 madde: 60-70 BPM yavas baslangic, temiz gecis)"
    )

    prompt_content = (
        f"{name_line}"
        f"Motor: {engine_label} | Nota sayisi: {note_count} | Perde araligi: {fret_range}\n"
        f"{history_block}"
        f"Soru: {user_question or 'Bu bolumu sade yorumla.'}"
    )

    try:
        resp = ollama.chat(
            model=llm_model,
            options={"temperature": 0.2, "repeat_penalty": 1.3, "num_predict": 220},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt_content},
            ],
        )
        return _clean_coach_output(resp["message"]["content"], user_question or "", fret_range)
    except Exception as e:
        return f"Koc baglantisi yok ({e}). Yerelde `ollama run {llm_model}` kontrol et."


if __name__ == "__main__":
    import glob
    sample_wavs = glob.glob("data/raw/audio_mono-mic/*.wav")
    if sample_wavs:
        test_file = sample_wavs[0]
        print(f"Test edilen dosya: {test_file}")
        tab, events = predict_tab_from_audio(test_file)
        print("\n--- URETILEN ASCII TAB ---")
        print(tab)
        print("\n--- TESPIT EDILEN NOTALAR ---")
        print(events)
