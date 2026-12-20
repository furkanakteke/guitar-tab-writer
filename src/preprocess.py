import os
import glob
import jams
import librosa
import numpy as np
from scipy.signal import butter, sosfiltfilt

SR = 22050
HOP_LENGTH = 512
N_BINS = 192
BINS_PER_OCTAVE = 24
NUM_STRINGS = 6
HPF_CUTOFF = 75.0
OPEN_STRING_MIDI = [40, 45, 50, 55, 59, 64]


def clean_audio_keep_alignment(y, sr=SR, cutoff=HPF_CUTOFF):
    """
    inference_and_coach.py ile aynı 75 Hz yüksek geçiren filtre + normalizasyon.
    .jams zaman etiketleri t=0.0'a hizalı olduğu için burada sessizlik kırpma YAPILMAZ.
    """
    if len(y) == 0:
        return y
    sos = butter(4, cutoff, btype="highpass", fs=sr, output="sos")
    return librosa.util.normalize(sosfiltfilt(sos, y))


def extract_cqt(wav_path):
    y, _ = librosa.load(wav_path, sr=SR)
    y = clean_audio_keep_alignment(y, sr=SR, cutoff=HPF_CUTOFF)
    cqt = np.abs(librosa.cqt(
        y, sr=SR, hop_length=HOP_LENGTH,
        n_bins=N_BINS, bins_per_octave=BINS_PER_OCTAVE,
    ))
    cqt_db = librosa.amplitude_to_db(cqt, ref=np.max)
    cqt_norm = np.clip((cqt_db + 80.0) / 80.0, 0.0, 1.0)
    return cqt_norm.T  # (Time_Frames, 192)


def parse_jams_labels(jams_path, num_frames):
    jam = jams.load(jams_path)
    labels = np.zeros((num_frames, NUM_STRINGS), dtype=np.int64)
    string_annots = jam.search(namespace="note_midi")

    for fallback_idx, annot in enumerate(string_annots):
        ds = str(getattr(annot.annotation_metadata, "data_source", "")).strip()
        string_idx = int(ds) if ds.isdigit() and 0 <= int(ds) < NUM_STRINGS else fallback_idx
        if string_idx >= NUM_STRINGS:
            continue
        open_midi = OPEN_STRING_MIDI[string_idx]

        for obs in annot:
            start_frame = max(0, int(librosa.time_to_frames(obs.time, sr=SR, hop_length=HOP_LENGTH)))
            end_frame = int(librosa.time_to_frames(obs.time + obs.duration, sr=SR, hop_length=HOP_LENGTH))
            end_frame = min(num_frames, max(start_frame + 1, end_frame))
            if start_frame >= num_frames:
                continue

            fret = int(round(obs.value - open_midi))
            if 0 <= fret <= 19:
                labels[start_frame:end_frame, string_idx] = fret + 1

    return labels


def process_dataset(audio_dir, annot_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    wav_files = sorted(glob.glob(os.path.join(audio_dir, "*.wav")))
    print(f"Toplam {len(wav_files)} ses dosyasi bulundu -> {out_dir}")

    processed = 0
    for idx, wav_path in enumerate(wav_files):
        base_name = os.path.basename(wav_path).replace("_mic.wav", "")
        jams_path = os.path.join(annot_dir, f"{base_name}.jams")
        if not os.path.exists(jams_path):
            continue

        cqt = extract_cqt(wav_path)
        labels = parse_jams_labels(jams_path, cqt.shape[0])

        np.savez_compressed(
            os.path.join(out_dir, f"{base_name}.npz"),
            x=cqt.astype(np.float32),
            y=labels,
        )
        processed += 1
        if processed % 20 == 0 or (idx + 1) == len(wav_files):
            print(f"Islenen dosya: {processed} ({idx + 1}/{len(wav_files)})")


if __name__ == "__main__":
    process_dataset("data/raw/audio_mono-mic", "data/raw/annotation", "data/processed_v2")
