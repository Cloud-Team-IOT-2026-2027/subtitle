"""
VidP - pod Subtitle
Génère les sous-titres d'une vidéo avec faster-whisper (CPU, int8).

Deux façons de l'utiliser :
  1) Test local, sans Redis ni Kubernetes :
       python worker.py --file ma_video.mp4            (langue détectée par whisper)
       python worker.py --file ma_video.mp4 --lang ja  (langue imposée)
     -> écrit ma_video.srt et ma_video.vtt à côté de la vidéo
  2) Mode pod (défaut) : attend des tâches dans la file Redis IN_QUEUE,
     écrit /data/jobs/<id>/subs.srt, subs.vtt et subs.json,
     puis passe la tâche à OUT_QUEUE.

La tâche reçue de LangIdent contient "lang" (ex. "ja", ou null si incertain) :
on la réutilise pour ne pas refaire la détection de langue.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import time

import numpy as np
from faster_whisper import WhisperModel, decode_audio
from faster_whisper.vad import VadOptions, get_speech_timestamps

# "small" comprend les paroles sur fond de musique et les langues comme le
# japonais ; "base" est plus rapide et économe mais se trompe beaucoup plus.
MODEL_NAME = os.getenv("WHISPER_MODEL", "small")
MODEL_DIR = os.getenv("MODEL_DIR", "models")  # /models dans Docker
DATA_DIR = os.getenv("DATA_DIR", "/data")
# "transcribe" : sous-titres dans la langue parlée
# "translate"  : sous-titres traduits en anglais (seule traduction que whisper sait faire)
TASK = os.getenv("SUBTITLE_TASK", "transcribe")
BEAM_SIZE = int(os.getenv("BEAM_SIZE", "5"))  # 1 = rapide/économe ; 5 = plus précis
# "true" : ne transcrit que ce que le détecteur de voix (VAD) reconnaît. Plus
# rapide, mais supprime les paroles couvertes par de la musique ou des bruitages.
VAD_FILTER = os.getenv("VAD_FILTER", "false").lower() == "true"
SAMPLE_RATE = 16000

# Lisibilité des sous-titres
MAX_CHARS = int(os.getenv("MAX_CHARS", "42"))      # langues avec espaces
MAX_CHARS_CJK = int(os.getenv("MAX_CHARS_CJK", "20"))  # japonais, chinois, coréen...
MAX_DURATION = float(os.getenv("MAX_DURATION", "6"))   # secondes max par sous-titre
NO_SPACE_LANGS = {"ja", "zh", "yue", "ko", "th", "lo", "km", "my", "bo"}

print(f"[subtitle] chargement du modèle {MODEL_NAME}...", flush=True)
model = WhisperModel(
    MODEL_NAME,
    device="cpu",
    compute_type="int8",
    cpu_threads=int(os.getenv("CPU_THREADS", "2")),
    download_root=MODEL_DIR,
)


# ---------------------------------------------------------------- audio
def load_audio(video_path: str):
    """Toute la piste audio en float32 16 kHz mono, ou None si pas de son.
    ffmpeg s'il est installé, sinon le décodeur fourni avec faster-whisper."""
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"vidéo introuvable : {video_path}")

    if shutil.which("ffmpeg"):
        cmd = ["ffmpeg", "-loglevel", "error", "-i", video_path, "-vn",
               "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "s16le", "-"]
        res = subprocess.run(cmd, capture_output=True)
        if res.returncode != 0 or len(res.stdout) < 2000:
            return None
        return np.frombuffer(res.stdout, np.int16).astype(np.float32) / 32768.0

    try:
        audio = decode_audio(video_path, sampling_rate=SAMPLE_RATE)
    except Exception:
        return None
    return audio if audio.size > 1000 else None


def has_speech(audio) -> bool:
    """Y a-t-il au moins un peu de voix ? Seuil bas : dans le doute, on transcrit."""
    return bool(get_speech_timestamps(audio, VadOptions(threshold=0.2)))


# ------------------------------------------------- phrases inventées
# Whisper invente parfois du texte dans les silences : génériques de
# sous-titrage appris pendant son entraînement, ou simples "...".
CREDITS = re.compile(r"amara\.org|sous-titr\w+ (réalisé|fait|par )|subtitl\w+ by ", re.I)


def drop_hallucinations(segments):
    for seg in segments:
        text = seg.text.strip()
        invented = (not re.search(r"\w", text)     # que de la ponctuation
                    or CREDITS.search(text)
                    or seg.avg_logprob < -1.0)      # whisper n'y croit pas lui-même
        if invented:
            print(f"  [{seg.start:7.1f}s] ignoré : {text}", flush=True)
        else:
            yield seg


# ---------------------------------------------------------- découpage
def build_cues(segments, lang: str):
    """Découpe le texte de whisper en sous-titres courts et lisibles, grâce
    aux horodatages mot par mot. Renvoie [(début, fin, texte), ...]."""
    max_chars = MAX_CHARS_CJK if lang in NO_SPACE_LANGS else MAX_CHARS
    cues, words = [], []

    def flush():
        if words:
            text = "".join(w.word for w in words).strip()
            if text:
                start, end = words[0].start, words[-1].end
                cues.append((start, max(end, start + 0.5), text))  # 0,5 s minimum
            words.clear()

    for seg in segments:
        print(f"  [{seg.start:7.1f}s] {seg.text.strip()}", flush=True)
        if not seg.words:  # sécurité : pas d'horodatage par mot
            flush()
            cues.append((seg.start, seg.end, seg.text.strip()))
            continue
        for w in seg.words:
            if words:
                length = len("".join(x.word for x in words + [w]).strip())
                too_long = length > max_chars
                too_slow = w.end - words[0].start > MAX_DURATION
                pause = w.start - words[-1].end > 0.8
                if too_long or too_slow or pause:
                    flush()
            words.append(w)
            if w.word.strip()[-1:] in ".?!。？！":  # fin de phrase
                flush()
        flush()  # un sous-titre ne chevauche jamais deux segments
    return cues


# ------------------------------------------------------------- formats
def ts(seconds: float, sep: str) -> str:
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def to_srt(cues) -> str:
    return "\n".join(f"{i}\n{ts(a, ',')} --> {ts(b, ',')}\n{t}\n"
                     for i, (a, b, t) in enumerate(cues, 1))


def to_vtt(cues) -> str:  # format lu par la balise <track> du navigateur
    return "WEBVTT\n\n" + "\n".join(f"{ts(a, '.')} --> {ts(b, '.')}\n{t}\n"
                                    for a, b, t in cues)


# ----------------------------------------------------------- traitement
def make_subtitles(video_path: str, lang=None) -> dict:
    start = time.time()
    audio = load_audio(video_path)
    if audio is None:
        return {"cues": [], "lang": lang, "reason": "pas de piste audio",
                "seconds": round(time.time() - start, 2)}

    if not has_speech(audio):
        return {"cues": [], "lang": lang, "reason": "aucune parole détectée",
                "seconds": round(time.time() - start, 2)}

    segments, info = model.transcribe(
        audio,
        language=lang,                     # None -> whisper détecte lui-même
        task=TASK,
        beam_size=BEAM_SIZE,
        vad_filter=VAD_FILTER,
        word_timestamps=True,              # pour découper proprement
        condition_on_previous_text=False,  # évite les phrases répétées en boucle
        hallucination_silence_threshold=2.0,
    )
    cues = build_cues(drop_hallucinations(segments), info.language)  # la transcription a lieu ici
    return {
        "cues": cues,
        "lang": info.language,
        "task": TASK,
        "audio_seconds": round(len(audio) / SAMPLE_RATE, 1),
        "seconds": round(time.time() - start, 2),
    }


def write_outputs(result: dict, base_path: str) -> dict:
    """Écrit base.srt, base.vtt et base.json ; renvoie les chemins."""
    cues = result["cues"]
    paths = {"srt": base_path + ".srt", "vtt": base_path + ".vtt",
             "json": base_path + ".json"}
    with open(paths["srt"], "w", encoding="utf-8") as f:
        f.write(to_srt(cues))
    with open(paths["vtt"], "w", encoding="utf-8") as f:
        f.write(to_vtt(cues))
    summary = {k: v for k, v in result.items() if k != "cues"}
    summary["n_subtitles"] = len(cues)
    summary["subtitles"] = [{"start": round(a, 2), "end": round(b, 2), "text": t}
                            for a, b, t in cues]
    with open(paths["json"], "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    return paths


def handle_job(job: dict) -> dict:
    result = make_subtitles(job["video"], job.get("lang"))
    out_dir = os.path.join(DATA_DIR, "jobs", str(job["id"]))
    os.makedirs(out_dir, exist_ok=True)
    paths = write_outputs(result, os.path.join(out_dir, "subs"))
    job["subtitles"] = {"srt": paths["srt"], "vtt": paths["vtt"]}
    job["subtitle_lang"] = result["lang"]
    job["n_subtitles"] = len(result["cues"])
    if not job.get("lang") and result["lang"]:
        job["lang_from_subtitle"] = result["lang"]  # langue trouvée par whisper ici
    return job


def run_worker():
    import redis
    r = redis.Redis(host=os.getenv("REDIS_HOST", "redis"),
                    port=int(os.getenv("REDIS_PORT", "6379")))
    in_q = os.getenv("IN_QUEUE", "subtitle")
    out_q = os.getenv("OUT_QUEUE", "downscale")
    print(f"[subtitle] prêt, j'écoute la file '{in_q}'", flush=True)

    while True:
        _, raw = r.brpop(in_q)
        job = json.loads(raw)
        try:
            job = handle_job(job)
            r.lpush(out_q, json.dumps(job))
            print(f"[subtitle] {job['id']}: {job['n_subtitles']} sous-titres "
                  f"({job['subtitle_lang']})", flush=True)
        except Exception as e:
            job["error"] = f"subtitle: {e}"
            r.lpush("errors", json.dumps(job))
            print(f"[subtitle] ERREUR {job.get('id')}: {e}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--file", help="tester sur une vidéo locale, sans Redis")
    p.add_argument("--lang", help="code langue (ja, fr, en...) ; sinon détection auto")
    args = p.parse_args()
    if args.file:
        res = make_subtitles(args.file, args.lang)
        paths = write_outputs(res, os.path.splitext(args.file)[0])
        print(f"\n{len(res['cues'])} sous-titres ({res['lang']}) en {res['seconds']} s")
        print("fichiers :", paths["srt"], "|", paths["vtt"], "|", paths["json"])
    else:
        run_worker()
