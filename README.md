# Pod Subtitle

Génère les sous-titres d'une vidéo avec faster-whisper (modèle `base`, CPU, int8).

- Entrée : la tâche envoyée par LangIdent dans la file Redis `subtitle`, par ex.
  `{"id": "t1", "video": "/data/input/test.mp4", "lang": "ja", "langue": "japonais"}`.
  Si `lang` vaut `null` (langue incertaine), whisper détecte la langue lui-même.
- Sortie, dans `/data/jobs/<id>/` :
  - `subs.srt` : format standard (VLC, lecteurs vidéo)
  - `subs.vtt` : format lu par le navigateur (`<track>` de la page web)
  - `subs.json` : la liste des sous-titres + infos (langue, durée de calcul)
- La tâche enrichie (`subtitles`, `subtitle_lang`, `n_subtitles`) part dans la file `downscale`.
- Vidéo sans son : fichiers vides, le pipeline continue.

Le texte est découpé en sous-titres courts grâce aux horodatages mot par mot :
42 caractères max (20 pour japonais, chinois, coréen), 6 s max, coupure aux
fins de phrase et aux pauses.

## 1. Test sur votre machine

```bash
pip install -r requirements.txt
python worker.py --file video.mp4 --lang ja   # langue imposée (plus rapide)
python worker.py --file video.mp4             # langue détectée par whisper
```
Les fichiers `video.srt`, `video.vtt` et `video.json` sont créés à côté de la vidéo.
Pour vérifier : ouvrez la vidéo dans VLC, il charge `video.srt` automatiquement.

## 2. Docker

```bash
docker build -t VOTRE_COMPTE/vidp-subtitle:1.0 .
docker push VOTRE_COMPTE/vidp-subtitle:1.0
```

## 3. Kubernetes

```bash
kubectl apply -f ../k8s/subtitle.yaml
kubectl exec deploy/redis -- redis-cli LPUSH subtitle '{"id":"t1","video":"/data/input/video.mp4","lang":"ja"}'
kubectl logs -f deploy/subtitle
```

## Réglages (variables d'environnement)

| Variable | Défaut | Rôle |
|---|---|---|
| `WHISPER_MODEL` | `base` | `small` : bien meilleur en japonais, environ 3x plus lent |
| `SUBTITLE_TASK` | `transcribe` | `translate` : sous-titres traduits en anglais |
| `BEAM_SIZE` | `1` | `5` : un peu plus précis, plus lent |
| `MAX_CHARS` / `MAX_CHARS_CJK` | `42` / `20` | longueur max d'un sous-titre |
| `MAX_DURATION` | `6` | durée max d'un sous-titre (s) |
| `CPU_THREADS` | `2` | threads CPU |
| `IN_QUEUE` / `OUT_QUEUE` | `subtitle` / `downscale` | files Redis |
