# mg15

mg15 runs **Muse Glimmer 1.5 30B** on Apple silicon Macs, faster than Meta's own engine, MLX and
llama.cpp.

No dependencies.

To try it:

```sh
cargo install mg15
mg15 chat
```

## Benchmarks

MacBook Pro M5 Pro, 48 GB. Same weights and same requests for every engine.

| | prompt (tok/s) | first token, 3,100-token prompt | generation (tok/s) |
|---|---|---|---|
| **mg15** | **811–844** | **3.6 s** | **29–63** |
| Meta `muse-inference` 0.1.0rc7 | 607–686 | 4.4 s | 22–45 |
| MLX (oMLX 0.8.7) | 475–525 | 5.9 s | 24–51 |
| llama.cpp 1.2.0 | 319–360 | 8.2 s | 20–39 |

Images and video, time to first token:

| | image 448×448 | image 1024×768 | image 4032×3024 | 30 s video |
|---|---|---|---|---|
| **mg15** | **0.5–0.6 s** | **1.9–2.0 s** | **9.2–9.9 s** | **15.4–15.8 s** |
| Meta `muse-inference` 0.1.0rc7 | 0.9 s | 3.1 s | 3.2 s, shrunk to ¼ | 60–61 s |
| MLX (oMLX 0.8.7) | 1.2–1.3 s | 3.1–3.8 s | 13.8–16.0 s | no video |
| llama.cpp b13550 | 1.3 s | 4.3–4.4 s | 22.4–22.6 s | 67–68 s |

Shrunk the same way (`--image-tokens 1024`), mg15 reads the large image in 2.3–2.5 s.

<details>
<summary>Run it yourself</summary>

```sh
# mg15, on Meta's unmodified weights
mg15 serve --original --port 8012
python3 tools/bench.py 8012

# Meta muse-inference
uv pip install muse-inference==0.1.0rc7
muse-inference pull glimmer_1_5
muse-inference serve --port 8011
python3 tools/bench.py 8011

# llama.cpp (brew install llama.cpp), both files from meta-models/Muse-Glimmer-1.5-30B-GGUF
llama-server -m Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --model-draft dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --spec-type draft-dflash --spec-draft-n-max 7 -ngld 999 -ngl 999 -fa on \
  -c 32768 -np 1 --port 8013
python3 tools/bench.py 8013

# MLX: oMLX 0.8.7 with Avifenesh/Muse-Glimmer-1.5-30B-INT4-MLX and
# Avifenesh/Muse-Glimmer-1.5-30B-INT4-assistant-MLX downloaded into ./mlx
mkdir -p omlx-data && cat > omlx-data/model_settings.json <<JSON
{"version": 4, "models": {
  "Muse-Glimmer-1.5-30B-INT4-MLX": {"dflash_enabled": true, "dflash_draft_quant_enabled": false,
    "dflash_draft_model": "$PWD/mlx/Muse-Glimmer-1.5-30B-INT4-assistant-MLX"},
  "Muse-Glimmer-1.5-30B-INT4-assistant-MLX": {"is_hidden": true}}}
JSON
omlx serve --model-dir mlx --base-path omlx-data --port 8014 --headless
python3 tools/bench.py 8014 Muse-Glimmer-1.5-30B-INT4-MLX

# images and video, against the same servers
# (Meta's first needs: muse-inference pull glimmer_1_5 --variant metal-int4-text-vision)
ffmpeg -f lavfi -i testsrc2=duration=30:size=1280x720:rate=30 -pix_fmt yuv420p clip.mp4
python3 tools/bench_vision.py 8012 clip.mp4
python3 tools/bench_vision.py 8011 clip.mp4
python3 tools/bench_vision.py 8014 Muse-Glimmer-1.5-30B-INT4-MLX clip.mp4
# llama.cpp: build b13550 or newer, started with
# --mmproj mmproj-Muse-Glimmer-1.5-30B-INT4.gguf --image-max-tokens 4096
python3 tools/bench_vision.py 8013 clip.mp4
```

</details>

## Use it

```sh
mg15 chat              # interactive chat
mg15 run "Explain how a glacier forms."
mg15 serve             # OpenAI-compatible server on http://127.0.0.1:8080/v1
```

The first run asks which weights you want and downloads them.

### Images and video

```sh
mg15 run --image photo.jpg "What is in this picture?"
mg15 run --video clip.mp4 "What happens in this clip?"
```

In chat, type `/image photo.jpg` or `/video clip.mp4`. The server takes OpenAI-style `image_url`
and `video_url` parts.

### Dev mode

```sh
git clone https://github.com/filippofinke/mg15 && cd mg15
cargo run --release -- chat
```
