import base64, json, os, struct, sys, time, urllib.error, urllib.request, zlib

if len(sys.argv) < 2:
    sys.exit("usage: bench_vision.py <port> [model] [clip.mp4]")
port = sys.argv[1]
rest = sys.argv[2:]
clip = next((a for a in rest if a.endswith(".mp4")), None)
model = next((a for a in rest if a != clip), "glimmer_1_5")
SIZES = [(448, 448), (1024, 768), (4032, 3024)]


def chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


def png(width, height):
    salt = os.urandom(4)
    ramp = bytes((x * 256 // width + salt[c]) & 255 for x in range(width) for c in range(3))
    shift = [bytes((v + s) & 255 for v in range(256)) for s in range(256)]
    rows = b"".join(b"\0" + ramp.translate(shift[(y * 256 // height + salt[3]) & 255]) for y in range(height))
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(rows, 1)) + chunk(b"IEND", b"")


def part(kind, mime, data):
    return {"type": kind, kind: {"url": f"data:{mime};base64,{base64.b64encode(data).decode()}"}}


def ask(media, question):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": [media, {"type": "text", "text": question}]}],
        "max_tokens": 1,
        "temperature": 0,
        "reasoning_effort": "low",
        "chat_template_kwargs": {"reasoning_effort": "low"},
    }
    request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    start = time.time()
    with urllib.request.urlopen(request, timeout=1800) as response:
        usage = json.load(response)["usage"]
    return usage["prompt_tokens"], time.time() - start


ask(part("image_url", "image/png", png(224, 224)), "What is this?")
for width, height in SIZES:
    tokens, wall = ask(part("image_url", "image/png", png(width, height)), "Describe this image in one sentence.")
    print(f"image {width}x{height}: {tokens} prompt tokens, first token after {wall:.2f} s", flush=True)
if clip:
    data = open(clip, "rb").read()
    for kind in ("video_url", "input_video"):
        try:
            tokens, wall = ask(part(kind, "video/mp4", data), "Describe this video in one sentence.")
            print(f"video {os.path.basename(clip)}: {tokens} prompt tokens, first token after {wall:.2f} s", flush=True)
            break
        except urllib.error.HTTPError as error:
            refusal = error.read().decode(errors="ignore")[:200]
    else:
        print(f"video {os.path.basename(clip)}: refused ({refusal})", flush=True)
