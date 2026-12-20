import json, subprocess, sys, time, urllib.request

args = [a for a in sys.argv[1:] if not a.startswith("--")]
if not args:
    sys.exit("usage: bench.py <port> [model] [--sample]")
port = args[0]
model = args[1] if len(args) > 1 else "glimmer_1_5"
sample = "--sample" in sys.argv
manual = subprocess.run("man less | col -bx", shell=True, capture_output=True, text=True, errors="ignore").stdout
text = "\n".join(" ".join(line.split()) for line in manual.splitlines() if line.strip())
if len(text) < 23000:
    sys.exit("could not read the manual page of less (man less)")
QUESTIONS = [
    ("tips", "Give me three practical tips for staying focused while studying at home."),
    ("glacier", "Explain how a glacier forms, step by step."),
    ("python", "Write a Python function that merges two sorted lists and explain its complexity."),
    ("french", "What were the main causes of the French Revolution?"),
    ("story", "Write a short story about a lighthouse keeper who finds a message in a bottle."),
    ("tcp", "Compare TCP and UDP in a table and say when to use each."),
]


def ask(prompt, max_tokens, seed=None):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "reasoning_effort": "low",
        "chat_template_kwargs": {"reasoning_effort": "low"},
    }
    body.update({"temperature": 0} if seed is None else {"temperature": 1.0, "top_p": 0.95, "top_k": 64, "seed": seed})
    request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    start = time.time()
    with urllib.request.urlopen(request, timeout=1800) as response:
        usage = json.load(response)["usage"]
    return usage, time.time() - start


ask("Say hello in five words.", 40)
for begin, end in [(0, 2500), (2500, 5000), (5000, 11000), (11000, 23000)]:
    usage, wall = ask("Summarize this manual page in one sentence:\n\n" + text[begin:end], 1)
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    print(f"prompt {usage['prompt_tokens']} tokens ({cached} cached): first token after {wall:.2f} s = {(usage['prompt_tokens'] - cached) / wall:.0f} tok/s", flush=True)
tokens = seconds = 0
for name, question in QUESTIONS:
    for seed in ([1, 2, 3, 4, 5] if sample else [None]):
        usage, wall = ask(question, 300, seed)
        tokens += usage["completion_tokens"]
        seconds += wall
        label = name if seed is None else f"{name} seed {seed}"
        print(f"answer {label}: {usage['completion_tokens']} tokens in {wall:.2f} s = {usage['completion_tokens'] / wall:.1f} tok/s", flush=True)
print(f"all answers: {tokens} tokens in {seconds:.1f} s = {tokens / seconds:.1f} tok/s")
