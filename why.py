"""What closed the queue in a run with known lengths, from the scheduler's trace. Usage: why.py mine/known trace.pkl     (a pickle runs code when it is opened: only open traces you made yourself)"""
import collections, glob, json, pickle, sys
CLIP = 4096                                                           # SGLang charges at most this many tokens per answer (SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION)
reqs = {x["i"]: x for f in glob.glob(sys.argv[1] + "/client.*.jsonl") for x in map(json.loads, open(f))}
E = []
with open(sys.argv[2], "rb") as f:
    while True:
        try: E += pickle.load(f)
        except EOFError: break
t0 = min(x["send"] for x in reqs.values()); E = sorted((e for e in E if e[0] in "QLFA" and (e[2] if e[0] == "L" else e[1]) >= t0 - 1), key=lambda e: e[2] if e[0] == "L" else e[1])
pool = max(e[5] + e[6] for e in E if e[0] == "A"); pool = max([pool] + [e[7] + e[8] for e in E if e[0] == "L"])
running, waiting, partly = {}, [], {}; closed = collections.Counter(); ins = collections.Counter(); fits = passes = charged = 0; free_when_closed = []
for e in E:
    if e[0] == "Q": waiting.append(e[2])
    elif e[0] == "F": running.pop(e[2], None)
    elif e[0] == "L":
        if e[4] == "DECODE":
            for i in running: running[i] += 1
        for i, lo, hi in e[6]:
            if i in waiting: waiting.remove(i)
            if hi >= reqs[i]["n_in"]: running[i] = 1; partly.pop(i, None)
            else: partly[i] = hi
    elif waiting:
        why, free, tried, admitted, last_in = e[2], e[5] + e[6], e[8], e[9], e[10]
        if why == "kv" and tried: closed["after letting a request in" if last_in else "by refusing the request"] += 1; ins[admitted] += 1
        if why != "kv" or (tried and admitted): continue              # below: passes that left the queue as it was
        left = [(reqs[i]["n_out"] - o, reqs[i]["n_in"] + o) for i, o in running.items() if reqs[i]["n_out"] > o]; h = reqs[waiting[0]]
        passes += 1; free_when_closed.append(free); charged += sum(min(x, CLIP) for x, _ in left) >= free
        run = sorted(left + [(h["n_out"], h["n_in"])] + [(reqs[i]["n_out"], reqs[i]["n_in"]) for i in partly])       # SGLang's projection: every answer runs to its end, fewest tokens left first
        peak = freed = 0
        for k, (x, held) in enumerate(run): peak = max(peak, (x + 1) * (len(run) - k) - freed); freed += held
        fits += h["n_in"] + 1 + sum(reqs[i]["n_in"] - p for i, p in partly.items()) + peak < free
n = sum(closed.values()); free_when_closed.sort()
print(f"the queue closed for lack of memory {n} times: " + ", ".join(f"{v} {k}" for k, v in closed.most_common()))
print("requests let in by the pass that closed it: " + ", ".join(f"{k}: {v} times" for k, v in sorted(ins.items())))
print(f"while it was closed ({passes} passes): {free_when_closed[len(free_when_closed) // 2] / pool:.0%} of the memory free (median); the first waiting request fits by SGLang's own projection in {fits / passes:.1%}; the full charge is at least the free memory in {charged / passes:.1%}")
