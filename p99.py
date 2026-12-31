"""p99 time to first token of each run folder. Usage: p99.py DIR [DIR ...]"""
import glob, json, sys
for d in sys.argv[1:]:
    r = [json.loads(l) for f in glob.glob(d + "/client.*.jsonl") for l in open(f)]
    bad = [x for x in r if x["err"] or x["first"] is None or x["got"] != x["n_out"]]; w = sorted(x["first"] - x["send"] for x in r if x["first"] is not None)
    k = (len(w) - 1) * .99; i = int(k); p99 = w[i] + (w[min(i + 1, len(w) - 1)] - w[i]) * (k - i)
    print(f"{d}: {len(r)} requests, {len(bad)} failed, p99 {p99:.1f} s, median {w[len(w) // 2]:.2f} s, over 10 s: {100 * sum(x > 10 for x in w) / len(w):.1f}%, longest {w[-1]:.1f} s")
