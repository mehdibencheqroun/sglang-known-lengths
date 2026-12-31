"""The request list: 80% chat, 20% long reasoning answers, Poisson arrivals with a mean gap of 1 (the client divides by the rate). Prompts are random token ids."""
import json, os, random
MAX_OUT, MAX_IN = 8192, 32768

def mixed(run, n, reasoning=0.2):
    d = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "lengths.json"))); rng = random.Random(1000 + run); t = 0.0; out = []
    for i in range(n):
        t += rng.expovariate(1.0)
        a, b = rng.choice(d["reasoning"] if rng.random() < reasoning else d["chat"])
        out.append(dict(i=i, u=t, n_in=min(a, MAX_IN), n_out=max(2, min(b, MAX_OUT)), seed=rng.getrandbits(48)))
    return out

def tokens(r):
    g = random.Random(r["seed"]); return [g.randrange(1000, 100000) for _ in range(r["n_in"])]

BUILD = dict(mixed=mixed)
