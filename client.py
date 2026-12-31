"""Open-loop client: sends each request at its scheduled time, whatever the server is doing.
Usage: client.py --workload mixed --run 1 --n 2000 --rate 8 --out DIR [--procs 4] [--url http://127.0.0.1:30000]"""
import argparse, asyncio, json, multiprocessing as mp, os, re, time
import workloads
KEEP = 3                      # seconds an idle connection may be reused. SGLang closes them after 5; aiohttp's default is 15
now = time.monotonic          # one clock for every process on the host

def params(r, exact):
    """exact: what SGLang's own benchmark tool sends to /generate (traffic_requests.py, async_request_sglang_generate): the true length as the limit, and ignore_eos."""
    return dict(max_new_tokens=r["n_out"], temperature=0, ignore_eos=True) if exact else dict(max_new_tokens=workloads.MAX_OUT, temperature=0)

async def one(session, url, r, body, t0, rate, res, partial):
    due = t0 + r["u"] / rate
    await asyncio.sleep(max(0, due - now()))
    send = now(); first = last = None; gap = 0.0; chunks = 0; tail = b""; err = None
    try:
        async with session.post(url + "/generate", data=body, headers={"Content-Type": "application/json"}) as resp:
            if resp.status != 200: err = f"http {resp.status}"
            async for c in resp.content.iter_any():
                t = now()
                if first is None: first = t
                else: gap = max(gap, t - last)
                last = t; chunks += 1; tail = (tail + c)[-3000:]
    except Exception as e: err = repr(e)[:120]
    m = re.findall(rb'"completion_tokens":\s*(\d+)', tail)
    res.append(dict(i=r["i"], n_in=r["n_in"], n_out=r["n_out"], due=due, send=send, first=first, last=last, gap=gap, chunks=chunks,
                    got=int(m[-1]) if m else None, err=err)); partial.write(json.dumps(res[-1]) + "\n")      # so a lost pod does not lose the run

def worker(k, a, t0, ready):
    import aiohttp
    reqs = [r for r in workloads.BUILD[a.workload](a.run, a.n) if r["i"] % a.procs == k]
    bodies = [json.dumps(dict(input_ids=workloads.tokens(r), rid=f"{a.tag}-{r['i']}-{r['n_out']}", stream=True,
              sampling_params=params(r, a.exact))).encode() for r in reqs]
    ready.put(k)
    while t0.value == 0: time.sleep(.01)
    async def main():
        res = []
        partial = open(f"{a.out}/partial.{k}.jsonl", "w", buffering=1)
        async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0, keepalive_timeout=KEEP), timeout=aiohttp.ClientTimeout(total=None), read_bufsize=2**20) as s:
            await asyncio.gather(*(one(s, a.url, r, b, t0.value, a.rate, res, partial) for r, b in zip(reqs, bodies)))
        with open(f"{a.out}/client.{k}.jsonl", "w") as f: f.writelines(json.dumps(x) + "\n" for x in res)
        partial.close(); os.remove(partial.name)
    asyncio.run(main())

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workload", required=True); p.add_argument("--run", type=int, required=True); p.add_argument("--n", type=int, required=True)
    p.add_argument("--rate", type=float, required=True); p.add_argument("--out", required=True); p.add_argument("--procs", type=int, default=4)
    p.add_argument("--url", default="http://127.0.0.1:30000"); p.add_argument("--tag", default="r"); p.add_argument("--exact", action="store_true"); a = p.parse_args()
    os.makedirs(a.out, exist_ok=True); json.dump(vars(a), open(a.out + "/client_args.json", "w"))
    ctx = mp.get_context("fork" if os.uname().sysname == "Linux" else "spawn"); t0 = ctx.Value("d", 0.0); ready = ctx.Queue()
    ps = [ctx.Process(target=worker, args=(k, a, t0, ready)) for k in range(a.procs)]; [x.start() for x in ps]; [ready.get() for _ in ps]
    t0.value = now() + 1; [x.join() for x in ps]
    rows = [json.loads(l) for k in range(a.procs) for l in open(f"{a.out}/client.{k}.jsonl")]
    late = max(r["send"] - r["due"] for r in rows); bad = [r for r in rows if r["err"] or r["got"] != r["n_out"]]
    print(json.dumps(dict(requests=len(rows), bad=len(bad), first_bad=bad[:1], worst_send_delay_ms=round(1000 * late, 1), wall_s=round(max(r["last"] or 0 for r in rows) - t0.value, 1))))
