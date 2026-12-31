"""SGLang plugin: ends each request at its planned length, and records what the scheduler does.

Changes no scheduling decision. TAILTRACE_OUT=path turns recording on; without it only the length hook runs.
Request ids look like "<tag>-<index>-<planned output length>".

Events are tuples kept in memory, and written every 30 s by a side thread and when the server goes idle. Events:
 Q  t idx queue_len retracted n_out                    request enters the waiting queue
 A  t reason n_wait n_run kv_free kv_evictable ratio tried admitted last_in   admission pass that left requests waiting, and why;
                                                      requests it tried and admitted, and whether the last one tried got in
 L  step t0 t1 mode n_running [(idx, start, end)..] kv_free kv_evictable   batch launched (prefill rows listed)
 D  step gap_ms busy_ms                                GPU idle time before the step, and GPU time of the step
 P  step t0 t1                                         host processed the step's result
 F  t idx n_out                                        request finished
 G  t generation seconds                               Python garbage collection
"""
import gc, os, pickle, threading, time
from sglang.srt.plugins.hook_registry import HookRegistry, HookType

now = time.monotonic
OUT = os.environ.get("TAILTRACE_OUT")
E, PENDING, POOL = [], [], []
LOCK, EVERY = threading.Lock(), float(os.environ.get("TAILTRACE_EVERY", 30))
S = dict(last_end=None, reason=None, sticky=None, res=None, tried=0, admitted=0, last_in=False)


def plan(rid):
    try: _, i, n = rid.rsplit("-", 2); return int(i), int(n)
    except Exception: return None


def finish(orig, req, new_accepted_len=1):
    """The engine must not know the length in advance, so the end looks like an ordinary stop token."""
    p = plan(req.rid)
    if p is None or req.to_finish: return orig(req, new_accepted_len)
    if req.finished(): return
    if len(req.output_ids) >= p[1]:
        from sglang.srt.managers.req import FINISH_LENGTH
        req.finished_reason = FINISH_LENGTH(length=p[1]); req.finished_len = p[1]
        if OUT: E.append(("F", now(), p[0], len(req.output_ids)))


def enqueue(orig, sch, req, is_retracted=False):
    p = plan(req.rid)
    if p: E.append(("Q", now(), p[0], len(sch.waiting_queue), bool(is_retracted), len(req.output_ids)))
    return orig(sch, req, is_retracted=is_retracted)


def add_one(orig, adder, req, *a, **k):
    n = len(adder.can_run_list); r = orig(adder, req, *a, **k); got = len(adder.can_run_list) - n
    S["res"] = r.name; S["tried"] += 1; S["admitted"] += got; S["last_in"] = got > 0; return r


def admit(orig, sch, *a, **k):
    rb = k.get("running_batch", a[1] if len(a) > 1 else None); was_full = rb.batch_is_full; S.update(res=None, tried=0, admitted=0, last_in=False)
    ret = orig(sch, *a, **k)
    if len(sch.waiting_queue):
        if S["res"] == "NO_TOKEN": why = S["sticky"] = "kv"
        elif S["res"] is not None: why = "budget"                     # this step's prefill token budget is spent
        elif was_full: why = S["sticky"] or "full"                    # still blocked by an earlier refusal
        elif ret[1].batch_is_full: why = S["sticky"] = "slots"
        else: why = "chunk"                                           # only an unfinished long prompt ran
        alloc = sch.token_to_kv_pool_allocator; tree = sch.tree_cache
        E.append(("A", now(), why, len(sch.waiting_queue), len(ret[1].reqs), alloc.available_size(), tree.full_evictable_size(), sch.new_token_ratio_tracker.current, S["tried"], S["admitted"], S["last_in"]))
    return ret


def event():
    import torch
    return POOL.pop() if POOL else torch.cuda.Event(enable_timing=True)


def write():
    """Append what has been recorded so far. The scheduler only ever appends to E, so taking a prefix is safe. Pickling 30 s of events takes well under 1 ms."""
    with LOCK:
        n = len(E)
        if n:
            with open(OUT, "ab") as f: f.write(pickle.dumps(E[:n], protocol=5))
            del E[:n]


def writer():
    while True:
        time.sleep(EVERY)
        try: write()
        except OSError: pass                                          # the events stay in memory for the next try


def run_batch(orig, sch, batch, *a, **k):
    if "writer" not in S: S["writer"] = threading.Thread(target=writer, daemon=True); S["writer"].start()
    mode = batch.forward_mode; rows = ()
    if mode.is_extend(): rows = [(plan(r.rid) or (-1,))[0:1] + (r.prefix_len, r.extend_end) for r in batch.reqs]
    e0 = event(); e0.record(sch.forward_stream); t0 = now()
    ret = orig(sch, batch, *a, **k)
    e1 = event(); e1.record(sch.forward_stream); s = batch.forward_iter
    E.append(("L", s, t0, now(), mode.name, len(batch.reqs), rows, sch.token_to_kv_pool_allocator.available_size(), sch.tree_cache.full_evictable_size())); PENDING.append((s, e0, e1)); resolve(8)
    return ret


def resolve(keep):
    while len(PENDING) > keep and PENDING[0][2].query():
        s, e0, e1 = PENDING.pop(0); last = S["last_end"]
        E.append(("D", s, last.elapsed_time(e0) if last is not None else 0.0, e0.elapsed_time(e1)))
        if last is not None: POOL.append(last)
        POOL.append(e0); S["last_end"] = e1


def process(orig, sch, batch, result, *a, **k):
    t0 = now(); r = orig(sch, batch, result, *a, **k); E.append(("P", batch.forward_iter, t0, now())); return r


def idle(result, sch, *a, **k):
    if PENDING or len(E) > 0:
        resolve(0)
        if not PENDING and E and now() - S.get("wrote", 0) > 1:
            write(); S["wrote"] = now()


def on_gc(phase, info):
    if phase == "start": S["gc"] = now()
    elif "gc" in S: E.append(("G", S["gc"], info["generation"], now() - S["gc"]))


def register():
    M = "sglang.srt.managers."
    HookRegistry.register(M + "req.Req.update_finish_state", finish, HookType.AROUND)
    if not OUT: return
    HookRegistry.register(M + "scheduler.Scheduler._add_request_to_queue", enqueue, HookType.AROUND)
    HookRegistry.register(M + "scheduler.Scheduler._get_new_batch_prefill_raw", admit, HookType.AROUND)
    HookRegistry.register(M + "scheduler_components.prefill_admission.PrefillAdder.add_one_req", add_one, HookType.AROUND)
    HookRegistry.register(M + "scheduler.Scheduler.run_batch", run_batch, HookType.AROUND)
    HookRegistry.register(M + "scheduler.Scheduler.process_batch_result", process, HookType.AROUND)
    HookRegistry.register(M + "scheduler.Scheduler.on_idle", idle, HookType.AFTER)
    gc.callbacks.append(on_gc)
