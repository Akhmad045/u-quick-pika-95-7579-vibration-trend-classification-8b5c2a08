"""Vibration trend classification and onset estimation (make.fun bounty).

Stdlib only. Reads one JSON line per .in file in MAKEFUN_INPUT_DIR, writes one
JSON line per matching .out file in MAKEFUN_OUTPUT_DIR.
Pipeline: floor removal (log-gap split) -> rules A/B -> glitch removal ->
earliest confirmed change (local jump vs trailing baseline + persistence) ->
slow-rise model fit for gradual rises -> rule C (tail-only departure) ->
shape (rise/step/spike).
"""
import json
import math
import os
from bisect import bisect_left

LOG115 = math.log(1.15)
LOG12 = math.log(1.2)


def med(a):
    a = sorted(a)
    n = len(a)
    if n == 0:
        return 0.0
    return a[n // 2] if n % 2 else 0.5 * (a[n // 2 - 1] + a[n // 2])


def floor_split(ts, logs):
    """Indices of active readings (floor cluster removed, iteratively).

    Floor is the bottom cluster, separated by a log gap >= 0.4. The lowest such
    gap is tried first (a step/spike gap sits above the floor gap). A split is
    accepted as floor when the lower median is <= 0.45x the upper median and
    either the two parts interleave in time (>= 6 alternations) or the lower
    median is <= 0.15x the upper (a floor block; a step would need >= 6.7x).
    """
    idx = list(range(len(ts)))
    while True:
        cur = sorted((logs[i], i) for i in idx)
        cut = None
        for j in range(len(cur) - 1):
            if cur[j + 1][0] - cur[j][0] >= 0.4:
                cut = j
                break
        if cut is None:
            break
        lo = [x[0] for x in cur[:cut + 1]]
        hi = [x[0] for x in cur[cut + 1:]]
        mlo, mhi = med(lo), med(hi)
        if mlo - mhi > math.log(0.45):
            break
        lowset = set(i for _, i in cur[:cut + 1])
        trans = 0
        prev = None
        for i in idx:
            side = i in lowset
            if prev is not None and side != prev:
                trans += 1
            prev = side
        if trans >= 6 or mlo - mhi <= math.log(0.15):
            idx = [i for _, i in cur[cut + 1:]]
        else:
            break
    return sorted(idx)


def deglitch(t, l):
    """Drop isolated spikes: deviates > 0.5 log from both neighbours' medians
    while the neighbours agree (< 0.25 log apart); one-sided 0.7 at the ends."""
    m = len(t)
    keep = [True] * m
    for j in range(m):
        before = l[max(0, j - 3):j]
        after = l[j + 1:min(m, j + 4)]
        if before and after:
            mb, ma = med(before), med(after)
            if abs(l[j] - mb) > 0.5 and abs(l[j] - ma) > 0.5 and abs(mb - ma) < 0.25:
                keep[j] = False
        elif len(before) >= 3 and abs(l[j] - med(before)) > 0.7:
            keep[j] = False
        elif len(after) >= 3 and abs(l[j] - med(after)) > 0.7:
            keep[j] = False
    return keep


def quadfit(xs, ys, ws):
    """Weighted least-squares quadratic; returns (a, b, c) for a + b*u + c*u^2
    with u = x, or None if degenerate."""
    A = [[0.0] * 3 for _ in range(3)]
    b = [0.0] * 3
    for x, y, w in zip(xs, ys, ws):
        row = (1.0, x, x * x)
        for i in range(3):
            b[i] += w * row[i] * y
            for j in range(3):
                A[i][j] += w * row[i] * row[j]
    for i in range(3):
        piv = max(range(i, 3), key=lambda r: abs(A[r][i]))
        if abs(A[piv][i]) < 1e-12:
            return None
        A[i], A[piv] = A[piv], A[i]
        b[i], b[piv] = b[piv], b[i]
        for r in range(i + 1, 3):
            f = A[r][i] / A[i][i]
            for c in range(i, 3):
                A[r][c] -= f * A[i][c]
            b[r] -= f * b[i]
    coef = [0.0] * 3
    for i in (2, 1, 0):
        coef[i] = (b[i] - sum(A[i][j] * coef[j] for j in range(i + 1, 3))) / A[i][i]
    return coef


def linfit(xs, ys, ws):
    """Weighted OLS slope/intercept."""
    sw = sum(ws)
    if sw == 0:
        return 0.0, (ys[0] if ys else 0.0)
    mx = sum(w * x for w, x in zip(ws, xs)) / sw
    my = sum(w * y for w, y in zip(ws, ys)) / sw
    sxx = sum(w * (x - mx) ** 2 for w, x in zip(ws, xs))
    if sxx <= 0:
        return 0.0, my
    sxy = sum(w * (x - mx) * (y - my) for w, x, y in zip(ws, xs, ys))
    b = sxy / sxx
    return b, my - b * mx


def first_elevated(ct, cl, k, base):
    """Time of the first sustained reading above base x 1.15 at/after k, or
    None. A reading is sustained if the reading right after it is not back at
    baseline (an isolated glitch is followed by a return to baseline) and the
    median of the following readings is above base x 1.10; the median test
    (not the next single reading) is what tolerates cycle dips after a small
    step, whose readings fluctuate around the 1.15x line."""
    m = len(ct)
    for j in range(k, m):
        if cl[j] > base + LOG115:
            if j + 1 < m and cl[j + 1] - base < 0.05:
                continue
            nxt = [cl[i] for i in range(j + 1, min(m, j + 4))
                   if ct[i] - ct[j] < 3.0]
            if not nxt:
                nxt = cl[j + 1:j + 3]
            if nxt and med(nxt) > base + math.log(1.10):
                return ct[j]
    return None


def classify(ts, vs):
    n = len(ts)
    if n < 4:
        return "insufficient_data", None
    logs = [math.log(v) if v > 0 else -30.0 for v in vs]
    act = floor_split(ts, logs)
    at = [ts[i] for i in act]
    al = [logs[i] for i in act]
    # Rules A / B (glitches still counted here).
    if len(act) < 15 or at[-1] - at[0] < 14.0:
        return "insufficient_data", None
    # ---- all-floor guard: no floor split at all, a diffuse level (log IQR
    # > 0.8), no trend and jumpy successive readings means no identifiable
    # active baseline at all (the extreme of rule A). ----
    if len(act) == n:
        srt = sorted(al)
        q1, q3 = srt[len(srt) // 4], srt[(3 * len(srt)) // 4]
        mt = sum(at) / len(at)
        ml = sum(al) / len(al)
        cov = sum((x - mt) * (y - ml) for x, y in zip(at, al))
        vt = sum((x - mt) ** 2 for x in at)
        vl = sum((y - ml) ** 2 for y in al)
        corr = cov / math.sqrt(vt * vl) if vt > 0 and vl > 0 else 0.0
        succ = med([abs(al[i + 1] - al[i]) for i in range(len(al) - 1)])
        if q3 - q1 > 0.5 and abs(corr) < 0.3 and succ > 0.2:
            return "insufficient_data", None
    keep = deglitch(at, al)
    ct = [x for x, k in zip(at, keep) if k]
    cl = [x for x, k in zip(al, keep) if k]
    if len(ct) < 8:
        ct, cl = at, al
    m = len(ct)
    t0, t1 = ct[0], ct[-1]
    span = t1 - t0
    width = min(3.0, max(1.0, span / 60.0))
    bins = {}
    for t, l in zip(ct, cl):
        bins.setdefault(int((t - t0) // width), []).append(l)
    keys = sorted(bins)
    bmed = [med(bins[k]) for k in keys]
    bcnt = [len(bins[k]) for k in keys]

    # ---- main scan: earliest confirmed local departure. The per-k tests
    # use binned medians (fast filter), and only a candidate k pays for the
    # exact reading-level gates, bounded by bisect to its window — so a
    # 30000-reading series still runs in well under the 1.2 s cap. ----
    def bin_idx(t):
        return bisect_left(keys, int((t - t0) // width))

    fire = None  # (k, dwin, base_log)
    for k in range(m):
        if k < 6 or m - k < 7:
            continue
        if ct[k - 1] - t0 < 10.0 or t1 - ct[k] < 14.0:
            continue
        if ct[k] - t0 < 14.0:
            continue
        # base: median of the bin medians in the trailing 21 days
        blo = bin_idx(ct[k] - 21.0)
        bhi = bin_idx(ct[k])
        if bhi - blo >= 4:
            base = med(bmed[blo:bhi])
        elif bhi:
            base = med(bmed[max(0, bhi - 10):bhi])
        else:
            base = med(cl[:k])
        # level right after k: bin medians in [t_k, t_k+3d); fall back to the
        # next 5 readings when sampling is sparse
        alo = bin_idx(ct[k])
        ahi = bin_idx(ct[k] + 3.0)
        if ahi - alo >= 1:
            after_med = med(bmed[alo:ahi])
        else:
            after = cl[k:k + 5]
            if len(after) < 3:
                continue
            after_med = med(after)
        dwin = after_med - base
        if dwin < 0.15:
            continue
        # persistence: >= 4 elevated readings, spanning >= 1.5 days, within
        # a window that adapts to sampling density (sparse series need
        # longer to collect 4 readings). Exact reading-level lists, but
        # bounded by bisect to the window (never a scan of the whole series).
        gaps = [ct[i + 1] - ct[i] for i in range(k, min(m - 1, k + 6))]
        win = max(14.0, 5.0 * med(gaps)) if gaps else 14.0
        elo = bisect_left(ct, ct[k])
        ehi = bisect_left(ct, ct[k] + win)
        elev = [(ct[i], cl[i]) for i in range(elo, ehi)
                if cl[i] > base + LOG115]
        if len(elev) < 4 or elev[-1][0] - elev[0][0] < 1.5:
            continue
        # the elevation must start soon after k: a transient days later does
        # not confirm an early k (use the first sustained elevation, not a
        # lone noise reading above the threshold)
        fe = first_elevated(ct, cl, k, base)
        if fe is None or fe - ct[k] > 5.0:
            continue
        # continuity: the level must stay up in the week after the first
        # sustained elevation (cycle peaks plus a later transient look like a
        # change but the level between them is back at baseline)
        plo = bisect_left(ct, fe)
        phi = bisect_left(ct, fe + 7.0)
        post7 = cl[plo:phi]
        if len(post7) >= 3 and med(post7) <= base + math.log(1.10):
            continue
        # restart transient: the elevation decays gradually within the first
        # 7 days (the 3rd elevated reading is already well below the first
        # two); a flat plateau (spike/step) or a rise does not do this
        elev7 = [x for x in elev if x[0] < ct[k] + 7.0]
        if len(elev7) >= 3:
            ref = med([x[1] for x in elev7[:2]])
            if elev7[2][1] < ref + math.log(0.75):
                continue
        if len(elev) <= 6 and elev[-1][1] < elev[0][1] + math.log(0.6):
            continue
        fire = (k, dwin, base)
        break

    if fire is not None:
        k, dwin, base = fire
        # first sustained elevated reading at/after k (an isolated glitch
        # just before a gap is not sustained: its neighbours are at baseline)
        onset0 = first_elevated(ct, cl, k, base) or ct[k]
        if onset0 - ct[k] > 3.0:
            # the elevation starts much later than the firing point (a gap or
            # a sparse series): the change starts at the first elevated
            # reading, not at the firing point
            onset = onset0
        elif dwin < 0.35 and shape(ct, cl, ct[k]) == "sustained_rise" \
                and onset0 - ct[k] <= 1.0:
            # gradual rise, already established at the firing point (the first
            # sustained elevation is at the firing point, not days later):
            # a model fit can start earlier than the firing point, but a fit
            # far earlier is the quadratic overfitting a steep rise
            quad = slow_rise(ct, cl, keys, bmed, bcnt, width)
            if quad is not None and quad < ct[k] and ct[k] - quad <= 20.0:
                onset = quad
            else:
                onset = ct[k]
        else:
            onset = ct[k]
        return shape(ct, cl, onset), onset

    # ---- second pass: slow rise the local test never sees ----
    onset = slow_rise(ct, cl, keys, bmed, bcnt, width)
    if onset is not None:
        return shape(ct, cl, onset), onset
    # ---- rule C / tail ----
    return tail_check(at, ct, cl, bmed, width)


def slow_rise(ct, cl, keys, bmed, bcnt, width):
    """Pre-flat + post-quadratic (log space, binned) model fit. Returns the
    first reading time of the best split, or None. Gates: fitted rise >= 0.25
    log, L1 beats a flat model by >= 12%, the fitted curve starts near the pre
    level, post residuals average <= 0.15 log, and confirmation spans hold."""
    B = len(keys)
    if B < 8:
        return None
    tot_c = sum(bcnt)
    flat = med(bmed)
    l1_flat = sum(c * abs(bm - flat) for bm, c in zip(bmed, bcnt))
    if l1_flat <= 0:
        return None
    t0 = ct[0]
    best = None
    for s in range(1, B):
        pre_c = sum(bcnt[:s])
        post_c = tot_c - pre_c
        if pre_c < 6 or post_c < 7:
            continue
        # confirmation spans on readings
        first_post = min(t for t in ct if int((t - t0) // width) == keys[s])
        if first_post - t0 < 10.0 or ct[-1] - first_post < 14.0:
            continue
        pre_med = med(bmed[:s])
        xs = [float(k) for k in keys[s:]]
        ys = bmed[s:]
        ws = [float(c) for c in bcnt[s:]]
        coef = quadfit(xs, ys, ws)
        if coef is None:
            continue
        a, b, c = coef
        start = a + b * xs[0] + c * xs[0] * xs[0]
        end = a + b * xs[-1] + c * xs[-1] * xs[-1]
        if end - start < 0.25:
            continue
        if abs(start - pre_med) > 0.12:
            continue
        l1 = sum(cc * abs(bm - pre_med) for bm, cc in zip(bmed[:s], bcnt[:s]))
        res = 0.0
        for bm, cc, x in zip(ys, ws, xs):
            r = abs(bm - (a + b * x + c * x * x))
            l1 += cc * r
            res += cc * r
        if res / max(post_c, 1) > 0.10:
            continue
        # tail-jump rejection: the elevation must not appear only in the last
        # 40% of the post span (that is an unconfirmed tail departure, not a
        # slow rise).
        t_elev = None
        for bm, k in zip(bmed[s:], keys[s:]):
            if bm - pre_med >= LOG115:
                t_elev = ct[0] + (k + 0.5) * width
                break
        if t_elev is not None and ct[-1] - t_elev < 0.4 * (ct[-1] - first_post):
            continue
        if l1 >= 0.88 * l1_flat:
            continue
        if best is None or l1 < best[0]:
            best = (l1, s)
    if best is None:
        return None
    want = keys[best[1]]
    for t in ct:
        if int((t - t0) // width) == want:
            return t
    return None


def shape(ct, cl, onset):
    """Classify a confirmed change at onset time: rise / spike / step."""
    pre = [l for t, l in zip(ct, cl) if t < onset]
    post = [(t, l) for t, l in zip(ct, cl) if t >= onset]
    if len(pre) < 3 or len(post) < 3:
        return "step_stable"
    pre_log = med(pre)
    post_t = [p[0] for p in post]
    post_l = [p[1] for p in post]
    pspan = post_t[-1] - post_t[0]
    if pspan <= 0:
        return "step_stable"
    q1 = post_t[0] + 0.25 * pspan
    q3 = post_t[0] + 0.75 * pspan
    early = [l for t, l in zip(post_t, post_l) if t <= q1]
    late = [l for t, l in zip(post_t, post_l) if t >= q3]
    if not early or not late:
        return "step_stable"
    e_log, l_log = med(early), med(late)
    width = min(3.0, max(1.0, pspan / 12.0))
    bins = {}
    for t, l in post:
        bins.setdefault(int((t - post_t[0]) // width), []).append(l)
    peak_log = max(med(v) for v in bins.values())
    peak, late_lin, pre_lin = math.exp(peak_log), math.exp(l_log), math.exp(pre_log)
    # spike: substantial recovery toward the pre level, from a multi-reading,
    # multi-day elevation above the late level.
    if peak > pre_lin and peak > late_lin:
        rec = (peak - late_lin) / (peak - pre_lin)
        above = [(t, l) for t, l in post if l > l_log + LOG115]
        if rec >= 0.5 and len(above) >= 4 and above[-1][0] - above[0][0] >= 1.5:
            return "spike_recovery"
    # rise: late level clearly above early, or still climbing at the end.
    if l_log - e_log >= 0.30:
        return "sustained_rise"
    cut = post_t[0] + 0.6 * pspan
    xs, ys, ws = [], [], []
    for bkey, vals in sorted(bins.items()):
        tc = post_t[0] + (bkey + 0.5) * width
        if tc >= cut:
            xs.append(tc)
            ys.append(med(vals))
            ws.append(float(len(vals)))
    if len(xs) >= 2:
        slope, _ = linfit(xs, ys, ws)
        if slope * (xs[-1] - xs[0]) >= 0.10:
            return "sustained_rise"
    return "step_stable"


def tail_check(at, ct, cl, bmed, width):
    """Rule C and the unconfirmed-tail fallback. at = full active times."""
    base = med(cl)
    for mlen in (5, 4, 3, 2):
        if len(ct) <= mlen:
            continue
        tail = cl[-mlen:]
        if med(tail) - base < LOG12:
            continue
        if any(l - base < LOG115 for l in tail):
            continue
        prev = cl[-mlen - 1]
        if prev - base >= LOG115:
            continue  # departure did not start at the tail
        t_first = ct[-mlen]
        # transient: decays back toward baseline within the tail
        if tail[-1] < tail[0] - math.log(1.18) or tail[-1] - base < LOG115:
            return "no_change", None
        # return to an earlier high regime: compare with sustained levels
        # strictly BEFORE the tail starts (never the tail's own bins).
        earlier = [l for t, l in zip(ct, cl) if t < t_first]
        ebins = {}
        for t, l in zip(ct, cl):
            if t < t_first:
                ebins.setdefault(int((t - ct[0]) // width), []).append(l)
        earlier_high = [med(v) for v in ebins.values() if med(v) - base >= LOG115]
        if any(abs(med(tail) - h) <= 0.15 for h in earlier_high):
            return "no_change", None
        # time condition, on FULL active timestamps (glitches included)
        t_last = at[-1]
        pre_times = [x for x in at if x < t_first]
        t_pre = pre_times[-1] if pre_times else at[0]
        if t_last - (t_pre + t_first) / 2.0 < 7.0:
            return "insufficient_data", None
        return "insufficient_data", None
    return "no_change", None


def main():
    ind = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    outd = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(outd, exist_ok=True)
    for fn in sorted(os.listdir(ind)):
        if not fn.endswith(".in"):
            continue
        with open(os.path.join(ind, fn), "r", encoding="utf-8") as f:
            data = json.loads(f.read())
        ts = [float(x) for x in data["timestamps"]]
        vs = [float(x) for x in data["values"]]
        label, onset = classify(ts, vs)
        if onset is not None:
            onset = round(min(max(onset, ts[0]), ts[-1]), 4)
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(outd, fn[:-3] + ".out"), "w", encoding="utf-8") as f:
            f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
