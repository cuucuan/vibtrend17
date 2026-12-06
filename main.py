import os
import json
import math
import bisect

LOG = math.log


def _q(sorted_vals, q):
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return sorted_vals[0]
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _sub(vals):
    """Stride-subsample long sequences before sorting for a quantile.

    At ~2500 samples the quantile error is far below every decision
    margin used here; sorting 30000 points per candidate would
    otherwise dominate the runtime.
    """
    if len(vals) > 2500:
        return vals[::len(vals) // 2500]
    return vals


def _med(vals):
    if not vals:
        return 0.0
    return _q(sorted(_sub(vals)), 0.5)


def _quant(vals, q):
    if not vals:
        return 0.0
    return _q(sorted(_sub(vals)), q)


def _detect_active(T, Y):
    """Return list of indices judged active (operating level, not floor).

    Floor stretches sit far below the operating level.  Look at the
    largest gaps in the sorted log-values; a gap that separates a low
    cluster is a floor threshold unless the low cluster is really the
    pre-change baseline (a step prefix).  A baseline prefix is rejected
    when the early level sits inside the low cluster, the low points
    never return after the high cluster is established, and the level
    ratio is step-sized rather than floor-sized.
    """
    n = len(T)
    order = sorted(range(n), key=Y.__getitem__)
    sy = [Y[i] for i in order]
    gaps = [(sy[i + 1] - sy[i], i) for i in range(n - 1) if sy[i + 1] - sy[i] >= 0.5]
    gaps.sort(reverse=True)
    span = T[-1] - T[0] if n else 0.0
    early_lim = T[0] + 0.15 * span
    early_med = _med([Y[i] for i in range(n) if T[i] <= early_lim])
    for gap, i in gaps:
        nlow = i + 1
        if nlow < 2 or n - nlow < 4:
            continue
        # a floor cluster is tight (small multiplicative noise); a wide
        # low cluster is the operating series itself split from a few
        # glitch-up points, not a floor
        if _q(sy[:nlow], 0.75) - _q(sy[:nlow], 0.25) > 0.75:
            continue
        thr = 0.5 * (sy[i] + sy[i + 1])
        low_t = [T[order[j]] for j in range(nlow)]
        high_idx = [order[j] for j in range(nlow, n)]
        ratio = math.exp(_q(sy[nlow:], 0.5) - _q(sy[:nlow], 0.5))
        high_t = [T[j] for j in high_idx]
        est_t = sorted(high_t)[min(7, len(high_t) - 1)]
        frac_low_after = sum(1 for t in low_t if t > est_t) / max(1, len(low_t))
        floor_like = ratio >= 6.5
        early_high = early_med > thr
        low_returns = frac_low_after >= 0.12
        # a minority high cluster is only a floor split when the level
        # ratio is floor-sized; scattered glitch-up points above the
        # operating cluster have a much smaller ratio
        if len(high_idx) < 0.2 * n and ratio < 7.5:
            continue
        if floor_like or early_high or low_returns:
            return sorted(high_idx)
        continue
    return list(range(n))


def _make_bins(AT, AY, target_bins, min_size):
    na = len(AT)
    size = max(min_size, na // target_bins)
    bins = []
    i = 0
    while i < na:
        j = min(na, i + size)
        if na - j < min_size and j < na:
            j = na
        seg_s = sorted(AY[i:j])
        mid = (i + j - 1) // 2
        t_med = AT[mid] if (j - i) % 2 == 1 else 0.5 * (AT[mid] + AT[mid + 1])
        bins.append({
            'i0': i, 'i1': j,
            't': t_med,
            't0': AT[i], 't1': AT[j - 1],
            'med': _q(seg_s, 0.5),
            'q25': _q(seg_s, 0.25),
            'n': j - i,
        })
        i = j
    return bins


def _fit_linear2(x, ys, huber_c=0.15, iters=3):
    """Huber-IRLS fit of ys ~ b + A*x (analytic 2x2 weighted solve)."""
    m = len(ys)
    w = [1.0] * m
    b = 0.0
    A = 0.0
    hc = huber_c
    for _ in range(iters):
        sw = sx = sxx = sy_ = sxy = 0.0
        for wr, xr, yr in zip(w, x, ys):
            wx = wr * xr
            sw += wr
            sx += wx
            sxx += wx * xr
            sy_ += wr * yr
            sxy += wx * yr
        det = sw * sxx - sx * sx
        if abs(det) < 1e-12:
            return None, float('inf')
        b = (sy_ * sxx - sx * sxy) / det
        A = (sw * sxy - sx * sy_) / det
        w = [1.0 if (ar := abs(yr - b - A * xr)) <= hc else hc / ar
             for xr, yr in zip(x, ys)]
    sse = 0.0
    cc = hc * hc
    for xr, yr in zip(x, ys):
        res = yr - b - A * xr
        ar = abs(res)
        sse += res * res if ar <= hc else 2.0 * hc * ar - cc
    return (b, A), sse


def _fit_linear(cols, ys, huber_c=0.15):
    """Least squares with a few Huber IRLS passes. cols: list of columns."""
    m = len(ys)
    p = len(cols)
    w = [1.0] * m
    coef = [0.0] * p
    for _ in range(4):
        A = [[0.0] * p for _ in range(p)]
        b = [0.0] * p
        for r in range(m):
            wr = w[r]
            for a in range(p):
                b[a] += wr * cols[a][r] * ys[r]
                for c in range(p):
                    A[a][c] += wr * cols[a][r] * cols[c][r]
        M = [row[:] + [b[k]] for k, row in enumerate(A)]
        ok = True
        for c in range(p):
            piv = max(range(c, p), key=lambda r: abs(M[r][c]))
            if abs(M[piv][c]) < 1e-12:
                ok = False
                break
            M[c], M[piv] = M[piv], M[c]
            for r in range(p):
                if r != c:
                    f = M[r][c] / M[c][c]
                    for cc in range(c, p + 1):
                        M[r][cc] -= f * M[c][cc]
        if not ok:
            return None, float('inf')
        coef = [M[k][p] / M[k][k] for k in range(p)]
        w = []
        for r in range(m):
            pred = sum(coef[a] * cols[a][r] for a in range(p))
            res = abs(ys[r] - pred)
            w.append(1.0 if res <= huber_c else huber_c / res)
    sse = 0.0
    for r in range(m):
        pred = sum(coef[a] * cols[a][r] for a in range(p))
        res = ys[r] - pred
        ar = abs(res)
        sse += res * res if ar <= huber_c else 2.0 * huber_c * ar - huber_c * huber_c
    return coef, sse


def _basis(bt, onset, tend, kind, param):
    dur = max(1e-9, tend - onset)
    if kind == 'rampstep':
        width = param if param else 6.0
        return [0.0 if t < onset else min(1.0, (t - onset) / width + 0.5) for t in bt]
    if kind == 'power':
        pw = param
        return [0.0 if t < onset else ((t - onset) / dur) ** pw for t in bt]
    if kind == 'plateau':
        return [0.0 if t < onset else min(1.0, (t - onset) / dur / param) for t in bt]
    if kind == 'linlevel':
        den = math.log(1.0 + param)
        c = param
        return [0.0 if t < onset else math.log(1.0 + c * (t - onset) / dur) / den for t in bt]
    if kind == 'acclevel':
        c, pw = param
        den = math.log(1.0 + c)
        return [0.0 if t < onset else math.log(1.0 + c * (((t - onset) / dur) ** pw)) / den for t in bt]
    return [0.0 if t < onset else 1.0 for t in bt]


def _g_at(kind, param, u):
    if kind == 'power':
        return u ** param
    if kind == 'plateau':
        return min(1.0, u / param)
    if kind == 'linlevel':
        return math.log(1.0 + param * u) / math.log(1.0 + param)
    if kind == 'acclevel':
        c, pw = param
        return math.log(1.0 + c * (u ** pw)) / math.log(1.0 + c)
    return u


def _completion(kind, param, dur):
    """Time for a rise basis to reach 90% of its total rise."""
    for k in range(101):
        u = k / 100.0
        if _g_at(kind, param, u) >= 0.9:
            return dur * u
    return dur


def _u_at_frac(kind, param, frac):
    for k in range(201):
        u = k / 200.0
        if _g_at(kind, param, u) >= frac:
            return u
    return 1.0


def _fit_models(bt, es, onset, tend, step_width=6.0):
    """Fit step-family and rise-family models at a given onset time."""
    results = {}
    g = _basis(bt, onset, tend, 'rampstep', step_width)
    coef, sse = _fit_linear2(g, es)
    if coef is not None:
        results['step'] = (sse, coef[1], coef[0], 6.0)
    best_rise = None
    dur = max(1e-9, tend - onset)
    profiles = ([('power', pw) for pw in (1.0, 2.2)]
                + [('linlevel', c) for c in (0.5, 1.5, 4.0)]
                + [('acclevel', p) for p in ((1.0, 1.7), (2.5, 2.0), (4.5, 2.4))]
                + [('plateau', uf) for uf in (0.4, 0.65, 0.85)])
    for kind, param in profiles:
        g = _basis(bt, onset, tend, kind, param)
        coef, sse = _fit_linear2(g, es)
        if coef is None:
            continue
        cand = (sse, coef[1], coef[0], _completion(kind, param, dur), (kind, param))
        if best_rise is None or sse < best_rise[0]:
            best_rise = cand
    # two-jump: scan the second jump with prefix-sum least squares,
    # then Huber-refit the winner.  Both jumps must be substantial; a
    # small first jump is baseline drift, not a first stage.
    m = len(bt)
    oi = m
    for i in range(m):
        if bt[i] >= onset:
            oi = i
            break
    if 2 <= oi < m - 1:
        pre_s = [0.0] * (m + 1)
        pre_s2 = [0.0] * (m + 1)
        for i in range(m):
            pre_s[i + 1] = pre_s[i] + es[i]
            pre_s2[i + 1] = pre_s2[i] + es[i] * es[i]
        s0 = pre_s[oi]
        n0 = oi
        best_tj = None
        for mi in range(oi + 1, m):
            t2 = bt[mi]
            if t2 - onset < 8.0:
                continue
            n1 = mi - oi
            n2 = m - mi
            if n2 < 1:
                continue
            s1 = pre_s[mi] - s0
            s2 = pre_s[m] - pre_s[mi]
            c1 = s1 / n1 - s0 / n0
            c2 = s2 / n2 - s1 / n1
            if c1 < LOG(1.25) or c2 < LOG(1.18):
                continue
            sse_ls = pre_s2[m] - (s0 * s0 / n0 + s1 * s1 / n1 + s2 * s2 / n2)
            if best_tj is None or sse_ls < best_tj[0]:
                best_tj = (sse_ls, mi, t2)
        if best_tj is not None:
            _, mi, t2 = best_tj
            ones = [1.0] * m
            g1 = [1.0 if t >= onset else 0.0 for t in bt]
            g2 = [1.0 if t >= t2 else 0.0 for t in bt]
            coef, sse = _fit_linear([ones, g1, g2], es)
            if coef is not None and coef[1] >= LOG(1.22) and coef[2] >= LOG(1.15):
                sse *= 1.04
                cand = (sse, coef[1] + coef[2], coef[0], t2 - onset, ('twojump', t2))
                if best_rise is None or sse < best_rise[0]:
                    best_rise = cand
    if best_rise is not None:
        results['rise'] = best_rise
    return results


def _plateau_end_correction(buckets, bt, es, onset, base, amp):
    """Move a rise onset to the end of an initial flat plateau.

    A regime high-phase plateau just before a rise can pull the fitted
    onset to before the plateau.  Scan forward from the fitted onset
    for a segment that is entered by a jump, stays flat for days at a
    level only slightly above baseline, and is followed by the real
    rise; the rise then starts at that plateau's end.  A gradual
    (accelerating) rise never enters its level bands by a jump, so it
    is not mistaken for a plateau.
    """
    start = None
    for i, b in enumerate(buckets):
        if b['t1'] >= onset - 15.0:
            start = i
            break
    if start is None:
        return onset
    nbk = len(buckets)
    for i in range(start, nbk):
        if buckets[i]['t0'] > onset + 25.0:
            break
        level = es[i]
        if level - base < 0.12 or level - base > LOG(1.32):
            continue
        if i > 0 and es[i - 1] > level - 0.12:
            continue  # gradual entry, not a jump onto a plateau
        end = i
        while end + 1 < nbk and abs(es[end + 1] - level) <= 0.055:
            end += 1
        if end == i:
            continue
        seg = es[i:end + 1]
        level = _med(seg)
        half = len(seg) // 2
        if half >= 1 and abs(_med(seg[half:]) - _med(seg[:half])) > 0.035:
            continue  # sloping segment, not flat
        if buckets[end]['t1'] - buckets[i]['t0'] < 6.0:
            continue
        after = es[end + 1:end + 4]
        if not after or _med(after) < level + 0.12:
            continue
        if max(es[end + 1:]) < level + 0.25 * amp:
            continue
        return buckets[end + 1]['t0']
    return onset


def _crossing_onset(AT, AY, thr, t_lo, t_hi):
    """First point in [t_lo, t_hi] where a 3-point median crosses thr upward."""
    n = len(AT)
    for i in range(bisect.bisect_left(AT, t_lo), n):
        if AT[i] > t_hi:
            break
        fwd = _med(AY[i:i + 3])
        if fwd < thr:
            continue
        prev = _med(AY[max(0, i - 3):i]) if i > 0 else thr - 1.0
        if prev < thr + 0.03:
            return AT[i]
    return None


def _spike_stats(AT, AY, fbins, pre_med, late_med, t_from):
    """Peak / drop / duration evidence for a spike in fine bins."""
    fm = [b['med'] for b in fbins]
    ft = [b['t'] for b in fbins]
    nf = len(fbins)
    if nf < 3:
        return None
    durs = [fbins[i + 1]['t0'] - fbins[i]['t0'] for i in range(nf - 1)]
    fdur = _med(durs) if durs else 1.0
    best = None
    for i in range(nf - 1):
        if ft[i] < t_from:
            continue
        sm = 0.5 * (fm[i] + fm[i + 1])
        if best is None or sm > best[0]:
            best = (sm, i)
    if best is None:
        return None
    pk, pi = best
    mid2 = 0.5 * (pk + late_med)
    lo = pi
    gap = 0
    while lo > 0:
        if fm[lo - 1] > mid2:
            lo -= 1
            gap = 0
        elif gap == 0 and lo > 1 and fm[lo - 2] > mid2:
            lo -= 1
            gap = 1
        else:
            break
    hi = pi + 1
    gap = 0
    while hi < nf - 1:
        if fm[hi + 1] > mid2:
            hi += 1
            gap = 0
        elif gap == 0 and hi < nf - 2 and fm[hi + 2] > mid2:
            hi += 1
            gap = 1
        else:
            break
    dur = (ft[hi] + 0.5 * fdur) - (ft[lo] - 0.5 * fdur)
    b_lin = math.exp(pre_med)
    e_lin = math.exp(late_med)
    pk_lin = math.exp(pk)
    ratio_lin = (e_lin - b_lin) / (pk_lin - b_lin) if pk_lin > b_lin else 1.0
    return {
        'pk': pk, 'pi': pi, 'lo': lo, 'hi': hi, 'dur': dur,
        'drop': pk - late_med, 'ratio_lin': ratio_lin,
        'exc_start_t': fbins[lo]['t0'], 'exc_end_t': fbins[hi]['t1'],
    }


def _spike_ok(sp, pre_med):
    if sp is None:
        return False
    return (sp['pk'] - pre_med >= LOG(1.30)
            and sp['drop'] >= LOG(1.15)
            and sp['dur'] >= 2.8
            and sp['ratio_lin'] <= 0.55)


def _spike_onset(AT, AY, sp, pre_med):
    """Onset from the excursion's first fine bin, refined to points."""
    thr50 = pre_med + 0.5 * (sp['pk'] - pre_med)
    thr35 = pre_med + 0.35 * (sp['pk'] - pre_med)
    lo_t = sp['exc_start_t'] - 2.0
    hi_t = sp['exc_start_t'] + 12.0
    i0 = bisect.bisect_left(AT, lo_t)
    i1 = bisect.bisect_right(AT, hi_t)
    for i in range(i0, i1):
        if AY[i] >= thr50 and _med(AY[i:i + 3]) >= thr35:
            return AT[i]
    onset = _crossing_onset(AT, AY, thr35, lo_t, hi_t)
    return onset if onset is not None else sp['exc_start_t']


def _prior_excursions(fbins, sp, pre_med):
    """Count earlier excursion groups at a comparable height.

    A two-level regime produces repeated high phases; a genuine spike
    is a single excursion.  Two or more earlier groups near the peak
    height mark the candidate as regime, not a spike.
    """
    fm = [b['med'] for b in fbins]
    thr = pre_med + 0.6 * (sp['pk'] - pre_med)
    groups = 0
    in_group = False
    gap = 0
    for i in range(sp['lo']):
        if fm[i] > thr:
            if not in_group:
                groups += 1
                in_group = True
            gap = 0
        else:
            gap += 1
            if gap >= 2:
                in_group = False
    return groups


def _classify_core(T, V, allow_tail=True):
    if not all(a <= b for a, b in zip(T, T[1:])):
        pairs = sorted(zip(T, V))
        T = [p[0] for p in pairs]
        V = [p[1] for p in pairs]
    n = len(T)
    if n < 4:
        return 'insufficient_data', None
    Y = [LOG(v) if v > 0 else LOG(1e-12) for v in V]
    act = _detect_active(T, Y)
    AT = [T[i] for i in act]
    AY = [Y[i] for i in act]
    na = len(AT)
    if na < 15 or AT[-1] - AT[0] < 14.0:
        return 'insufficient_data', None
    span = AT[-1] - AT[0]
    tend = AT[-1]

    bins = _make_bins(AT, AY, 40, 2)
    nb = len(bins)
    bt_all = [b['t'] for b in bins]
    z_all = [b['q25'] for b in bins]
    med_all = [b['med'] for b in bins]
    hw = min(18.0, max(9.0, span / 8.0))
    env = []
    for i in range(nb):
        win = [z_all[j] for j in range(nb) if abs(bt_all[j] - bt_all[i]) <= hw]
        env.append(_quant(win, 0.2))

    def split_ok(k):
        pe = bins[k]['i0']
        if pe < 6 or na - pe < 7:
            return False
        if AT[pe - 1] - AT[0] < 10.0:
            return False
        if AT[-1] - AT[pe] < 14.0:
            return False
        return True

    cands = []
    for k in range(1, nb):
        if not split_ok(k):
            continue
        d_e = _med(env[k:]) - _med(env[:k])
        d_m = _med(med_all[k:]) - _med(med_all[:k])
        cands.append((d_e + 0.5 * d_m, k))
    cands.sort(reverse=True)
    chosen = []

    def add_cands(ranked, limit):
        added = 0
        for score, k in ranked:
            if added >= limit:
                break
            if all(abs(k - c) >= 2 for c in chosen):
                chosen.append(k)
                added += 1

    add_cands(cands, 3)
    # local-window split scores localize the change better than global ones
    loc_e = []
    loc_m = []
    for k in range(1, nb):
        if not split_ok(k):
            continue
        if k >= 3 and k + 3 <= nb:
            loc_e.append((_med(env[k:k + 3]) - _med(env[k - 3:k]), k))
        if k >= 4 and k + 4 <= nb:
            loc_m.append((_med(med_all[k:k + 4]) - _med(med_all[k - 4:k]), k))
    loc_e.sort(reverse=True)
    loc_m.sort(reverse=True)
    add_cands(loc_e, 2)
    add_cands(loc_m, 2)
    # envelope-departure candidate: global/local scores peak mid-rise
    # for gradual rises, so also seed a split where the envelope first
    # departs its baseline band
    env_base = _med(env[:max(3, nb // 5)])
    env_late = _med(env[-3:])
    if env_late - env_base > 0.1:
        thr_dep = env_base + 0.2 * (env_late - env_base)
        for k in range(nb):
            if env[k] >= thr_dep:
                for kk in (k - 1, k):
                    if 1 <= kk < nb and split_ok(kk) and kk not in chosen:
                        chosen.append(kk)
                break

    fbins = _make_bins(AT, AY, 110, 3)

    def eval_candidate(k):
        pe = bins[k]['i0']
        ts = AT[pe]
        pre_y = AY[:pe]
        post_y = AY[pe:]
        post_dur = tend - ts
        pre_s = sorted(pre_y)
        pre_med = _q(pre_s, 0.5)
        pre_q20 = _q(pre_s, 0.2)
        pre_q80 = _q(pre_s, 0.8)
        post_q20 = _q(sorted(post_y), 0.2)
        late_start = tend - max(12.0, 0.3 * post_dur)
        late_y = AY[bisect.bisect_left(AT, late_start, pe):]
        late_s = sorted(late_y)
        late_med = _q(late_s, 0.5)
        late_q20 = _q(late_s, 0.2)
        e_pre = _med(env[:k])
        e_late = _med([env[j] for j in range(nb) if bt_all[j] >= late_start] or env[-3:])
        pre_osc = (_quant(med_all[:k], 0.8) - _quant(med_all[:k], 0.2)) if k >= 4 else 0.0
        persist = (
            late_q20 - pre_q20 >= LOG(1.13)
            and post_q20 - pre_q20 >= LOG(1.04)
            and e_late - e_pre >= LOG(1.09)
            and late_med - pre_med >= LOG(1.10)
            and (late_med - pre_q80 >= LOG(1.03) or post_dur >= 32.0)
            # a short post segment inside one regime high phase can
            # fake every ratio above when the pre segment oscillates
            and not (pre_osc > LOG(1.18) and post_dur < 28.0 and late_q20 - pre_q20 < LOG(1.30))
        )
        return {
            'k': k, 'pe': pe, 'ts': ts, 'persist': persist,
            'pre_med': pre_med, 'pre_q20': pre_q20, 'pre_q80': pre_q80,
            'late_med': late_med, 'late_q20': late_q20,
            'post_q20': post_q20, 'post_dur': post_dur,
            'e_pre': e_pre, 'e_late': e_late,
            'strength': (late_q20 - pre_q20) + (e_late - e_pre),
        }

    evals = [eval_candidate(k) for k in chosen]
    confirmed = [e for e in evals if e['persist']]

    # the tail check runs last (after the confirmed branch and the
    # spike scan): a confirmed change anywhere in the series is the
    # answer, and the tail pattern only matters when nothing else
    # confirms.  Running it first would re-run the whole pipeline on
    # the prefix for every series.
    if confirmed:
        ts_lo = min(e['ts'] for e in confirmed) - 40.0
        ts_hi = max(e['ts'] for e in confirmed) + 20.0
        ev = max(confirmed, key=lambda e: e['strength'])
        buckets = _make_bins(AT, AY, 120, 2)
        bt = [b['t'] for b in buckets]
        es = [b['q25'] for b in buckets]
        # lower envelope at bucket resolution: suppresses the two-level
        # regime oscillation so step-vs-rise SSE comparison is meaningful
        eb = []
        for i in range(len(bt)):
            win = [es[j] for j in range(len(bt)) if abs(bt[j] - bt[i]) <= hw]
            eb.append(_quant(win, 0.2))

        def onset_grid(lo, hi, step=1):
            out = []
            for b in buckets:
                onset_c = b['t0']
                if onset_c < lo or onset_c > hi:
                    continue
                pe_b = b['i0']
                if pe_b < 6 or AT[pe_b - 1] - AT[0] < 10.0:
                    continue
                if tend - onset_c < 14.0:
                    continue
                out.append(onset_c)
            return out[::step]

        # decision fits on the envelope series
        best_step_eb = None
        best_rise_eb = None
        for onset_c in onset_grid(ts_lo, ts_hi, step=3):
            res = _fit_models(bt, eb, onset_c, tend, step_width=max(6.0, hw))
            if 'step' in res:
                cand = (res['step'][0], onset_c, res['step'])
                if best_step_eb is None or cand[0] < best_step_eb[0]:
                    best_step_eb = cand
            if 'rise' in res:
                cand = (res['rise'][0], onset_c, res['rise'])
                if best_rise_eb is None or cand[0] < best_rise_eb[0]:
                    best_rise_eb = cand
        # envelope thirds contrast measured from the earliest plausible
        # onset (a late fitted onset would shrink the contrast)
        ts_fit = min(e['ts'] for e in confirmed) - 10.0
        post_dur_fit = tend - ts_fit
        post_env = [(bt_all[j], env[j]) for j in range(nb) if bt_all[j] >= ts_fit]
        thirds_diff = 0.0
        if len(post_env) >= 3:
            t1 = ts_fit + post_dur_fit / 3.0
            t2 = ts_fit + 2.0 * post_dur_fit / 3.0
            first = [e for (t, e) in post_env if t < t1]
            last = [e for (t, e) in post_env if t >= t2]
            if first and last:
                thirds_diff = _med(last) - _med(first)

        sustained = False
        if best_step_eb is not None and best_rise_eb is not None:
            r_sse, r_onset, r_info = best_rise_eb
            if (r_sse < best_step_eb[0] * 0.82
                    and r_info[1] >= LOG(1.14)
                    and r_info[3] >= 12.0
                    and thirds_diff >= LOG(1.09)):
                sustained = True

        if sustained and best_rise_eb[2][4][0] == 'twojump':
            # a two-stage rise needs a flat first plateau and a second
            # level that persists to the end; a ramp or a step plus a
            # regime bump fails one of these
            t2 = best_rise_eb[2][4][1]
            o_r = best_rise_eb[1] - 0.4 * hw
            ones = [1.0] * len(bt)
            g1 = [1.0 if t >= o_r else 0.0 for t in bt]
            g2 = [1.0 if t >= t2 else 0.0 for t in bt]
            coef, _ = _fit_linear([ones, g1, g2], es)
            ok_two = False
            if coef is not None and t2 - o_r >= 12.0:
                seg = [es[i] for i in range(len(bt)) if o_r + 2.0 <= bt[i] <= t2 - 2.0]
                late_es = [es[i] for i in range(len(bt)) if bt[i] >= tend - max(10.0, 0.15 * span)]
                flat_ok = True
                if len(seg) >= 3:
                    half = len(seg) // 2
                    flat_ok = abs(_med(seg[half:]) - _med(seg[:half])) <= 0.09
                persist_ok = bool(late_es) and _med(late_es) >= coef[0] + coef[1] + 0.65 * coef[2]
                ok_two = flat_ok and persist_ok
            if not ok_two:
                sustained = False

        if sustained and best_rise_eb[2][4][0] != 'twojump':
            # flatstage veto on the envelope: a rise that completes
            # within ~16 days of departing baseline and then stays
            # flat is a step (possibly ramped), however well a rise
            # basis fits the smeared envelope transition
            b_eb = best_rise_eb[2][2]
            a_eb = best_rise_eb[2][1]
            if a_eb > 0.05:
                t90 = None
                t90_i = None
                for i in range(len(bt)):
                    if eb[i] >= b_eb + 0.9 * a_eb and _med(eb[i:i + 3]) >= b_eb + 0.85 * a_eb:
                        t90 = bt[i]
                        t90_i = i
                        break
                if t90 is not None:
                    o_d = bt[0]
                    o_d_i = 0
                    for i in range(t90_i - 1, -1, -1):
                        if eb[i] <= b_eb + 0.2 * a_eb:
                            o_d = bt[i]
                            o_d_i = i
                            break
                    # measure the rise duration in active time: a data
                    # gap between buckets must not inflate it
                    spacings = [bt[i + 1] - bt[i] for i in range(len(bt) - 1)]
                    med_sp = _med(spacings) if spacings else 1.0
                    active_diff = sum(min(spacings[i], 2.0 * med_sp) for i in range(o_d_i, t90_i))
                    if active_diff <= 16.0 and tend - t90 >= 4.0:
                        sustained = False

        # spike candidates per confirmed candidate (a partial spike
        # passes persistence; the excursion must sit near the split
        # that evidences it, on a baseline that is not yet elevated)
        spike_hits = []
        base0 = min(confirmed, key=lambda e: e['ts'])['pre_q20']
        for e in confirmed:
            if e['pre_q20'] > base0 + LOG(1.15):
                continue
            sp = _spike_stats(AT, AY, fbins, e['pre_med'], e['late_med'], e['ts'] - 3.0)
            if not _spike_ok(sp, e['pre_med']):
                continue
            if _prior_excursions(fbins, sp, e['pre_med']) >= 2:
                continue
            if tend - sp['exc_end_t'] < 6.0:
                continue
            if not (e['ts'] - 6.0 <= sp['exc_start_t'] <= e['ts'] + 30.0):
                continue
            spike_hits.append((abs(sp['exc_start_t'] - e['ts']), sp, e))
        spike_hits.sort(key=lambda x: x[0])

        def spike_return(sp, e):
            return 'spike_recovery', _spike_onset(AT, AY, sp, e['pre_med'])

        if sustained and spike_hits:
            # a spike model must explain the raw buckets better than
            # the rise model to override a sustained decision
            _, sp, e = spike_hits[0]
            pre_es = [es[i] for i in range(len(bt)) if bt[i] < sp['exc_start_t']]
            exc_es = [es[i] for i in range(len(bt)) if sp['exc_start_t'] <= bt[i] <= sp['exc_end_t']]
            rec_es = [es[i] for i in range(len(bt)) if bt[i] > sp['exc_end_t']]
            if pre_es and exc_es and rec_es:
                lv_b = _med(pre_es)
                lv_pk = _med(exc_es)
                lv_rec = _med(rec_es)
                # compare SSEs only from just before the excursion:
                # earlier buckets carry common baseline noise
                win_lo = sp['exc_start_t'] - 8.0
                local_pre = [es[i] for i in range(len(bt)) if win_lo <= bt[i] < sp['exc_start_t']]
                if len(local_pre) >= 3:
                    lv_b = _med(local_pre)
                spike_sse = 0.0
                for i in range(len(bt)):
                    if bt[i] < win_lo:
                        continue
                    if bt[i] < sp['exc_start_t']:
                        pred = lv_b
                    elif bt[i] <= sp['exc_end_t']:
                        pred = lv_pk
                    else:
                        pred = lv_rec
                    res = es[i] - pred
                    ar = abs(res)
                    spike_sse += res * res if ar <= 0.15 else 2.0 * 0.15 * ar - 0.0225
                rise_best = None
                for onset_c in onset_grid(max(ts_lo, sp['exc_start_t'] - 40.0),
                                          min(ts_hi, sp['exc_start_t'] + 10.0), step=2):
                    res = _fit_models(bt, es, onset_c, tend)
                    if 'rise' in res and (rise_best is None or res['rise'][0] < rise_best[0]):
                        rise_best = (res['rise'][0], onset_c, res['rise'])
                if rise_best is not None:
                    _, r_oc, r_info = rise_best
                    rk, rp = r_info[4]
                    if rk == 'twojump':
                        ones = [1.0] * len(bt)
                        g1 = [1.0 if t >= r_oc else 0.0 for t in bt]
                        g2 = [1.0 if t >= rp else 0.0 for t in bt]
                        coef, _ = _fit_linear([ones, g1, g2], es)
                        preds = [coef[0] + coef[1] * g1[i] + coef[2] * g2[i] for i in range(len(bt))] if coef else None
                    else:
                        g = _basis(bt, r_oc, tend, rk, rp)
                        coef, _ = _fit_linear2(g, es)
                        preds = [coef[0] + coef[1] * g[i] for i in range(len(bt))] if coef else None
                    if preds is not None:
                        rise_sse = 0.0
                        for i in range(len(bt)):
                            if bt[i] < win_lo:
                                continue
                            res = es[i] - preds[i]
                            ar = abs(res)
                            rise_sse += res * res if ar <= 0.15 else 2.0 * 0.15 * ar - 0.0225
                        if spike_sse < rise_sse * 0.97:
                            return spike_return(sp, e)

        if sustained:
            kind, param = best_rise_eb[2][4]
            ones = [1.0] * len(bt)
            if kind == 'twojump':
                # jumps are sharp in the raw bucket series: argmin there
                best_o = None
                best_s = None
                best_coef = None
                for onset_c in onset_grid(best_rise_eb[1] - 25.0, best_rise_eb[1] + 15.0):
                    res = _fit_models(bt, es, onset_c, tend)
                    if 'rise' not in res or res['rise'][4][0] != 'twojump':
                        continue
                    s = res['rise'][0]
                    if best_s is None or s < best_s:
                        best_s = s
                        best_o = onset_c
                        best_coef = (res['rise'][2], res['rise'][1])
                        param = res['rise'][4][1]
                if best_o is None:
                    best_o = best_rise_eb[1] - 0.45 * hw
                    best_coef = (best_rise_eb[2][2], best_rise_eb[2][1])
                cand_times = [t for t in AT if best_o - 12.0 <= t <= best_o + 12.0]
                if len(cand_times) > 32:
                    step_i = len(cand_times) / 32.0
                    cand_times = [cand_times[int(i * step_i)] for i in range(32)]
                cand_times.append(best_o)
                for oc in cand_times:
                    if oc - AT[0] < 9.0 or tend - oc < 14.0:
                        continue
                    g1 = [1.0 if t >= oc else 0.0 for t in bt]
                    g2 = [1.0 if t >= param else 0.0 for t in bt]
                    coef, s = _fit_linear([ones, g1, g2], es)
                    if coef is not None and s < best_s:
                        best_s = s
                        best_o = oc
                        best_coef = (coef[0], coef[1] + coef[2])
                return 'sustained_rise', best_o
            # gradual rises: joint shape/onset fit at point level.
            # Bucket series are too noisy (regime oscillation) and the
            # envelope too lagged to separate an early slow-start
            # shape from a later linear one; points carry the shape
            # information with the most independent samples.
            o_eb = best_rise_eb[1]
            stride = max(1, na // 700)
            PT = AT[::stride]
            PY = AY[::stride]
            kinds = [(kind, param)]
            for kp in [('linlevel', 1.5), ('linlevel', 4.0),
                       ('acclevel', (1.0, 1.7)), ('acclevel', (2.5, 2.0)),
                       ('acclevel', (4.5, 2.4))]:
                if kp not in kinds:
                    kinds.append(kp)
            lo_o = max(AT[0] + 10.0, o_eb - 50.0)
            hi_o = min(tend - 14.0, o_eb + 20.0)
            step_o = max(3.0, span / 90.0)
            best_o = None
            best_s = None
            best_coef = None
            oc = lo_o
            while oc <= hi_o:
                for kd, prm in kinds:
                    g = _basis(PT, oc, tend, kd, prm)
                    coef, s = _fit_linear2(g, PY, huber_c=0.12, iters=2)
                    if coef is not None and (best_s is None or s < best_s):
                        best_s = s
                        best_o = oc
                        best_coef = coef
                        kind, param = kd, prm
                oc += step_o
            if best_o is None:
                best_o = max(o_eb - 0.4 * hw, AT[0] + 10.0)
                best_coef = (best_rise_eb[2][2], best_rise_eb[2][1])
            else:
                # refine around the grid optimum at point resolution
                cand_times = [t for t in AT if best_o - step_o <= t <= best_o + step_o]
                if len(cand_times) > 20:
                    si = len(cand_times) / 20.0
                    cand_times = [cand_times[int(i * si)] for i in range(20)]
                for oc2 in cand_times:
                    if oc2 - AT[0] < 9.0 or tend - oc2 < 14.0:
                        continue
                    g = _basis(PT, oc2, tend, kind, param)
                    coef, s = _fit_linear2(g, PY, huber_c=0.12, iters=2)
                    if coef is not None and s < best_s:
                        best_s = s
                        best_o = oc2
                        best_coef = coef
            best_o = max(best_o, AT[0] + 10.0)
            g = _basis(bt, best_o, tend, kind, param)
            coef_es, _ = _fit_linear2(g, es)
            if coef_es is None:
                coef_es = best_coef
            best_o = _plateau_end_correction(
                buckets, bt, es, best_o, coef_es[0], coef_es[1])
            return 'sustained_rise', best_o

        if spike_hits:
            _, sp, e = spike_hits[0]
            return spike_return(sp, e)

        # step onset from the raw bucket series
        best_step = None
        for onset_c in onset_grid(ts_lo, ts_hi, step=2):
            g = _basis(bt, onset_c, tend, 'rampstep', None)
            coef, sse = _fit_linear2(g, es)
            if coef is None:
                continue
            cand = (sse, onset_c, (sse, coef[1], coef[0], 6.0))
            if best_step is None or cand[0] < best_step[0]:
                best_step = cand

        s_onset = best_step[1] if best_step is not None else ev['ts']
        s_info = best_step[2] if best_step is not None else (0.0, ev['late_med'] - ev['pre_med'], ev['pre_med'], 6.0)
        # onset via forward-window q20 crossing: the q20 of the next
        # 24 days stays at the baseline low level through a regime high
        # phase (the window still contains low-phase points) and only
        # crosses the q20 midpoint once the post-step level dominates
        # the window; the +0.12*W term undoes the window's early bias
        pre_y = AY[:bisect.bisect_left(AT, s_onset - 3.0)]
        b_pt = _quant(pre_y, 0.2) if pre_y else ev['pre_q20']
        l_pt = ev['late_q20']
        onset = None
        if l_pt > b_pt:
            thr = b_pt + 0.5 * (l_pt - b_pt)
            W = 24.0
            i0 = bisect.bisect_left(AT, s_onset - 30.0)
            i1 = bisect.bisect_right(AT, s_onset + 30.0)
            stride = max(1, (i1 - i0) // 200)
            zprev = None
            i = i0
            while i < i1:
                j = bisect.bisect_right(AT, AT[i] + W)
                j = min(na, max(j, i + 5))
                z = _quant(AY[i:j], 0.2)
                if z >= thr and (zprev is None or zprev < thr):
                    onset = AT[i] + 0.12 * W
                    break
                zprev = z
                i += stride
        if onset is None:
            base = s_info[2]
            amp = s_info[1]
            thr = base + 0.3 * amp
            onset = _crossing_onset(AT, AY, thr, s_onset - 8.0, s_onset + 18.0)
        if onset is None or abs(onset - s_onset) > 35.0 or tend - onset < 14.0:
            onset = s_onset
        return 'step_stable', onset

    fm = [b['med'] for b in fbins]
    nf = len(fbins)
    best_spike = None
    late_start = tend - max(12.0, 0.25 * span)
    late_med = _med(AY[bisect.bisect_left(AT, late_start):])
    base0 = _med(fm[:max(3, nf // 6)])
    for s in range(nf):
        pe = fbins[s]['i0']
        if pe < 6 or AT[pe - 1] - AT[0] < 10.0:
            continue
        ts = AT[pe]
        if tend - ts < 14.0:
            continue
        pre_med = _med(fm[:s]) if s > 0 else fm[0]
        if pre_med > base0 + LOG(1.18):
            continue  # baseline already elevated (e.g. post-step regime bump)
        sp = _spike_stats(AT, AY, fbins, pre_med, late_med, ts - 1.0)
        if sp is None:
            continue
        if not _spike_ok(sp, pre_med):
            continue
        if _prior_excursions(fbins, sp, pre_med) >= 2:
            continue
        if tend - sp['exc_end_t'] < 6.0:
            continue
        rec_y = AY[bisect.bisect_right(AT, sp['exc_end_t']):bisect.bisect_right(AT, sp['exc_end_t'] + 20.0)]
        if rec_y and _med(rec_y) - pre_med > LOG(1.24):
            continue
        score = sp['pk'] - pre_med
        if best_spike is None or score > best_spike[0]:
            best_spike = (score, sp, pre_med)
    if best_spike is not None:
        _, sp, pre_med = best_spike
        onset = _spike_onset(AT, AY, sp, pre_med)
        pre_pts = [t for t in AT if t < onset]
        if len(pre_pts) >= 6 and pre_pts[-1] - pre_pts[0] >= 10.0 and tend - onset >= 14.0:
            return 'spike_recovery', onset

    if allow_tail:
        tail_res = _tail_check(T, V, AT, AY)
        if tail_res is not None:
            return tail_res

    return 'no_change', None


def _tail_check(T, V, AT, AY):
    na = len(AT)
    tend = AT[-1]
    for run_len in range(min(8, na - 10), 1, -1):
        tail_idx = list(range(na - run_len, na))
        prefix_y = AY[:na - run_len]
        if len(prefix_y) < 10:
            continue
        pre_med = _med(prefix_y)
        tail_y = [AY[i] for i in tail_idx]
        tmed = _med(tail_y)
        keep = []
        for i in tail_idx:
            y = AY[i]
            if y > tmed + LOG(2.2):
                continue
            if y < pre_med - LOG(1.5):
                continue
            keep.append(i)
        if len(keep) < 2:
            continue
        if any(AY[i] <= pre_med + LOG(1.28) for i in keep):
            continue
        if _med([AY[i] for i in keep]) - pre_med < LOG(1.38):
            continue
        last_pre_t = AT[na - run_len - 1]
        first_tail_t = AT[keep[0]]
        midpoint = 0.5 * (last_pre_t + first_tail_t)
        gap_end = tend - midpoint
        if len(keep) <= 5 and gap_end >= 7.0:
            continue
        if gap_end >= 14.0:
            continue
        pre_T = [AT[i] for i in range(na - run_len)]
        pre_V = [math.exp(AY[i]) for i in range(na - run_len)]
        lab, onset = _classify_core(pre_T, pre_V, allow_tail=False)
        if lab in ('step_stable', 'sustained_rise', 'spike_recovery'):
            return lab, onset
        return 'insufficient_data', None
    return None


def classify(T, V):
    return _classify_core(T, V, allow_tail=True)


def main():
    in_dir = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    out_dir = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith('.in'):
            continue
        with open(os.path.join(in_dir, name)) as f:
            data = json.load(f)
        label, onset = classify(data['timestamps'], data['values'])
        out = {'label': label, 'onset_time': onset}
        with open(os.path.join(out_dir, name[:-3] + '.out'), 'w') as f:
            json.dump(out, f)


if __name__ == '__main__':
    main()
