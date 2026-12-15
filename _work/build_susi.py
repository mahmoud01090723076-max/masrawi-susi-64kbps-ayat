#!/usr/bin/env python3
"""Build Susi surahs on Hafs ayah boundaries from master pages + cached page ASR.

usage: build_susi.py <surah> [<surah> ...]
"""
import difflib, json, os, subprocess, sys
import numpy as np

SR = 22050
HOP = 220.0 / SR
S = '/downloads/susi'
PG = S + '/pages'
OUT = S + '/out'
TMP = S + '/work/tmp'
TI, TP_T = -18.56, -1.5
SURAH_PAGES = {21: (322, 331), 22: (332, 341), 23: (342, 349), 24: (350, 359),
               25: (359, 366), 26: (367, 376), 27: (377, 385), 28: (385, 396),
               29: (396, 404), 30: (404, 410)}

h = json.load(open(S + '/pipe/hafs.json'))
sd = json.load(open(S + '/pipe/susi.json'))
M = {int(k): v for k, v in json.load(open(S + '/work/map.json')).items()}
PD = {int(k): v for k, v in json.load(open(S + '/work/page_durs.json')).items()}
for v in M.values():
    if v['hx'][-1] != v['nwords']:
        v['hx'] = v['hx'] + [v['nwords']]
    if v['dx'][-1] != v['nwords']:
        v['dx'] = v['dx'] + [v['nwords']]

sys.path.insert(0, '/downloads/douri/pipe')
from pipe import norm_ar


def align(aw, tw):
    n, m = len(tw), len(aw)
    INF = 1e9
    dp = np.full((n + 1, m + 1), INF)
    bk = np.zeros((n + 1, m + 1), dtype=np.int8)
    dp[0, 0] = 0
    BAND = 10**6
    for i in range(n + 1):
        jlo = max(0, i - BAND)
        jhi = min(m, i + BAND)
        for j in range(jlo, jhi + 1):
            c = dp[i, j]
            if c == INF:
                continue
            if i < n and j < m:
                r_ = difflib.SequenceMatcher(None, tw[i], aw[j]).ratio()
                sub = (1.0 - r_) if r_ >= 0.6 else (1.2 if r_ >= 0.4 else 2.5)
                if c + sub < dp[i + 1, j + 1]:
                    dp[i + 1, j + 1] = c + sub
                    bk[i + 1, j + 1] = 1
            if i < n and c + 1.0 < dp[i + 1, j]:
                dp[i + 1, j] = c + 1.0
                bk[i + 1, j] = 2
            if j < m and c + 1.0 < dp[i, j + 1]:
                dp[i, j + 1] = c + 1.0
                bk[i, j + 1] = 3
    mp = {}
    i, j = n, m
    while i > 0 or j > 0:
        s = bk[i, j]
        if s == 1:
            mp[i - 1] = j - 1
            i, j = i - 1, j - 1
        elif s == 2:
            i -= 1
        else:
            j -= 1
    return mp


def align_anchored(aw, tw):
    """Anchor on unique words that occur exactly once in both streams, then align
    the short blocks between anchors so the alignment cannot drift."""
    from collections import defaultdict
    pos_t, pos_a = defaultdict(list), defaultdict(list)
    for i, w in enumerate(tw):
        pos_t[w].append(i)
    for j, w in enumerate(aw):
        pos_a[w].append(j)
    pairs = []
    for w, ti in pos_t.items():
        ai = pos_a.get(w, [])
        if len(ti) == 1 and len(ai) == 1:
            pairs.append((ti[0], ai[0]))
    pairs.sort()
    chain, li, lj = [], -1, -1
    for i, j in pairs:
        if i > li and j > lj:
            chain.append((i, j))
            li, lj = i, j
    mp = {}
    bounds = [(-1, -1)] + chain + [(len(tw), len(aw))]
    for (i0, j0), (i1, j1) in zip(bounds, bounds[1:]):
        ts = list(range(i0 + 1, i1))
        a_s = list(range(j0 + 1, j1))
        if not ts or not a_s:
            continue
        sub = align([aw[j] for j in a_s], [tw[i] for i in ts])
        for k, v in sub.items():
            mp[ts[k]] = a_s[v]
    for i, j in chain:
        mp[i] = j
    return mp


def align_greedy(aw, tw, hx):
    """Ayah-by-ayah greedy alignment: each ayah is located in a forward window of the
    ASR stream, so repeated ayahs cannot pull the mapping backwards."""
    mp = {}
    prev = 0
    n_ay = len(hx) - 1
    for k in range(n_ay):
        a, b = hx[k], hx[k + 1]
        block = tw[a:b]
        L = len(block)
        lo = max(0, prev + L - 6)
        hi = min(len(aw), prev + 3 * L + 60)
        best, bestj = -1.0, None
        for j in range(lo, max(lo + 1, hi - L + 1)):
            cand = aw[j:j + L]
            if len(cand) < max(1, L // 2):
                continue
            r = difflib.SequenceMatcher(None, block, cand).ratio()
            if r > best:
                best, bestj = r, j
        if bestj is None:
            bestj = min(lo, max(0, len(aw) - 1))
        j2 = min(len(aw), bestj + L + 8)
        sub = align(aw[bestj:j2], block)
        for kk, v in sub.items():
            mp[a + kk] = bestj + v
        prev = bestj if bestj > prev else prev + max(1, L // 2)
    return mp


def decode_page(p):
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', '%s/Page_%03d.mp3' % (PG, p),
                          '-ac', '2', '-ar', str(SR), '-f', 's16le', '-'],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.int16).reshape(-1, 2).copy()


def env_db(x):
    mono = x.astype(np.float32).mean(axis=1)
    n = len(mono) // 220
    f = mono[:n * 220].reshape(n, 220)
    rms = np.sqrt((f.astype(np.float64) ** 2).mean(axis=1)) + 1e-9
    return 20 * np.log10(rms / 32768.0)


def quiet_cut(env, t, hi=None):
    a, b = max(0.0, t - 0.70), t + 0.15
    if hi is not None:
        b = min(b, hi)
    i0, i1 = int(a / HOP), min(len(env), int(np.ceil(b / HOP)))
    if i1 - i0 < 2:
        return t
    seg = env[i0:i1]
    thr = float(np.median(env)) - 6.0
    q = seg < thr
    runs, i = [], 0
    while i < len(q):
        if q[i]:
            j = i
            while j < len(q) and q[j]:
                j += 1
            runs.append((i, j))
            i = j
        else:
            i += 1
    cand = [((i0 + i) * HOP, (j - i) * HOP, (i0 + (i + j) / 2.0) * HOP) for i, j in runs
            if (j - i) * HOP >= 0.08 and (i0 + (i + j) / 2.0) * HOP <= t + 0.02]
    if cand:
        best = min(cand, key=lambda c: abs(c[2] - t))
        a0 = int(round(best[0] / HOP))
        a1 = max(a0 + 1, int(round((best[0] + best[1]) / HOP)))
        return (a0 + int(np.argmin(env[a0:a1]))) * HOP
    return max(0.0, t - 0.025)


def normalize_wav(wi, wo):
    def jb(s):
        i = s.rfind('{')
        return json.loads(s[i:s.find('}', i) + 1])
    p1 = subprocess.run(['ffmpeg', '-v', 'info', '-nostats', '-i', wi, '-af',
                         'loudnorm=I=%g:TP=%g:LRA=11:print_format=json' % (TI, TP_T),
                         '-f', 'null', '-'], capture_output=True, text=True)
    m = jb(p1.stderr)
    flt = ('loudnorm=I=%g:TP=%g:LRA=11:measured_I=%s:measured_TP=%s:measured_LRA=%s:'
           'measured_thresh=%s:offset=%s:linear=true' % (TI, TP_T, m['input_i'], m['input_tp'],
                                                        m['input_lra'], m['input_thresh'],
                                                        m['target_offset']))
    subprocess.run(['ffmpeg', '-v', 'info', '-nostats', '-y', '-i', wi, '-af', flt,
                    '-ar', str(SR), '-ac', '2', '-c:a', 'pcm_s16le', wo],
                   capture_output=True, text=True)


def write_wav(path, x):
    import wave
    with wave.open(path, 'wb') as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(SR)
        f.writeframes(x.astype(np.int16).tobytes())


def build(s):
    p0, p1 = SURAH_PAGES[s]
    pages = list(range(p0, p1 + 1))
    off, aw = 0.0, []
    for p in pages:
        _f = S + '/work/asr_s_%03d.json' % p
        d = json.load(open(_f if os.path.exists(_f) else S + '/work/asr_%03d.json' % p))
        for w in d['words']:
            aw.append({'norm': w['norm'], 'start': w['start'] + off, 'end': w['end'] + off})
        off += PD[p]
    m = M[s]
    w0, n = m['word0'], m['nwords']
    tw = [norm_ar(sd['words'][w0 + i]) for i in range(n)]
    hx = m['hx']
    mp = align([a['norm'] for a in aw], tw)
    print('s%03d asr %d text %d aligned %d (%.0f%%)' % (s, len(aw), n, len(mp), 100.0 * len(mp) / n))

    def t_of(i):
        if i in mp:
            return aw[mp[i]]['start']
        lo = max([k for k in mp if k < i], default=None)
        hi = min([k for k in mp if k > i], default=None)
        if lo is not None and hi is not None:
            return aw[mp[lo]]['start'] + (aw[mp[hi]]['start'] - aw[mp[lo]]['start']) * (i - lo) / (hi - lo)
        if lo is not None:
            return aw[mp[lo]]['start']
        if hi is not None:
            return aw[mp[hi]]['start']
        return 0.0

    hx = m['hx']
    n_ay = len(hx) - 1
    times = [t_of(hx[k]) for k in range(n_ay)]
    for _k in range(1, len(times)):
        if times[_k] <= times[_k - 1] + 0.05:
            times[_k] = times[_k - 1] + 0.05
    pcm = {p: decode_page(p) for p in pages}
    starts = {}
    acc = 0.0
    for p in pages:
        starts[p] = acc
        acc += len(pcm[p]) / float(SR)
    master = np.concatenate([pcm[p] for p in pages])

    def cut(t, back_only=False):
        p = max(q for q in pages if starts[q] <= t)
        loc = t - starts[p]
        hi = loc - 0.02 if back_only else None
        return starts[p] + quiet_cut(env_db(pcm[p]), loc, hi=hi)

    bounds = [cut(t) for t in times]
    jl = mp.get(n - 1)
    if jl is not None:
        end_t = min(aw[jl]['end'] + 0.35, len(master) / float(SR))
    else:
        end_t = len(master) / float(SR)
    bounds.append(cut(end_t, back_only=True))

    j0 = mp.get(hx[0])
    if s in (1, 9):
        basm = None
    else:
        # the basmalah sits between the pause that ends the previous surah's last
        # ayah and the pause before this surah's first ayah: take the second-to-last
        # quiet run in the window before the first ayah
        t1 = bounds[0]
        pp = max(q for q in pages if starts[q] <= t1)
        loc = t1 - starts[pp]
        env1 = env_db(pcm[pp])
        a, b = max(0.0, loc - 9.0), loc - 0.05
        i0, i1 = int(a / HOP), int(np.ceil(b / HOP))
        seg = env1[i0:i1]
        thr = float(np.median(env1)) - 6.0
        q_ = seg < thr
        runs, i = [], 0
        while i < len(q_):
            if q_[i]:
                j = i
                while j < len(q_) and q_[j]:
                    j += 1
                if (j - i) * HOP >= 0.08:
                    runs.append(i0 + i)
                i = j
            else:
                i += 1
        start_t = None
        for cand in reversed(runs):
            tt = starts[pp] + cand * HOP
            if 2.0 <= t1 - tt <= 6.0:
                start_t = tt
                break
        basm = (start_t if start_t is not None else max(0.0, t1 - 3.6), t1)

    os.makedirs(OUT, exist_ok=True)
    os.makedirs(TMP, exist_ok=True)
    made = []
    items = []
    if basm:
        items.append(('%03d000' % s, basm[0], basm[1]))
    for k in range(1, n_ay + 1):
        items.append(('%03d%03d' % (s, k), bounds[k - 1], bounds[k]))
    for key, t0, t1 in items:
        if os.path.exists('%s/%s.mp3' % (OUT, key)) and not key.endswith('000'):
            continue
        if t1 - t0 < 0.4:
            print('  !! %s too short %.2fs' % (key, t1 - t0))
            continue
        y = master[int(round(t0 * SR)):int(round(t1 * SR))]
        w1 = '%s/%s.wav' % (TMP, key)
        w2 = '%s/%s.n.wav' % (TMP, key)
        write_wav(w1, y)
        normalize_wav(w1, w2)
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', w2, '-ar', str(SR), '-ac', '2',
                        '-c:a', 'libmp3lame', '-b:a', '64k', '%s/%s.mp3' % (OUT, key)], check=True)
        os.remove(w1)
        os.remove(w2)
        made.append((key, round(t1 - t0, 2)))
    print('s%03d built %d files, total %.1fs' % (s, len(made), sum(d for _, d in made)))
    return made


if __name__ == '__main__':
    for a in sys.argv[1:]:
        build(int(a))
