#!/usr/bin/env python3
"""Remap the Warsh repo's files onto Hafs ayah boundaries (hafs.json).

Existing Warsh files tile the master exactly (rule 5 of the build bundle), so a
Hafs ayah is either a byte copy of one Warsh file, a concatenation of several,
or a slice of one file cut at a Hafs word boundary.
"""
import json, os, shutil, subprocess, sys, time
import numpy as np

SR = 22050
HOP = 220.0 / SR
W = '/downloads/susi'
SRC = W + '/src'
OUT = W + '/out2'
TMP = W + '/work/tmp'
TI, TP_T = -19.0, -1.5

h = json.load(open(W + '/pipe/hafs.json'))
wd = json.load(open(W + '/pipe/susi.json'))
M = json.load(open(W + '/work/map2.json'))
for _k, _v in M.items():
    if _v['hx'][-1] != _v['nwords']:
        _v['hx'] = _v['hx'] + [_v['nwords']]
    if _v['dx'][-1] != _v['nwords']:
        _v['dx'] = _v['dx'] + [_v['nwords']]
if '1' in M:
    M['1'] = dict(M['1'])
    M['1']['hx'] = [0, 4, 8, 10, 13, 17, 20, M['1']['nwords']]
    M['1']['dx'] = [0, 8, 10, 13, 17, 20, 24, M['1']['nwords']]
DUR = json.load(open(W + '/work/durs2.json')) if os.path.exists(W + '/work/durs2.json') else {}

sys.path.insert(0, '/downloads/douri/pipe')
from pipe import norm_ar, asr_words


def dur(key):
    return DUR[key]


def text_words(s, j):
    m = M[str(s)]
    a = m['word0'] + m['dx'][j - 1]
    b = m['word0'] + m['dx'][j]
    return wd['words'][a:b]


# ---------------------------------------------------------------- plan
def segs_for(s, k):
    m = M[str(s)]
    hx, dx, nW = m['hx'], m['dx'], m['warsh']
    a, b = hx[k - 1], hx[k]
    out = []
    for j in range(1, nW + 1):
        if dx[j - 1] < b and dx[j] > a:
            lo = 0.0 if dx[j - 1] >= a else ('cut', a - dx[j - 1])
            hi = None if dx[j] <= b else ('cut', b - dx[j - 1])
            out.append({'file': '%03d%03d' % (s, j), 'lo': lo, 'hi': hi, 'wj': j})
    return out


def plan(surahs):
    P = {}
    for s in surahs:
        m = M[str(s)]
        items = []
        if s == 1:
            items = [
                {'out': '001001', 'kind': 'cut', 'segs': [{'file': '001001', 'lo': 0.0, 'hi': ('cut', 4), 'wj': 1}]},
                {'out': '001002', 'kind': 'cut', 'segs': [{'file': '001001', 'lo': ('cut', 4), 'hi': None, 'wj': 1}]},
                {'out': '001003', 'kind': 'copy', 'segs': [{'file': '001002', 'lo': 0.0, 'hi': None, 'wj': 2}]},
                {'out': '001004', 'kind': 'copy', 'segs': [{'file': '001003', 'lo': 0.0, 'hi': None, 'wj': 3}]},
                {'out': '001005', 'kind': 'copy', 'segs': [{'file': '001004', 'lo': 0.0, 'hi': None, 'wj': 4}]},
                {'out': '001006', 'kind': 'copy', 'segs': [{'file': '001005', 'lo': 0.0, 'hi': None, 'wj': 5}]},
                {'out': '001007', 'kind': 'concat', 'segs': [{'file': '001006', 'lo': 0.0, 'hi': None, 'wj': 6},
                                                            {'file': '001007', 'lo': 0.0, 'hi': None, 'wj': 7}]},
            ]
            P[s] = items
            continue
        if s not in (1, 9):
            items.append({'out': '%03d000' % s, 'kind': 'copy', 'segs': [{'file': '%03d000' % s, 'lo': 0.0, 'hi': None, 'wj': 0}]})
        for k in range(1, m['hafs'] + 1):
            segs = segs_for(s, k)
            kinds = set()
            for sg in segs:
                if sg['lo'] not in (0.0, None) or sg['hi'] is not None:
                    kinds.add('cut')
            if len(segs) > 1:
                kind = 'concat'
            elif kinds:
                kind = 'cut'
            else:
                kind = 'copy'
            items.append({'out': '%03d%03d' % (s, k), 'kind': kind, 'segs': segs})
        P[s] = items
    json.dump(P, open(W + '/work/plan.json', 'w'), ensure_ascii=False, indent=1)
    return P


def summarize(P):
    tot = {}
    for s, items in P.items():
        c = {'copy_same': 0, 'copy_rename': 0, 'concat': 0, 'cut': 0, 'total': len(items)}
        for it in items:
            if it['kind'] == 'copy':
                if it['segs'][0]['file'] == it['out']:
                    c['copy_same'] += 1
                else:
                    c['copy_rename'] += 1
            else:
                c[it['kind']] += 1
        tot[s] = c
        print('s%03d total %3d | same-name %3d rename %3d concat %2d cut %2d'
              % (s, c['total'], c['copy_same'], c['copy_rename'], c['concat'], c['cut']))
    return tot


# ---------------------------------------------------------------- audio
def _json_block(s):
    i = s.rfind('{')
    j = s.find('}', i)
    return json.loads(s[i:j + 1])


def decode_raw(path):
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-ac', '2', '-ar', str(SR),
                          '-f', 's16le', '-'], capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.int16).reshape(-1, 2).copy()


def env_db(x):
    mono = x.astype(np.float32).mean(axis=1)
    n = len(mono) // 220
    if n == 0:
        return np.array([-99.0]), HOP
    f = mono[:n * 220].reshape(n, 220)
    rms = np.sqrt((f.astype(np.float64) ** 2).mean(axis=1)) + 1e-9
    return 20 * np.log10(rms / 32768.0), HOP


def quiet_cut(env, t, lo=None, hi=None):
    """Cut point for a word boundary near time t: middle of the quiet run nearest t."""
    a = t - 0.70 if lo is None else max(lo, t - 0.70)
    b = t + 0.15 if hi is None else min(hi, t + 0.15)
    i0, i1 = max(0, int(a / HOP)), min(len(env), int(np.ceil(b / HOP)))
    if i1 - i0 < 2:
        return max(0.0, min(t, b))
    seg = env[i0:i1]
    med = float(np.median(env))
    thr = med - 6.0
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
        seg2 = env[a0:a1]
        return (a0 + int(np.argmin(seg2))) * HOP
    # no clean pause: lowest-energy frame in the window, biased before t
    k = int(np.argmin(seg))
    return (i0 + k) * HOP


def align(aw, tw):
    """align asr words (list of norm) to text words (list of norm); return map text->asr idx."""
    n, m = len(tw), len(aw)
    INF = 10 ** 9
    dp = [[INF] * (m + 1) for _ in range(n + 1)]
    bk = [[None] * (m + 1) for _ in range(n + 1)]
    dp[0][0] = 0
    for i in range(n + 1):
        for j in range(m + 1):
            if dp[i][j] == INF:
                continue
            if i < n and j < m:
                import difflib
                c = 1.0 - difflib.SequenceMatcher(None, tw[i], aw[j]).ratio()
                if dp[i][j] + c < dp[i + 1][j + 1]:
                    dp[i + 1][j + 1] = dp[i][j] + c
                    bk[i + 1][j + 1] = 'm'
            if i < n and dp[i][j] + 1.0 < dp[i + 1][j]:
                dp[i + 1][j] = dp[i][j] + 1
                bk[i + 1][j] = 'd'
            if j < m and dp[i][j] + 1.0 < dp[i][j + 1]:
                dp[i][j + 1] = dp[i][j] + 1
                bk[i][j + 1] = 'i'
    mp = {}
    i, j = n, m
    while i > 0 or j > 0:
        step = bk[i][j]
        if step == 'm':
            mp[i - 1] = j - 1
            i, j = i - 1, j - 1
        elif step == 'd':
            i -= 1
        else:
            j -= 1
    return mp


SPELL = {'ا': 'الف', 'ل': 'لام', 'م': 'ميم', 'ص': 'صاد', 'ر': 'را', 'ك': 'كاف',
         'ه': 'ها', 'ي': 'يا', 'ع': 'عين', 'ط': 'طا', 'س': 'سين', 'ح': 'حا',
         'ق': 'قاف', 'ن': 'نون'}


def expand_muq(tw):
    """expand a leading muqatta'at word into its spelled-out letters.
    returns (expanded_norm_list, orig_index -> expanded_index)."""
    n0 = norm_ar(tw[0])
    if len(n0) <= 5 and n0 and all(c in SPELL for c in n0):
        exp = [norm_ar(SPELL[c]) for c in n0]
        emap = {}
        for i in range(len(tw)):
            emap[i] = len(exp) + i - 1 if i else 0
        return exp + [norm_ar(x) for x in tw[1:]], emap
    return [norm_ar(x) for x in tw], {i: i for i in range(len(tw))}


OVR = json.load(open(W + '/work/overrides.json')) if os.path.exists(W + '/work/overrides.json') else {}


def word_time(key, s, j, off, cache={}):
    """start time (s) in file `key` of the warsh-ayah-j word at offset `off`."""
    if off < 0:
        return 0.0
    k2 = '%s:%d' % (key, off)
    if k2 in OVR:
        return float(OVR[k2])
    path = '%s/%s.mp3' % (SRC, key)
    if key not in cache:
        r = asr_words(path, W + '/work/asr_%s.json' % key)
        cache[key] = r
    r = cache[key]
    tw_raw = text_words(s, j)
    tw, emap = expand_muq(tw_raw)
    aw = [x['norm'] for x in r['words']]
    mp = align(aw, tw)
    off_e = emap.get(off, off)
    if off_e in mp:
        return r['words'][mp[off_e]]['start']
    # interpolate from nearest aligned neighbours
    lo = max([k for k in mp if k < off_e], default=None)
    hi = min([k for k in mp if k > off_e], default=None)
    if lo is not None and hi is not None:
        t0, t1 = r['words'][mp[lo]]['start'], r['words'][mp[hi]]['start']
        return t0 + (t1 - t0) * (off_e - lo) / (hi - lo)
    if lo is not None:
        return r['words'][mp[lo]]['start']
    if hi is not None:
        return r['words'][mp[hi]]['start']
    return 0.0


def normalize_wav(wav_in, wav_out):
    p1 = subprocess.run(['ffmpeg', '-v', 'info', '-nostats', '-i', wav_in, '-af',
                         'loudnorm=I=%g:TP=%g:LRA=11:print_format=json' % (TI, TP_T),
                         '-f', 'null', '-'], capture_output=True, text=True)
    m = _json_block(p1.stderr)
    flt = ('loudnorm=I=%g:TP=%g:LRA=11:measured_I=%s:measured_TP=%s:measured_LRA=%s:'
           'measured_thresh=%s:offset=%s:linear=true' % (
               TI, TP_T, m['input_i'], m['input_tp'], m['input_lra'],
               m['input_thresh'], m['target_offset']))
    p2 = subprocess.run(['ffmpeg', '-v', 'info', '-nostats', '-y', '-i', wav_in, '-af', flt,
                         '-ar', str(SR), '-ac', '2', '-c:a', 'pcm_s16le', wav_out],
                        capture_output=True, text=True)
    if p2.returncode:
        raise RuntimeError(p2.stderr[-500:])


def write_wav(path, x):
    import wave
    with wave.open(path, 'wb') as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(SR)
        f.writeframes(x.astype(np.int16).tobytes())


def measure(mp3):
    p = subprocess.run(['ffmpeg', '-v', 'info', '-nostats', '-i', mp3, '-af',
                        'loudnorm=I=-19:TP=-1.5:print_format=json', '-f', 'null', '-'],
                       capture_output=True, text=True)
    m = _json_block(p.stderr)
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', mp3, '-f', 's16le', '-ac', '2',
                          '-ar', str(SR), '-'], capture_output=True).stdout
    x = np.frombuffer(raw, dtype=np.int16)
    clip = int((np.abs(x.astype(np.int32)) >= 32767).sum())
    d = float(subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration',
                              '-of', 'csv=p=0', mp3], capture_output=True, text=True).stdout.strip())
    return {'lufs': float(m['input_i']), 'tp': float(m['input_tp']), 'duration': round(d, 4),
            'clip': clip}


def build(surahs, force=False):
    P = json.load(open(W + '/work/plan.json'))
    P = {int(k): v for k, v in P.items()}
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(TMP, exist_ok=True)
    made = []
    for s in surahs:
        for it in P[s]:
            key = it['out']
            dst = '%s/%s.mp3' % (OUT, key)
            if os.path.exists(dst) and not force:
                continue
            segs = it['segs']
            if it['kind'] == 'copy':
                src = '%s/%s.mp3' % (SRC, segs[0]['file'])
                if os.path.abspath(src) == os.path.abspath(dst):
                    made.append((key, 'inplace', dur(segs[0]['file'])))
                    continue
                shutil.copyfile(src, dst)
                made.append((key, 'copy', dur(segs[0]['file'])))
                continue
            # decode + slice + concat
            chunks = []
            for sg in segs:
                path = '%s/%s.mp3' % (SRC, sg['file'])
                x = decode_raw(path)
                t0 = 0.0
                t1 = len(x) / float(SR)
                if isinstance(sg['lo'], (list, tuple)):
                    env, _ = env_db(x)
                    k2 = '%s:%d' % (sg['file'], sg['lo'][1])
                    if k2 in OVR:
                        t0 = float(OVR[k2])
                    else:
                        t = word_time(sg['file'], s, sg['wj'], sg['lo'][1])
                        t0 = quiet_cut(env, t)
                if isinstance(sg['hi'], (list, tuple)):
                    env, _ = env_db(x)
                    k2 = '%s:%d' % (sg['file'], sg['hi'][1])
                    if k2 in OVR:
                        t1 = float(OVR[k2])
                    else:
                        t = word_time(sg['file'], s, sg['wj'], sg['hi'][1])
                        t1 = quiet_cut(env, t)
                chunks.append(x[int(round(t0 * SR)):int(round(t1 * SR))])
            y = np.concatenate(chunks)
            wav = '%s/%s.wav' % (TMP, key)
            wn = '%s/%s.n.wav' % (TMP, key)
            write_wav(wav, y)
            normalize_wav(wav, wn)
            r = subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', wn, '-ar', str(SR), '-ac', '2',
                                '-c:a', 'libmp3lame', '-b:a', '64k', dst], capture_output=True, text=True)
            if r.returncode:
                raise RuntimeError(r.stderr[-400:])
            for f in (wav, wn):
                os.remove(f)
            made.append((key, it['kind'], round(len(y) / float(SR), 3)))
    return made


if __name__ == '__main__':
    cmd = sys.argv[1]
    surahs = [int(x) for x in sys.argv[2].split(',')]
    if cmd == 'plan':
        summarize(plan(surahs))
    elif cmd == 'build':
        t0 = time.time()
        made = build(surahs, force='--force' in sys.argv)
        print('built', len(made), 'in %.1fs' % (time.time() - t0))
        short = [(k, t, d) for k, t, d in made if d < 1.0]
        print('suspiciously short:', short)
