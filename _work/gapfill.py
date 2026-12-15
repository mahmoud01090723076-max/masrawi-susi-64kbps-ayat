"""Detect ASR gaps with speech, re-transcribe the slice, accept only if the
alignment's matched-word count increases."""
import json, os, sys, wave
import numpy as np
sys.path.insert(0, "/downloads/susi/pipe")
from pipe import decode, asr_model, align
from qdata import Quran, norm_ar
SR = 22050
Q = "/downloads/susi/pipe"
WB = "/downloads/susi/work/b3"

def rms(v):
    if not len(v): return -99.0
    m = v.astype(np.float32).mean(axis=1) / 32768.0
    return 20 * np.log10(max(float(np.sqrt((m ** 2).mean())), 1e-9))

def transcribe(x, t0, t1):
    seg = x[int(t0 * SR):int(t1 * SR)].astype(np.float32).mean(axis=1)
    n = int(round(len(seg) * 16000 / SR))
    y = np.interp(np.linspace(0, len(seg) - 1, n), np.arange(len(seg)), seg).astype(np.int16)
    with wave.open("/tmp/g.wav", "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(y.tobytes())
    m = asr_model()
    segs, _ = m.transcribe("/tmp/g.wav", language="ar", word_timestamps=True, beam_size=5,
                           vader_filter=False) if False else m.transcribe("/tmp/g.wav", language="ar",
                           word_timestamps=True, beam_size=5, vad_filter=False, condition_on_previous_text=False)
    out = []
    for s in segs:
        for wd in (s.words or []):
            t = wd.word.strip(); nn = norm_ar(t)
            if nn:
                out.append({"start": round(wd.start + t0, 3), "end": round(wd.end + t0, 3), "text": t, "norm": nn})
    return out

def main(pages):
    q = Quran(Q + "/hafs.json")
    for p in pages:
        c = "%s/asr_%d.json" % (WB, p)
        a = json.load(open(c)); w = a["words"]
        x = decode("/downloads/susi/pages/Page_%03d.mp3" % p)
        dur = len(x) / SR
        gaps, prev = [], 0.0
        for ww in w:
            if ww["start"] - prev > 2.0: gaps.append((prev, ww["start"]))
            prev = max(prev, ww["end"])
        if dur - prev > 2.0: gaps.append((prev, dur))
        added, rep = [], []
        for (t0, t1) in gaps:
            lvl = rms(x[int((t0 + 0.15) * SR):int((t1 - 0.15) * SR)])
            if lvl <= -34: rep.append((round(t0,1), round(t1,1), "silence")); continue
            got = transcribe(x, max(0, t0 - 0.2), min(dur, t1 + 0.2))
            keep = [g for g in got if t0 + 0.05 <= g["start"] <= t1 - 0.05]
            rep.append((round(t0,1), round(t1,1), len(keep)))
            added += keep
        if added:
            ayahs = q.ayahs_on_page(p)
            exp = []
            for ai in ayahs:
                for ww in q.ayah_words(ai): exp.append(norm_ar(ww))
            before = len(align(exp, [z["norm"] for z in w]))
            cand = sorted(w + added, key=lambda z: z["start"])
            after = len(align(exp, [z["norm"] for z in cand]))
            if after > before:
                a["words"] = cand; json.dump(a, open(c, "w"), ensure_ascii=False)
                print("page %d: +%d words (%d -> %d matched) %s" % (p, len(added), before, after, rep), flush=True)
            else:
                print("page %d: rejected (%d -> %d) %s" % (p, before, after, rep), flush=True)
        elif rep:
            print("page %d: gaps but no words %s" % (p, rep), flush=True)
    print("gapfill done")

if __name__ == "__main__":
    main([int(v) for v in sys.argv[1].split(",")] if len(sys.argv) > 1 else range(507, 535))
