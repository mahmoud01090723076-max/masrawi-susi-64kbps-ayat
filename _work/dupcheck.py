"""Page-boundary duplication check on cached ASR.
Flags a boundary if (a) longest common word block >= 4, or
(b) SequenceMatcher ratio on last30/first30 >= 0.35, or (c) total matched words >= 6.
"""
import json,sys,os,difflib
W=sys.argv[1] if len(sys.argv)>1 else '/downloads/susi/work/b3'
if len(sys.argv)>2 and '-' in sys.argv[2]:
    a,b=sys.argv[2].split('-'); pages=list(range(int(a),int(b)+1))
else:
    pages=sorted(int(f[4:7]) for f in os.listdir(W) if f.startswith('asr_'))
def load(p):
    d=json.load(open(os.path.join(W,'asr_%03d.json'%p)))
    return [(w['start'],w['end'],w['norm']) for w in d['words']], d['duration']
hits=[]
for a,b in zip(pages,pages[1:]):
    pa,pb=os.path.join(W,'asr_%03d.json'%a),os.path.join(W,'asr_%03d.json'%b)
    if not (os.path.exists(pa) and os.path.exists(pb)): continue
    wa,da=load(a); wb,db=load(b)
    ta=[w[2] for w in wa[-40:]]; tb=[w[2] for w in wb[:40]]
    sm=difflib.SequenceMatcher(None,ta,tb,autojunk=False)
    blocks=sm.get_matching_blocks()
    m=max(blocks,key=lambda x:x.size)
    tot=sum(x.size for x in blocks)
    r30=difflib.SequenceMatcher(None,[w[2] for w in wa[-30:]],[w[2] for w in wb[:30]],autojunk=False).ratio()
    flag = m.size>=4 or r30>=0.35 or tot>=8
    tag='DUP' if flag else '   '
    print('%d->%d %s block=%2d total=%2d r30=%.2f'%(a,b,tag,m.size,tot,r30))
    if flag:
        ia=len(wa)-40+m.a if len(wa)>=40 else m.a
        hits.append((a,b,m.size,wa[max(0,ia)][0],wb[m.b][0],wb[min(m.b+m.size-1,len(wb)-1)][1],r30))
print('checked %d boundaries, %d flagged'%(len(pages)-1,len(hits)))
for h in hits: print('  %d->%d block=%d pageA_from=%.2f pageB %.2f-%.2f r30=%.2f'%h)
