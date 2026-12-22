import sys,json
import numpy as np
from sim.track import Track


def metrics(run):
    t, distance, offset, off, lost, look, wheel, speed, ms = np.array(run["rows"]).T
    jumps = np.diff(wheel)
    flips = (wheel[:-1]-50)*(wheel[1:]-50) < 0
    duration = max(np.diff(np.r_[-1, np.where(lost == 0)[0], len(t)])-1)*.04
    track = Track.load(run['track'])
    events = []
    for sign in (1, -1):
        active = track.curvature*sign > 1
        starts, ends = np.where(np.diff(np.r_[0, active, 0]))[0].reshape(-1, 2).T
        for a,b in zip(starts, ends):
            if (b-a)*track.SPACING < .1:
                continue
            start, end = a*track.SPACING, b*track.SPACING
            ids = np.where((distance>=start)&(distance<end))[0]
            if not len(ids):
                continue
            i = ids[0]
            ok = distance[ids].max() >= end-.03 and not off[ids].any()
            hit = np.where((t>=t[i]-.5)&(t<t[i])&(-sign*look>.1)&(lost==0))[0]
            events.append((sign,ok,t[i]-t[hit[0]] if len(hit) else 0))
    return [len(t), lost.sum(), duration, sum(flips & (abs(jumps)>35)), sum(abs(look)>1),
            sum(jumps**2), max(abs(offset))*100, run['laps'] and not run['violations'],
            run['departures'], run['seconds']],events,ms


for f in sys.argv[1:]:
    rows = list(map(json.loads,open(f)))
    if not rows:continue
    print(f,len(rows))
    scores,events,ms=zip(*(metrics(r) for r in rows))
    for r,v in zip(rows,scores):
        print(r['track'],r['seed'],*np.round(v[1:5]+v[6:],2))
    a=np.array(scores)
    n,l,_,fl,out,sq,_,clean,dep,_=a.sum(axis=0)
    turns=np.array(sum(events,[]))
    print('loss%,longest,flips,out,rms,peak,clean,departures,mean,p95,lead',np.round([l/n*100,a[:,2].max(),fl,out,np.sqrt(sq/(n-len(a))),a[:,6].max(),clean,dep,np.mean(np.concatenate(ms)),np.percentile(np.concatenate(ms),95),turns[:,2].mean()],4))
    for sign in (1,-1):
        group=turns[turns[:,0]==sign]
        print(sign,group[:,1].sum(),len(group))
