# Fr d-channel fit, step 1: a1..a4, rc[2] to the NIST J-averaged nd energies (6d, 7d, 8d, 10d, 12d, 14d), from the Cs values.
# A level the solver cannot find costs 1e5 cm-1 (above any real miss: Cs's parameters put 6d 15700 cm-1 too deep).
# Writes fitd.json (start of fitd2.py). About 5 min.
import sys,os,json,time; from pathlib import Path; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from frmodel import *
import numpy as np
from scipy.optimize import least_squares
CM=219474.63; L=2; NS=[6,7,8,10,12,14]; JS=(1.5,2.5)
free=[("a1",L),("a2",L),("a3",L),("a4",L),("rc",L)]
p0=np.array([CS[k][L] for k,_ in free])
sd=np.array([0.8*abs(p0[0]),0.8*abs(p0[1]),3*abs(p0[2])+5,1.0,0.5*abs(p0[4])])
def mk(x):
    mp=base_mp()
    for (k,i),v in zip(free,x): mp[k][i]=float(v)
    return mp
def _bs(m,n,j):
    try: return m.bound_state(n,L,j,1/np.sqrt(-2*m.energy_ha(n,L,j)))[0]
    except RuntimeError: return m.bound_state(n,L,j,None)[0]
def res(x):
    m=FrModel(mk(x),PARAMS); out=[]
    for n in NS:
        w=[2*j+1 for j in JS]
        try:
            em=sum(wi*_bs(m,n,j) for wi,j in zip(w,JS))/sum(w)
            ee=sum(wi*m.energy_ha(n,L,j) for wi,j in zip(w,JS))/sum(w)
            out.append((em-ee)*CM)
        except RuntimeError:
            out.append(1e5)
    return np.concatenate([np.array(out), (x-p0)/sd])
t=time.time()
r=least_squares(res,p0,diff_step=1e-3,x_scale=np.maximum(np.abs(p0),0.3),max_nfev=60)
print("x",list(np.round(r.x,6)),"nfev",r.nfev,"t",round(time.time()-t))
print("resid cm-1",np.round(r.fun[:len(NS)],2))
Path(os.path.dirname(os.path.abspath(__file__)),"fitd.json").write_text(json.dumps(dict(x=list(map(float,r.x)))),encoding="utf-8")
