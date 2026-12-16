# Fr d-channel fit, step 2: the d parameters and the d spin-orbit scale (so_scale_d) together, to the J-resolved NIST
# 6d, 7d, 8d, 10d, 12d, 14d, from fitd.json. Writes fitd2.json (shipped: exact.MARINESCU['Fr'] l = 2, so_scale_d 0.2804).
# About 8 min. Residuals: 6d +-5, 7d +-11, 8d +-7, 10d-14d <= 3 cm-1.
import sys,os,json,time; from pathlib import Path; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from frmodel import *
import numpy as np
from scipy.optimize import least_squares
CM=219474.63; L=2; NS=[6,7,8,10,12,14]; JS=(1.5,2.5)
x0=json.loads(Path(os.path.dirname(os.path.abspath(__file__)),"fitd.json").read_text(encoding="utf-8"))["x"]+[0.3]
free=[("a1",L),("a2",L),("a3",L),("a4",L),("rc",L)]
cs=np.array([CS[k][L] for k,_ in free]); sd=np.array([0.8*abs(cs[0]),0.8*abs(cs[1]),3*abs(cs[2])+5,1.0,0.5*abs(cs[4])])
class M(FrModel):
    dso=1.0
    def potential(self,l,j,r):
        v=super().potential(l,j,r)
        if l!=2: return v
        vc=self._vc(l,r); return vc+(v-vc)*self.dso
def mk(x):
    mp=base_mp()
    for (k,i),v in zip(free,x[:5]): mp[k][i]=float(v)
    m=M(mp,PARAMS); m.dso=float(x[5]); return m
def _bs(m,n,j):
    try: return m.bound_state(n,L,j,1/np.sqrt(-2*m.energy_ha(n,L,j)))[0]
    except RuntimeError: return m.bound_state(n,L,j,None)[0]
def res(x):
    m=mk(x); out=[]
    for n in NS:
        for j in JS:
            try: out.append((_bs(m,n,j)-m.energy_ha(n,L,j))*CM)
            except RuntimeError: out.append(1e5)
    return np.concatenate([np.array(out),(np.array(x[:5])-cs)/sd])
t=time.time()
r=least_squares(res,np.array(x0),diff_step=1e-3,x_scale=np.maximum(np.abs(x0),0.1),bounds=([-np.inf]*5+[0.0],[np.inf]*5+[2.0]),max_nfev=80)
print("x",[round(float(v),6) for v in r.x],"nfev",r.nfev,"t",round(time.time()-t))
print("resid cm-1 (3/2,5/2 per n)",np.round(r.fun[:2*len(NS)],2))
Path(os.path.dirname(os.path.abspath(__file__)),"fitd2.json").write_text(json.dumps(dict(x=list(map(float,r.x[:5])),dso=float(r.x[5]))),encoding="utf-8")
