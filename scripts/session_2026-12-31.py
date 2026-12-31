#!/usr/bin/env python3
# Claude Science — the python cells of one conversation, exported 2026-12-31 04:13 UTC
# assembled by Claude Science from its record of each cell (the cell's code as read back after it ran) — the code that RAN, nothing re-derived but for ACCOUNT-ID-REMOVED, which stands for an account's folder in a path, and for a cell marked kept, which stands indented inside try/except and ends with the statement that failed; run it top to bottom in one interpreter

# ── cell 1 · run_krdgy3cs0awj808m8qtagcx35t · succeeded ─────────────────────────────────────────────
import json, os, numpy as np
R='/home/claude/cywon-commits/lozenge-quantum-tiling/data/paper/'
def show(o,d=0,mx=3):
    if isinstance(o,dict):
        for k,v in list(o.items())[:25]:
            print('  '*d+str(k), type(v).__name__, (len(v) if hasattr(v,'__len__') else v) if not isinstance(v,(int,float,str)) else v)
            if d<mx and isinstance(v,(dict,)): show(v,d+1,mx)
    elif isinstance(o,list):
        print('  '*d+'list',len(o)); 
        if o: show(o[0],d+1,mx)
for f in ['staircase_v8.json','lswt_M15.json','lswt_M111.json','stair_boot.json']:
    print('==',f, os.path.getsize(R+f)); show(json.load(open(R+f)),0,2)

# ── cell 2 · run_cmmx8n8ghrzw0sdfa05c3hm0cx · succeeded ─────────────────────────────────────────────
import json, os, glob, pickle, sys, numpy as np
D='/home/claude/cywon-commits/lozenge-quantum-tiling/data/'
st=json.load(open(D+'paper/staircase_v8.json'))
print('steps',st['steps']); print('path',st['path'])
# ---- locate structures
cands={}
for f in glob.glob(D+'paper/lswt_M*.json')+glob.glob(D+'qnew/lswtbest_M*.json')+glob.glob(D+'paper/fluct_structs.json'):
    try:
        o=json.load(open(f)); print(os.path.relpath(f,D), list(o.keys())[:12] if isinstance(o,dict) else type(o))
    except Exception as e: print(f,e)
for f in ['paper/structs_v8.pkl','paper/structs_L36.pkl']:
    sys.path.insert(0,'/home/claude/cywon-commits/lozenge-quantum-tiling/code')
    try:
        o=pickle.load(open(D+f,'rb')); print(f,type(o), list(o.keys()) if isinstance(o,dict) else len(o))
        if isinstance(o,dict):
            for k,v in o.items(): print('  ',k,type(v), (list(v.keys()) if isinstance(v,dict) else (getattr(v,'__dict__',{}).keys())))
    except Exception as e: print(f,'ERR',repr(e))

# ── cell 3 · run_zx3146y7z8nzc0q66w9r6nym48 · succeeded ─────────────────────────────────────────────
import numpy as np, pickle, json, scipy.sparse as sp, scipy.sparse.linalg as spl
from collections import deque
D='/home/claude/cywon-commits/lozenge-quantum-tiling/data/'
st=json.load(open(D+'paper/staircase_v8.json'))
S36=pickle.load(open(D+'paper/structs_L36.pkl','rb')); S8=pickle.load(open(D+'paper/structs_v8.pkl','rb'))
structs={k:(36,v) for k,v in S36.items()}
structs.update({k:(v['L'],set(map(tuple,v['removed']))) for k,v in S8.items()})
DIRS=[(1,0),(0,1),(-1,1)]
A=np.array([[1,0],[0.5,np.sqrt(3)/2],[-0.5,np.sqrt(3)/2]])   # unit vectors of the 3 bond directions

def analyse(L,removed):
    N=L*L; idx=lambda i,j:(i%L)*L+(j%L)
    rem={tuple(sorted(e)) for e in removed}
    fr=np.zeros((N,3),bool)             # fr[n,d]: bond n -> n+DIRS[d] frustrated
    for i in range(L):
        for j in range(L):
            n=idx(i,j)
            for d,(di,dj) in enumerate(DIRS):
                fr[n,d]=tuple(sorted((n,idx(i+di,j+dj)))) in rem
    assert fr.sum()==N, (fr.sum(),N)
    # one frustrated bond per triangle
    for i in range(L):
        for j in range(L):
            up=fr[idx(i,j),0]+fr[idx(i,j),1]+fr[idx(i+1,j),2]
            dn=fr[idx(i,j+1),0]+fr[idx(i+1,j),1]+fr[idx(i+1,j),2]
            assert up==1 and dn==1
    # Ising spins by BFS over satisfied bonds
    sg=np.zeros(N,int); sg[0]=1; q=deque([0])
    nb=lambda n,d,s: idx(n//L+s*DIRS[d][0], n%L+s*DIRS[d][1])
    while q:
        u=q.popleft()
        for d in range(3):
            for s,src in ((1,u),(-1,nb(u,d,-1))):
                v=nb(u,d,s); f=fr[src,d]
                val=sg[u] if f else -sg[u]
                if sg[v]==0: sg[v]=val; q.append(v)
                else: assert sg[v]==val
    mu=abs(sg.sum())/N                    # M/M_sat ; m=mu/2
    if sg.sum()<0: sg=-sg
    # coordination and v
    z=np.zeros(N,int); V=np.zeros((N,2))
    for n in range(N):
        for d in range(3):
            m_=nb(n,d,1)
            if fr[n,d]: V[n]+=A[d]; V[m_]-=A[d]
            else: z[n]+=1; z[m_]+=1
    v=(V**2).sum(1)
    assert np.allclose(v,np.round(v)) and set(np.round(v).astype(int))<={0,1}
    # kernel formula
    zeta=(z-4).reshape(L,L); zq=np.fft.fft2(zeta)/N
    n1,n2=np.meshgrid(np.arange(L),np.arange(L),indexing='ij')
    qa=[2*np.pi*n1/L, 2*np.pi*n2/L, 2*np.pi*(n2-n1)/L]
    qb=[qa[1]-qa[0]/2, qa[2]-qa[1]/2, -qa[0]-qa[2]/2]
    om=4*sum((np.cos(qa[a]/2)-np.cos(qb[a]))**2 for a in range(3))
    om[0,0]=np.inf
    assert om[om<np.inf].min()>1e-9
    c_kernel=18*(np.abs(zq)**2/om).sum()
    # direct least squares: bonds u_b = (u_j-u_i).e + e.eps.e ; minimise sum(-s_b u_b + u_b^2/2), s=+1 frustrated
    rows=[];cols=[];vals=[];s=np.zeros(3*N)
    for n in range(N):
        for d in range(3):
            b=3*n+d; m_=nb(n,d,1); e=A[d]
            for c_ in range(2):
                rows+= [b,b]; cols+=[2*m_+c_,2*n+c_]; vals+=[e[c_],-e[c_]]
            for k,val in enumerate((e[0]**2,e[1]**2,2*e[0]*e[1])):
                rows.append(b); cols.append(2*N+k); vals.append(val)
            s[b]=1 if fr[n,d] else -1
    B=sp.csr_matrix((vals,(rows,cols)),shape=(3*N,2*N+3))
    x=spl.lsqr(B,s,atol=1e-13,btol=1e-13,iter_lim=20000)[0]
    c_direct=0.5*((s-B@x)**2).sum()/N
    # folds: satisfied edge whose two adjacent triangles have different frustrated-bond axis
    def tri_axis_up(i,j):   # up triangle at (i,j)
        return 0 if fr[idx(i,j),0] else (1 if fr[idx(i,j),1] else 2)
    def tri_axis_dn(i,j):   # down triangle (i+1,j),(i,j+1),(i+1,j+1)
        return 0 if fr[idx(i,j+1),0] else (1 if fr[idx(i+1,j),1] else 2)
    folds=0
    for i in range(L):
        for j in range(L):
            n=idx(i,j)
            if not fr[n,0]: folds+= tri_axis_up(i,j)!=tri_axis_dn(i,j-1)
            if not fr[n,1]: folds+= tri_axis_up(i,j)!=tri_axis_dn(i-1,j)
            if not fr[idx(i+1,j),2]: folds+= tri_axis_up(i,j)!=tri_axis_dn(i,j)
    F=folds/N
    up=sg>0
    zs={k:int((z==k).sum()) for k in (3,4,5,6)}
    n4s=((z==4)&(np.round(v)==0)).sum()/N
    cond_fold=bool((z[~up]>=4).all() and (z[up]<=4).all() and ((z!=4)|(np.round(v)==0)).all())
    red_lhs=((z==5)&~up).sum()/N
    red_rhs=2*n4s+2*((z==5)&up).sum()/N+6*((z==6)&up).sum()/N+3*((z==3)&~up).sum()/N
    return dict(L=L,mu=mu,x=3*mu,c=c_kernel,c_direct=c_direct,v=v.mean(),v_bound=1-3*mu,F=F,F_bound=6*mu,
                F_z=1.5*np.abs(z-4).mean(),varz_bound=2/3*z.var(),zs=zs,n4_straight=n4s,fold_eq=cond_fold,red_lhs=red_lhs,red_rhs=red_rhs)

res={}
order=['square','M111','M19','M17','M6','M15','M14','M3','M2','M35','M23','dice']
print(f"{'key':7s}{'L':>3s}{'M/Md':>7s}{'c_kern':>8s}{'c_lsq':>8s}{'>=2/3Var':>9s}{'<v>':>7s}{'bound':>7s}{'F':>7s}{'bound':>7s} fold_eq  z3/z4/z5/z6  n5min<=rhs")
for k in order:
    L,rem=structs[k]; r=analyse(L,rem); res[k]=r
    assert abs(r['mu']/2-st['points'][k]['m'])<1e-9, (k,r['mu']/2,st['points'][k]['m'])
    print(f"{k:7s}{L:3d}{r['x']:7.4f}{r['c']:8.4f}{r['c_direct']:8.4f}{r['varz_bound']:9.4f}{r['v']:7.4f}{r['v_bound']:7.4f}{r['F']:7.4f}{r['F_bound']:7.4f} {str(r['fold_eq']):7s} {r['zs'][3]}/{r['zs'][4]}/{r['zs'][5]}/{r['zs'][6]}  {r['red_lhs']:.4f}<={r['red_rhs']:.4f}")
os_=__import__('os'); os_.makedirs(os_.environ['CS_WORKDIR']+'/.cache',exist_ok=True)
json.dump({k:{a:(float(b) if not isinstance(b,(dict,bool)) else b) for a,b in r.items()} for k,r in res.items()}, open(os_.environ['CS_WORKDIR']+'/.cache/elastic_costs.json','w'))

# ── cell 4 · run_z5ehgy9y5v51b1crmz1d0nant8 · succeeded ─────────────────────────────────────────────
import os, json, numpy as np
el=json.load(open(os.environ['CS_WORKDIR']+'/.cache/elastic_costs.json'))
keys=['square','M111','M19','M17','M6','M15','M14','M3','M2','M35','M23','dice']
lab={'square':'0','M111':'1/11','M19':'1/9','M17':'1/7','M6':'1/6','M15':'1/5','M14':'1/4','M3':'1/3','M2':'1/2','M35':'3/5','M23':'2/3','dice':'1'}
m=np.array([st['points'][k]['m'] for k in keys]); e=np.array([st['points'][k]['e'] for k in keys]); er=np.array([st['points'][k]['er'] for k in keys])
c=np.array([el[k]['c'] for k in keys]); v=np.array([el[k]['v'] for k in keys]); F=np.array([el[k]['F'] for k in keys])
v_pin=v.copy(); v_pin[0]=1.0   # zigzag stripe: same graph and quantum energy as the straight one at J'=0, v=1
def hull(m,E):
    o=np.argsort(m); h=[]
    for i in o:
        while len(h)>=2 and (E[h[-1]]-E[h[-2]])*(m[i]-m[h[-2]])>=(E[i]-E[h[-2]])*(m[h[-1]]-m[h[-2]]): h.pop()
        h.append(i)
    return h
def describe(E):
    h=hull(m,E); fields=[(E[b]-E[a])/(m[b]-m[a]) for a,b in zip(h[:-1],h[1:])]
    return ' -> '.join(lab[keys[i]] for i in h), [round(x,3) for x in fields]
print('QMC depth below square-dice chord (1e-3 J) and excess acoustic cost above chord:')
ch=lambda y: y-(y[0]+(y[-1]-y[0])*m/m[-1])
for k,de,dc,s in zip(keys,ch(e)*1e3,ch(c),er*1e3): print(f"  {lab[k]:5s} de={de:7.2f}({s:.2f})  dc={dc:6.3f}  c/x={(el[k]['c']/el[k]['x'] if el[k]['x'] else 0):6.2f}  g*chord={(-de*1e-3/dc if dc>0 else np.nan):.4f}")
print('\nACOUSTIC  e + g c')
for g in [0,0.0005,0.001,0.002,0.003,0.005,0.0075,0.01,0.015,0.02,0.03,0.04,0.05]:
    p,f=describe(e+g*c); print(f"  g={g:<7} {p:42s} h={f}")
# vanishing point of each phase: scan
gs=np.linspace(0,0.08,8001); last={}
for g in gs:
    for i in hull(m,e+g*c): last[keys[i]]=g
print('  last g on hull:',{lab[k]:round(x,4) for k,x in last.items() if k not in('square','dice')})
print('\nPINNED  e - gs v   (square = zigzag, v=1)')
for g in [0,0.005,0.01,0.02,0.04]:
    p,f=describe(e-g*v_pin); print(f"  gs={g:<6} {p:42s} h={f}")
last={}
for g in gs:
    for i in hull(m,e-g*v_pin): last[keys[i]]=g
print('  last gs on hull:',{lab[k]:round(x,4) for k,x in last.items() if k not in('square','dice')})
print('\nFULLY BUCKLED  e + lam F   (lam = 8 kappa_b x)')
for g in [0,0.002,0.005,0.01,0.02]:
    p,f=describe(e+g*F); print(f"  lam={g:<6} {p:42s} h={f}")
last={}
for g in gs:
    for i in hull(m,e+g*F): last[keys[i]]=g
print('  last lam on hull:',{lab[k]:round(x,4) for k,x in last.items() if k not in('square','dice')})
import csv
with open('elastic_costs_paperI_crystals.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['crystal_M_over_Mdice','L','m_per_site','e_QMC_J','e_QMC_err_J','c_acoustic_Eel_per_Ng','c_direct_lsq','lower_bound_2over3_Varz','v_pinned','v_bound','F_folds_per_site','F_bound','n_z3','n_z4','n_z5','n_z6'])
    for k in keys:
        r=el[k]; w.writerow([lab[k],int(r['L']),st['points'][k]['m'],st['points'][k]['e'],st['points'][k]['er'],round(r['c'],5),round(r['c_direct'],5),round(r['varz_bound'],5),round(r['v'],5),round(r['v_bound'],5),round(r['F'],5),round(r['F_bound'],5)]+[r['zs'][z] for z in '3456'])

# ── added by Claude Science, not run in the chat ──
# These cells ran in separate Python sessions. Each __variables__ call simulates a session switch by saving, clearing or restoring variables (keep and back are cell numbers).
# If you re-run this file, the working directory, global random seeds, open figures and library settings will still carry over between cells.
def __variables__(keep, names, back, saved={}):
    now = __import__("sys")._getframe(1).f_locals
    if keep:
        saved[keep] = {**now}
    for n in names.split():
        now.pop(n, None)
    now.update({**saved.pop(back, {}), **now})

# ── A separate Python from here: the variables above aren't in it ──
__variables__(keep=0, names="A D DIRS L S36 S8 c e el f g gs i k keys lab o p r rem s structs v w", back=0)

# ── cell 5 · run_1dg2qhs4v8rpr3dq7w5e5pdt31 · succeeded ─────────────────────────────────────────────
import numpy as np, pickle, json, os, csv, scipy.sparse as sp, scipy.sparse.linalg as spl
D='/home/claude/cywon-commits/lozenge-quantum-tiling/data/'
S36=pickle.load(open(D+'paper/structs_L36.pkl','rb')); S8=pickle.load(open(D+'paper/structs_v8.pkl','rb'))
structs={k:(36,v) for k,v in S36.items()}; structs.update({k:(v['L'],set(map(tuple,v['removed']))) for k,v in S8.items()})
el=json.load(open(os.environ['CS_WORKDIR']+'/.cache/elastic_costs.json'))
DIRS=[(1,0),(0,1),(-1,1)]; A=np.array([[1,0],[0.5,np.sqrt(3)/2],[-0.5,np.sqrt(3)/2]])
keys=['square','M111','M19','M17','M6','M15','M14','M3','M2','M35','M23','dice']
lab={'square':'0','M111':'1/11','M19':'1/9','M17':'1/7','M6':'1/6','M15':'1/5','M14':'1/4','M3':'1/3','M2':'1/2','M35':'3/5','M23':'2/3','dice':'1'}
w=np.exp(2j*np.pi/3)
out={}
for k in keys:
    L,removed=structs[k]; N=L*L; idx=lambda i,j:(i%L)*L+(j%L)
    rem={tuple(sorted(e)) for e in removed}; fr=np.zeros((N,3),bool)
    for i in range(L):
        for j in range(L):
            for d,(di,dj) in enumerate(DIRS): fr[idx(i,j),d]=tuple(sorted((idx(i,j),idx(i+di,j+dj)))) in rem
    f=fr.mean(0)                         # fraction of bonds of each direction that are frustrated; sums to 1
    psi=(f*w**np.arange(3)).sum()        # e^{2i theta_a}, theta = 0, 60, 120 deg
    # direct least squares including uniform strain (units x = alpha J S^2 / k)
    rows=[];cols=[];vals=[];s=np.zeros(3*N)
    for n in range(N):
        i,j=divmod(n,L)
        for d,(di,dj) in enumerate(DIRS):
            b=3*n+d; m_=idx(i+di,j+dj); e=A[d]
            for c_ in range(2): rows+=[b,b]; cols+=[2*m_+c_,2*n+c_]; vals+=[e[c_],-e[c_]]
            for q,val in enumerate((e[0]**2,e[1]**2,2*e[0]*e[1])): rows.append(b); cols.append(2*N+q); vals.append(val)
            s[b]=1 if fr[n,d] else -1
    x=spl.lsqr(sp.csr_matrix((vals,(rows,cols)),shape=(3*N,2*N+3)),s,atol=1e-13,btol=1e-13,iter_lim=20000)[0]
    exx,eyy,exy=x[2*N:]
    pred=-np.eye(2)/3+(8/3)*sum(f[a]*(np.outer(A[a],A[a])-np.eye(2)/2) for a in range(3))
    assert np.allclose([[exx,exy],[exy,eyy]],pred,atol=2e-6), (k,exx,eyy,exy,pred)
    shear=np.hypot((exx-eyy)/2,exy)      # deviatoric eigenvalue
    assert abs(shear-4/3*abs(psi))<2e-6 and abs(exx+eyy+2/3)<2e-6
    cub=4/3*(1-abs(psi)**2)
    assert el[k]['c']<=cub+1e-6
    out[k]=dict(f=f,psi=psi,shear=shear,cub=cub,c=el[k]['c'])
    print(f"{lab[k]:5s} f=({f[0]:.3f},{f[1]:.3f},{f[2]:.3f}) |psi|={abs(psi):.4f} axis={np.degrees(np.angle(psi))/2%180:6.1f}deg shear/x={shear:.4f} trace/x={exx+eyy:+.4f}  c={el[k]['c']:.4f} <= (4/3)(1-|psi|^2)={cub:.4f}  q!=0 gain={cub-el[k]['c']:.4f}")
def images(p): return [q for r in range(3) for q in (p*w**r, np.conj(p)*w**r)]
def jump(a,b):
    d=[(abs(q-out[a]['psi']),q) for q in images(out[b]['psi'])]
    dmin,q=min(d,key=lambda t:t[0]); dmax=max(d,key=lambda t:t[0])[0]
    ax=np.degrees(np.angle(q-out[a]['psi']))/2 if dmin>1e-9 else np.nan
    return dmin,dmax,ax
paths={'no elasticity':['square','M111','M19','M14','M3','M35','dice'],'acoustic g=0.003-0.015J':['square','M15','M35','dice'],'acoustic g=0.02-0.04J':['square','M35','dice'],'acoustic g=0.05J':['square','dice'],'pinned gs>=0.01J':['square','M3','M35','dice']}
rowsout=[]
for name,p in paths.items():
    print('\n'+name)
    for a,b in zip(p[:-1],p[1:]):
        dmin,dmax,ax=jump(a,b)
        print(f"  {lab[a]:>5s} -> {lab[b]:5s} d|psi|: {abs(out[a]['psi']):.3f} -> {abs(out[b]['psi']):.3f}   min|dpsi|={dmin:.3f} (max {dmax:.3f})  shear jump/x={4/3*dmin:.3f}  habit lines at {((ax+45)%180 if ax==ax else float('nan')):.0f}, {((ax-45)%180 if ax==ax else float('nan')):.0f} deg")
        rowsout.append([name,lab[a],lab[b],round(abs(out[a]['psi']),4),round(abs(out[b]['psi']),4),round(dmin,4),round(dmax,4),round(4/3*dmin,4)])
with open('strain_order_parameter_paperI_crystals.csv','w',newline='') as fh:
    wr=csv.writer(fh); wr.writerow(['crystal_M_over_Mdice','f_dir0','f_dir60','f_dir120','abs_psi','shear_strain_over_x','trace_over_x','c_acoustic','c_upper_bound_4over3_1_minus_psi2'])
    for k in keys: o=out[k]; wr.writerow([lab[k]]+[round(v,5) for v in o['f']]+[round(abs(o['psi']),5),round(o['shear'],5),-0.66667,round(o['c'],5),round(o['cub'],5)])
with open('strain_jumps_by_transition.csv','w',newline='') as fh:
    wr=csv.writer(fh); wr.writerow(['path','from','to','abs_psi_from','abs_psi_to','min_abs_dpsi','max_abs_dpsi','min_shear_jump_over_x']); wr.writerows(rowsout)

# ── A separate Python from here: the variables above aren't in it ──
__variables__(keep=0, names="A D DIRS F L N R S8 a analyse ax b c c_ cols d e el enumerate f fr g gs hull i idx j k keys lab last m m_ n o out p psi q r rem removed rows s st v val vals w x", back=0)

# ── cell 6 · run_vxq2tzj75z55fyvt6125dm42dm · succeeded ─────────────────────────────────────────────
import json, os, glob
D='/home/claude/cywon-commits/lozenge-quantum-tiling/data/'
for f in sorted(glob.glob(D+'ce/*.json'))[:6]+[D+'ce/bloch_lswt_full36.json',D+'big_staircase.json']:
    try:
        o=json.load(open(f)); print(os.path.relpath(f,D), os.path.getsize(f), type(o).__name__, len(o))
        x=o[0] if isinstance(o,list) else o
        if isinstance(x,dict): print('   ',{k:(v if not isinstance(v,(list,dict)) else f'{type(v).__name__}[{len(v)}]') for k,v in list(x.items())[:12]})
    except Exception as e: print(f,repr(e))
print(len(glob.glob(D+'ce/*.json')), [os.path.basename(x) for x in glob.glob(D+'ce/*')][:40])
print(open('/home/claude/cywon-commits/lozenge-quantum-tiling/code/ce/bloch_all.py').read()[:1800])

# ── cell 7 · run_1vha1qgdd4snsxq2mqf0j6bk8h · succeeded ─────────────────────────────────────────────
import json, glob, os, sys, time, numpy as np
from collections import deque, defaultdict
D='/home/claude/cywon-commits/lozenge-quantum-tiling/data/'
DIRS=[(1,0),(0,1),(-1,1)]; A=np.array([[1,0],[0.5,np.sqrt(3)/2],[-0.5,np.sqrt(3)/2]])
class Cell:
    def __init__(s,p,q,sh): s.p,s.q,s.s=p,q,sh; s.N=p*q
    def idx(s,i,j):
        jj=j%s.q; k=(j-jj)//s.q; return ((i-k*s.s)%s.p)*s.q+jj
cache={}
def geom(p,q,s):
    if (p,q,s) in cache: return cache[(p,q,s)]
    C=Cell(p,q,s); N=C.N
    nb=np.array([[C.idx(n//q+di,n%q+dj) for (di,dj) in DIRS] for n in range(N)])
    nbm=np.array([[C.idx(n//q-di,n%q-dj) for (di,dj) in DIRS] for n in range(N)])
    ok=all(len({n,*nb[n],*nbm[n]})==7 for n in range(N))        # six distinct neighbours
    # reciprocal points and kernel
    I=np.array([n//q for n in range(N)]); J=np.array([n%q for n in range(N)])
    th=[(2*np.pi*k1/p,(2*np.pi*k2-s*2*np.pi*k1/p)/q) for k1 in range(p) for k2 in range(q)]
    ph=np.array([np.exp(-1j*(t1*I+t2*J)) for t1,t2 in th])/N
    om=[]
    for t1,t2 in th:
        qa=[t1,t2,t2-t1]; qb=[qa[1]-qa[0]/2,qa[2]-qa[1]/2,-qa[0]-qa[2]/2]
        om.append(4*sum((np.cos(qa[a]/2)-np.cos(qb[a]))**2 for a in range(3)))
    om=np.array(om); om[0]=np.inf
    # triangles: (bonds of up tri at n), (bonds of down tri at n); edge -> its two triangles
    up=[[(n,0),(n,1),(nb[n][0],2)] for n in range(N)]
    dn=[[(nb[n][1],0),(nb[n][0],1),(nb[n][0],2)] for n in range(N)]
    cache[(p,q,s)]=(C,nb,nbm,ok,ph,om,up,dn); return cache[(p,q,s)]
def analyse(cell,tiling):
    C,nb,nbm,ok,ph,om,up,dn=geom(*cell); N=C.N
    fr=np.zeros((N,3),bool)
    for n,d in tiling: fr[n,d]=True
    sg=np.zeros(N,int); sg[0]=1; dq=deque([0])
    while dq:
        u=dq.popleft()
        for d in range(3):
            for v_,f in ((nb[u][d],fr[u,d]),(nbm[u][d],fr[nbm[u][d],d])):
                val=sg[u] if f else -sg[u]
                if sg[v_]==0: sg[v_]=val; dq.append(v_)
                elif sg[v_]!=val: return None
    if sg.sum()<0: sg=-sg
    mu=sg.sum()/N
    z=np.zeros(N,int); V=np.zeros((N,2))
    for n in range(N):
        for d in range(3):
            if fr[n,d]: V[n]+=A[d]; V[nb[n][d]]-=A[d]
            else: z[n]+=1; z[nb[n][d]]+=1
    v=np.round((V**2).sum(1)).astype(int)
    if z.min()<3 or v.max()>1: return None
    c=18*(np.abs(ph@(z-4))**2/om).sum()
    axis=lambda tri: [d for (n,d) in tri if fr[n,d]][0]
    au=[axis(t) for t in up]; ad=[axis(t) for t in dn]
    e2t=defaultdict(list)
    for n in range(N):
        for e in up[n]: e2t[e].append(au[n])
        for e in dn[n]: e2t[e].append(ad[n])
    F=sum(1 for (n,d),ax in e2t.items() if not fr[n,d] and ax[0]!=ax[1])/N
    dnm=sg<0; straight=(z==4)&(v==0)
    # down graph (frustrated bonds between down spins)
    par=list(range(N))
    def find(a):
        while par[a]!=a: par[a]=par[par[a]]; a=par[a]
        return a
    Edd=0; deg=np.zeros(N,int)
    for n in range(N):
        for d in range(3):
            m_=nb[n][d]
            if fr[n,d] and dnm[n] and dnm[m_]:
                Edd+=1; deg[n]+=1; deg[m_]+=1; par[find(n)]=find(m_)
    comp=defaultdict(lambda:[0,0,0])       # vertices, degree sum, branches
    for n in np.where(dnm)[0]:
        r=find(n); comp[r][0]+=1; comp[r][1]+=deg[n]; comp[r][2]+=deg[n]==3
    Tpath=sum(1 for V_,dg,b in comp.values() if V_>=2 and dg//2==V_-1 and b==0)
    return dict(N=N,mu=mu,c=c,v=v.mean(),F=F,ok=ok,ident=(dnm.sum()-Edd)==round(mu*N),Tpath=Tpath,s_up=int((straight&~dnm).sum()),zvar=z.var(),
                fold_low=1.5*np.abs(z-4).mean())
t0=time.time(); rows=[]; nbad=0
files=sorted(glob.glob(D+'ce/cand_*.json'))
for f in files:
    for r in json.load(open(f)):
        a=analyse(tuple(r['cell']),[tuple(x) for x in r['tiling']])
        if a is None: nbad+=1; continue
        a.update(cell=tuple(r['cell']),e_model=r['e_model'],tiling=r['tiling']); rows.append(a)
print(len(files),'files',len(rows),'tilings analysed',nbad,'skipped', round(time.time()-t0,1),'s')
R=rows; tol=1e-9
print('cells with six distinct neighbours:',sum(r['ok'] for r in R))
print('violations  <v> <= 1-3mu :',sum(r['v']>1-3*r['mu']+tol for r in R))
print('violations  F >= 6mu     :',sum(r['F']<6*r['mu']-tol for r in R), '   F >= 1.5<|z-4|>:',sum(r['F']<r['fold_low']-tol for r in R))
print('violations  c >= (2/3)Var z:',sum(r['c']<2/3*r['zvar']-1e-7 for r in R))
print('identity mu N = N_down - E_dd fails:',sum(not r['ident'] for r in R))
print('lemma T_path <= s_up fails:',sum(r['Tpath']>r['s_up'] for r in R),' (among proper cells:',sum(r['Tpath']>r['s_up'] for r in R if r['ok']),')')
print('N range',min(r['N'] for r in R),max(r['N'] for r in R),' distinct mu:',len({round(r['mu'],6) for r in R}))
by=defaultdict(list)
for r in R: by[round(3*r['mu'],6)].append(r)
print('\nM/Md   n    min c   (its v, F)   c of best e_model   max v / bound   min F / bound')
summ={}
for x in sorted(by):
    L_=by[x]; bc=min(L_,key=lambda r:r['c']); be=min(L_,key=lambda r:r['e_model'])
    summ[x]=dict(n=len(L_),cmin=bc['c'],c_emodel=be['c'],vmax=max(r['v'] for r in L_),Fmin=min(r['F'] for r in L_))
    print(f"{x:6.4f}{len(L_):5d}  {bc['c']:.4f} ({bc['v']:.3f},{bc['F']:.3f})   {be['c']:.4f}        {summ[x]['vmax']:.4f}/{1-x:.4f}   {summ[x]['Fmin']:.4f}/{2*x:.4f}")
os.makedirs(os.environ['CS_WORKDIR']+'/.cache',exist_ok=True)
json.dump([{k:(v if not isinstance(v,(np.floating,np.integer,np.bool_)) else v.item()) for k,v in r.items()} for r in R],open(os.environ['CS_WORKDIR']+'/.cache/enum_elastic.json','w'))

# ── cell 8 · run_v237weaabswew5a59ms3x3r1j2 · succeeded ─────────────────────────────────────────────
import json, os, sys, time, pickle, numpy as np, inspect
from collections import defaultdict
sys.path.insert(0,'/home/claude/cywon-commits/lozenge-quantum-tiling/code')
import bloch_lswt, periodic
print(inspect.signature(bloch_lswt.energy))
W=os.environ['CS_WORKDIR']+'/.cache/'; D='/home/claude/cywon-commits/lozenge-quantum-tiling/data/'
R=json.load(open(W+'enum_elastic.json'))
by=defaultdict(list)
for r in R: by[round(3*r['mu'],6)].append(r)
short=[]
for x,L_ in by.items():
    L_=sorted(L_,key=lambda r:(r['e_model'],r['c'])); best=np.inf; seen=set(); keep=[]
    for r in L_:                       # Pareto front in (e_model, c), plus anything within 3e-4 J of the lowest e_model
        key=(round(r['e_model'],7),round(r['c'],5))
        if key in seen: continue
        if r['c']<best-1e-6 or r['e_model']<L_[0]['e_model']+3e-4:
            keep.append(r); seen.add(key); best=min(best,r['c'])
    short+=keep[:40]
print('shortlist',len(short),{x:sum(1 for r in short if round(3*r['mu'],6)==x) for x in sorted(by)})
t0=time.time()
for i,r in enumerate(short):
    E,m=bloch_lswt.energy(periodic.Cell(*r['cell']),[tuple(t) for t in r['tiling']],nk=12)
    r['e_lswt']=float(E); assert abs(m-r['mu']/2)<1e-9,(m,r['mu'])
    if i==2: print('per structure',round((time.time()-t0)/3,2),'s')
print('LSWT done',round(time.time()-t0,1),'s')
# 3/5 crystal (not in the enumerated cells): 5-site cell built from the paper structure
S8=pickle.load(open(D+'paper/structs_v8.pkl','rb')); el=json.load(open(W+'elastic_costs.json'))
print('M35 cell',S8['M35']['cell'], 'M15 cell',S8['M15']['cell'])
def cell_tiling(key):
    L=S8[key]['L']; p,q,s=S8[key]['cell']; C=periodic.Cell(p,q,s); rem={tuple(sorted(e)) for e in map(tuple,S8[key]['removed'])}; out=set()
    for i in range(L):
        for j in range(L):
            for d,(di,dj) in enumerate(periodic.DIRS):
                if tuple(sorted(((i%L)*L+j%L,((i+di)%L)*L+(j+dj)%L))) in rem: out.add((C.idx(i,j),d))
    assert len(out)==C.N,(key,len(out),C.N); return C,sorted(out)
extra=[]
for key,x in (('M35',0.6),('M15',0.2),('M14',0.25),('M19',1/9),('M111',1/11),('M17',1/7)):
    C,t=cell_tiling(key); E,m=bloch_lswt.energy(C,t,nk=12)
    extra.append(dict(mu=2*m,c=el[key]['c'],v=el[key]['v'],F=el[key]['F'],e_lswt=float(E),src='paper '+key)); print(key,'e_lswt',round(E,6),'m',round(m,5),'c',round(el[key]['c'],4))
pts=[dict(mu=r['mu'],c=r['c'],v=r['v'],F=r['F'],e_lswt=r['e_lswt'],src='enum') for r in short]+extra
json.dump(pts,open(W+'joint_points.json','w'))
m=np.array([p['mu']/2 for p in pts]); e=np.array([p['e_lswt'] for p in pts]); c=np.array([p['c'] for p in pts]); xs=np.round(6*m,4)
def hull(m,E):
    o=np.lexsort((E,m)); h=[]
    for i in o:
        if h and abs(m[i]-m[h[-1]])<1e-12: continue
        while len(h)>=2 and (E[h[-1]]-E[h[-2]])*(m[i]-m[h[-2]])>=(E[i]-E[h[-2]])*(m[h[-1]]-m[h[-2]]): h.pop()
        h.append(i)
    return h
from fractions import Fraction
fr_=lambda x: str(Fraction(float(x)).limit_denominator(60))
print('\nJOINT MINIMISATION (LSWT energies, all shortlisted arrangements):  path | fields | c of chosen arrangements')
for g in [0,0.0005,0.001,0.002,0.003,0.005,0.0075,0.01,0.015,0.02,0.03]:
    h=hull(m,e+g*c); E=e+g*c
    print(f" g={g:<7}", ' -> '.join(fr_(xs[i]) for i in h), ' h=',[round((E[b]-E[a])/(m[b]-m[a]),3) for a,b in zip(h[:-1],h[1:])], ' c=',[round(c[i],3) for i in h])
gs=np.linspace(0,0.06,6001); last={}
for g in gs:
    for i in hull(m,e+g*c): last[fr_(xs[i])]=round(g,4)
print(' last g on hull:',last)
# fixed arrangement = lowest LSWT energy at each M (what the proposal did)
sel=[min([i for i in range(len(pts)) if xs[i]==x],key=lambda i:e[i]) for x in sorted(set(xs))]
mf,ef,cf,xf=m[sel],e[sel],c[sel],xs[sel]; lastf={}
for g in gs:
    for i in hull(mf,ef+g*cf): lastf[fr_(xf[i])]=round(g,4)
print(' FIXED lowest-LSWT arrangement, last g on hull:',lastf)
# ---- spin flop with QMC energies of the paper crystals
st=json.load(open(D+'paper/staircase_v8.json')); keys=['square','M111','M19','M17','M6','M15','M14','M3','M2','M35','M23','dice']
lab={'square':'0','M111':'1/11','M19':'1/9','M17':'1/7','M6':'1/6','M15':'1/5','M14':'1/4','M3':'1/3','M2':'1/2','M35':'3/5','M23':'2/3','dice':'1'}
mq=np.array([st['points'][k]['m'] for k in keys]); eq=np.array([st['points'][k]['e'] for k in keys]); cq=np.array([el[k]['c'] for k in keys])
hs=np.linspace(0,0.8,16001)
def seq(g,chi):
    G=eq[None,:]+g*cq[None,:]-hs[:,None]*mq[None,:]; G[:,0]-=chi*hs**2/2
    w=G.argmin(1); out=[(keys[w[0]],0.0)]
    for i in range(1,len(hs)):
        if w[i]!=w[i-1]: out.append((keys[w[i]],hs[i]))
    return out
print('\nSPIN FLOP (QMC, paper arrangements; square gains chi h^2/2)')
for chi in (0,0.065,0.075):
    for g in (0,0.003,0.01,0.015,0.02,0.03,0.04):
        s=seq(g,chi); print(f" chi={chi:<6} g={g:<6}", ' -> '.join(f"{lab[k]}@{h:.3f}" for k,h in s))
    gl={}
    for g in np.linspace(0,0.06,601):
        for k,_ in seq(g,chi): gl[lab[k]]=round(g,4)
    print('   last g:',{k:v for k,v in gl.items() if k not in('0','1')})

# ── cell 9 · run_0c1z53aec85s3xvd76eqmkp966 · succeeded ─────────────────────────────────────────────
import json, os, sys, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl
sys.path.insert(0,'/home/claude/cywon-commits/lozenge-quantum-tiling/code'); import bloch_lswt, periodic
W=os.environ['CS_WORKDIR']+'/.cache/'; R=json.load(open(W+'enum_elastic.json')); pts=json.load(open(W+'joint_points.json'))
A=np.array([[1,0],[0.5,np.sqrt(3)/2],[-0.5,np.sqrt(3)/2]]); DIRS=[(1,0),(0,1),(-1,1)]; w=np.exp(2j*np.pi/3)
def torus(cell,tiling):
    p,q,s=cell; C=periodic.Cell(p,q,s); L=next(L for L in range(3,400) if L%p==0 and L%q==0 and ((L//q)*s)%p==0)
    rem={tuple(t) for t in tiling}; N=L*L; fr=np.zeros((N,3),bool)
    for i in range(L):
        for j in range(L):
            for d in range(3): fr[i*L+j,d]=(C.idx(i,j),d) in rem
    return L,fr
def lsq_cost(L,fr):
    N=L*L; rows=[];cols=[];vals=[];s=np.zeros(3*N)
    for n in range(N):
        i,j=divmod(n,L)
        for d,(di,dj) in enumerate(DIRS):
            b=3*n+d; m_=((i+di)%L)*L+(j+dj)%L; e=A[d]
            for c_ in range(2): rows+=[b,b]; cols+=[2*m_+c_,2*n+c_]; vals+=[e[c_],-e[c_]]
            for k,val in enumerate((e[0]**2,e[1]**2,2*e[0]*e[1])): rows.append(b); cols.append(2*N+k); vals.append(val)
            s[b]=1 if fr[n,d] else -1
    B=sp.csr_matrix((vals,(rows,cols)),shape=(3*N,2*N+3)); x=spl.lsqr(B,s,atol=1e-13,btol=1e-13,iter_lim=30000)[0]
    return 0.5*((s-B@x)**2).sum()/N
e_sq=min(p['e_lswt'] for p in pts if p['mu']==0); e_d=min(p['e_lswt'] for p in pts if abs(p['mu']-1/3)<1e-9)
print('LSWT square',round(e_sq,6),'dice',round(e_d,6))
for x in (1/3,1/6,1/9,1/2,2/3):
    L_=[r for r in R if abs(3*r['mu']-x)<1e-6]
    for tag,r in (('min c',min(L_,key=lambda r:r['c'])),):
        L,fr=torus(r['cell'],r['tiling']); f=fr.mean(0); psi=abs((f*w**np.arange(3)).sum())
        E,m=bloch_lswt.energy(periodic.Cell(*r['cell']),[tuple(t) for t in r['tiling']],nk=12)
        chord_e=e_sq+(e_d-e_sq)*x; chord_c=4/3*x
        zs=np.zeros(L*L,int)
        for n in range(L*L):
            i,j=divmod(n,L)
            for d,(di,dj) in enumerate(DIRS):
                if not fr[n,d]: zs[n]+=1; zs[((i+di)%L)*L+(j+dj)%L]+=1
        hist={int(k):round(float((zs==k).mean()),4) for k in (3,4,5,6)}
        print(f"M/Md={x:.4f} {tag}: cell={r['cell']} N={r['N']} c_kernel={r['c']:.4f} c_lsq(L={L})={lsq_cost(L,fr):.4f} |psi|={psi:.3f} v={r['v']:.3f} F={r['F']:.3f} z-fractions={hist}")
        print(f"      e_lswt={E:.6f}  depth below square-dice chord={1e3*(E-chord_e):+.2f}e-3 J   c - chord={r['c']-chord_c:+.4f}")
# strong-coupling (elastic only) hull of min c
xs=sorted({round(3*r['mu'],6) for r in R}); cm=[min(r['c'] for r in R if round(3*r['mu'],6)==x) for x in xs]
xs.append(0.6); cm.append(0.9164)
o=np.argsort(xs); xs=np.array(xs)[o]; cm=np.array(cm)[o]; h=[]
for i in range(len(xs)):
    while len(h)>=2 and (cm[h[-1]]-cm[h[-2]])*(xs[i]-xs[h[-2]])>=(cm[i]-cm[h[-2]])*(xs[h[-1]]-xs[h[-2]]): h.pop()
    h.append(i)
print('elastic-only hull of min c:',[(round(float(xs[i]),4),round(float(cm[i]),4)) for i in h],' slopes',[round(float((cm[b]-cm[a])/(xs[b]-xs[a])),4) for a,b in zip(h[:-1],h[1:])])

# ── cell 10 · run_dz77ertndbkkx5n0agkkras8s4 · succeeded ────────────────────────────────────────────
import json, os, numpy as np
from fractions import Fraction
pts=json.load(open(os.environ['CS_WORKDIR']+'/.cache/joint_points.json'))
m=np.array([p['mu']/2 for p in pts]); e=np.array([p['e_lswt'] for p in pts]); c=np.array([p['c'] for p in pts]); x=np.round(6*m,4)
sq=m==0; hs=np.linspace(0,1.5,15001)
def seq(g,chi):
    G=e[None,:]+g*c[None,:]-hs[:,None]*m[None,:]; G[:,sq]-=(chi*hs**2/2)[:,None]
    w=G.argmin(1); out=[(x[w[0]],0.0)]
    for i in range(1,len(hs)):
        if x[w[i]]!=x[w[i-1]]: out.append((x[w[i]],hs[i]))
    return out
fr=lambda v:str(Fraction(float(v)).limit_denominator(60))
for chi in (0,0.065,0.075):
    print('chi',chi)
    for g in (0.005,0.01,0.02,0.03,0.05,0.07,0.094,0.111):
        print(f"   g={g:<6}",' -> '.join(f"{fr(k)}@{h:.3f}" for k,h in seq(g,chi)))
    last={}
    for g in np.linspace(0,0.2,801):
        for k,_ in seq(g,chi): last[fr(k)]=round(float(g),4)
    print('   last g:',{k:v for k,v in last.items() if k in('1/3','3/5','1/5','1/6')})

# ── A separate Python from here: the variables above aren't in it ──
__variables__(keep=0, names="A C DIRS E F N R W _ a analyse ax b c cache chi d e e_d e_sq f fr g geom h hs i j k key last m n name out p psi pts q r removed s seq sq t t0 v val w x", back=0)

# ── cell 11 · run_0dnmzzk22jt6aw5773rnsrjk0r · succeeded ────────────────────────────────────────────
import json, os, sys, time, numpy as np
from collections import deque, defaultdict
sys.path.insert(0,'/home/claude/cywon-commits/lozenge-quantum-tiling/code'); import periodic
DIRS=[(1,0),(0,1),(-1,1)]; A=np.array([[1,0],[0.5,np.sqrt(3)/2],[-0.5,np.sqrt(3)/2]]); W=os.environ['CS_WORKDIR']+'/.cache/'
cache={}
def geom(p,q,s):
    if (p,q,s) in cache: return cache[(p,q,s)]
    C=periodic.Cell(p,q,s); N=C.N
    nb=np.array([[C.idx(n//q+di,n%q+dj) for (di,dj) in DIRS] for n in range(N)]); nbm=np.array([[C.idx(n//q-di,n%q-dj) for (di,dj) in DIRS] for n in range(N)])
    ok=all(len({n,*nb[n],*nbm[n]})==7 for n in range(N))
    I=np.arange(N)//q; J=np.arange(N)%q
    th=[(2*np.pi*k1/p,(2*np.pi*k2-s*2*np.pi*k1/p)/q) for k1 in range(p) for k2 in range(q)]
    ph=np.array([np.exp(-1j*(t1*I+t2*J)) for t1,t2 in th])/N; om=[]
    for t1,t2 in th:
        qa=[t1,t2,t2-t1]; qb=[qa[1]-qa[0]/2,qa[2]-qa[1]/2,-qa[0]-qa[2]/2]; om.append(4*sum((np.cos(qa[a]/2)-np.cos(qb[a]))**2 for a in range(3)))
    om=np.array(om); om[0]=np.inf
    up=[[(n,0),(n,1),(nb[n][0],2)] for n in range(N)]; dn=[[(nb[n][1],0),(nb[n][0],1),(nb[n][0],2)] for n in range(N)]
    cache[(p,q,s)]=(C,nb,nbm,ok,ph,om,up,dn); return cache[(p,q,s)]
def analyse(cell,tiling,want=0.2):
    C,nb,nbm,ok,ph,om,up,dn=geom(*cell); N=C.N
    fr=np.zeros((N,3),bool)
    for n,d in tiling: fr[n,d]=True
    sg=np.zeros(N,int); sg[0]=1; dq=deque([0])
    while dq:
        u=dq.popleft()
        for d in range(3):
            for v_,f in ((nb[u][d],fr[u,d]),(nbm[u][d],fr[nbm[u][d],d])):
                val=sg[u] if f else -sg[u]
                if sg[v_]==0: sg[v_]=val; dq.append(v_)
                elif sg[v_]!=val: return None
    mu=abs(sg.sum())/N
    if abs(mu-want)>1e-9: return None
    if sg.sum()<0: sg=-sg
    z=np.zeros(N,int); V=np.zeros((N,2))
    for n in range(N):
        for d in range(3):
            if fr[n,d]: V[n]+=A[d]; V[nb[n][d]]-=A[d]
            else: z[n]+=1; z[nb[n][d]]+=1
    v=np.round((V**2).sum(1)).astype(int)
    c=18*(np.abs(ph@(z-4))**2/om).sum()
    axis=lambda tri:[d for (n,d) in tri if fr[n,d]][0]
    e2t=defaultdict(list)
    for n in range(N):
        a=axis(up[n]); b=axis(dn[n])
        for e in up[n]: e2t[e].append(a)
        for e in dn[n]: e2t[e].append(b)
    F=sum(1 for (n,d),ax in e2t.items() if not fr[n,d] and ax[0]!=ax[1])/N
    f=fr.mean(0); psi=abs((f*np.exp(2j*np.pi/3)**np.arange(3)).sum())
    return dict(N=N,mu=mu,c=float(c),v=float(v.mean()),F=float(F),psi=float(psi),hub=int((z==6).sum()),zvar=float(z.var()),ok=bool(ok))
cells=[(p,N//p,s) for N in (15,20,25,30) for p in range(3,N//3+1) if N%p==0 and N//p>=3 for s in range(p)]
print(len(cells),'cells'); t0=time.time(); found=[]; ntot=0
for cell in cells:
    C,nb,nbm,ok,*_=geom(*cell)
    if not ok: continue
    tl=periodic.enumerate_tilings(C,limit=400000); ntot+=len(tl); k=0
    for t in tl:
        a=analyse(cell,t)
        if a: a.update(cell=cell,tiling=[list(x) for x in t]); found.append(a); k+=1
    if time.time()-t0>1100: print('time cap reached at',cell); break
print('tilings enumerated',ntot,' with M/Md=3/5:',len(found),' time',round(time.time()-t0),'s')
json.dump(found,open(W+'enum_35.json','w'))
cls=defaultdict(list)
for r in found: cls[(round(r['c'],4),round(r['v'],4),round(r['F'],4),r['hub'],round(r['psi'],3))].append(r)
print('distinct (c, v, F, hubs, |psi|) classes:',len(cls))
for k in sorted(cls)[:15]: print('  c=%.4f v=%.3f F=%.3f hubs=%d |psi|=%.3f'%k,' n=',len(cls[k]),' cells',sorted({tuple(r['cell']) for r in cls[k]})[:3], ' <27/w>=%.3f'%(k[0]/(2/3*cls[k][0]['zvar'])))
print('bounds: v<=0.4, F>=1.2, c>=(2/3)Var(z)=0.533 for hub-free; chord 0.8')

# ── cell 12 · run_jqe5nb1xhmztxfcq53wav5j3yy · succeeded ────────────────────────────────────────────
import json, os, sys, numpy as np
from collections import defaultdict
from fractions import Fraction
sys.path.insert(0,'/home/claude/cywon-commits/lozenge-quantum-tiling/code'); import bloch_lswt, periodic
W=os.environ['CS_WORKDIR']+'/.cache/'
F35=json.load(open(W+'enum_35.json')); pts=json.load(open(W+'joint_points.json')); R=json.load(open(W+'enum_elastic.json'))
cls=defaultdict(list)
for r in F35: cls[(round(r['c'],4),round(r['v'],4),round(r['F'],4),r['hub'],round(r['psi'],3))].append(r)
hf=sorted(k for k in cls if k[3]==0)
print('hub-free 3/5 classes (c,v,F,hubs,|psi|):',hf)
e_sq=min(p['e_lswt'] for p in pts if p['mu']==0); e_d=min(p['e_lswt'] for p in pts if abs(p['mu']-1/3)<1e-9); chord=e_sq+(e_d-e_sq)*0.6
new=[]
print('class                              e_lswt     depth(1e-3 J)')
for k in sorted(cls):
    r=cls[k][0]; E,m=bloch_lswt.energy(periodic.Cell(*r['cell']),[tuple(t) for t in r['tiling']],nk=12)
    new.append(dict(mu=r['mu'],c=r['c'],v=r['v'],F=r['F'],e_lswt=float(E),src='enum35',hub=r['hub'],cell=r['cell'],tiling=r['tiling']))
new.sort(key=lambda p:p['e_lswt'])
for p in new[:6]+sorted(new,key=lambda p:p['c'])[:4]: print(f"  c={p['c']:.4f} hubs/N={p['hub']}/{p['cell'][0]*p['cell'][1]} v={p['v']:.3f} F={p['F']:.3f}  e={p['e_lswt']:.6f}  {1e3*(p['e_lswt']-chord):+.2f}")
allp=pts+new
m=np.array([p['mu']/2 for p in allp]); e=np.array([p['e_lswt'] for p in allp]); c=np.array([p['c'] for p in allp]); x=np.round(6*m,4); sq=m==0
hs=np.linspace(0,1.5,15001); fr=lambda v:str(Fraction(float(v)).limit_denominator(60))
def seq(g,chi):
    G=e[None,:]+g*c[None,:]-hs[:,None]*m[None,:]; G[:,sq]-=(chi*hs**2/2)[:,None]
    w=G.argmin(1); out=[(w[0],0.0)]
    for i in range(1,len(hs)):
        if x[w[i]]!=x[w[i-1]]: out.append((w[i],hs[i]))
    return out
for chi in (0,0.065):
    print('chi',chi)
    for g in (0.005,0.01,0.015,0.02,0.03):
        print(f"   g={g:<6}",' -> '.join(f"{fr(x[i])}(c={c[i]:.3f})@{h:.3f}" for i,h in seq(g,chi)))
    last={}
    for g in np.linspace(0,0.2,801):
        for i,_ in seq(g,chi): last[fr(x[i])]=round(float(g),4)
    print('   last g:',{k:v for k,v in last.items() if k in('1/3','3/5','1/5')})
# structures for QMC
def pick(xv): return min([r for r in R if abs(3*r['mu']-xv)<1e-6],key=lambda r:r['c'])
out={'convention':'cell (p,q,s): supercell vectors v1=(p,0), v2=(s,q) in triangular integer coordinates; site index n=i*q+j; tiling = list of removed (frustrated) bonds (n,d), d=0:+a1, 1:+a2, 2:+a2-a1; same as periodic.py of lozenge-quantum-tiling','structures':{}}
for name,xv in (('x1over3_min_c',1/3),('x1over6_min_c',1/6)):
    r=pick(xv); E,mm=bloch_lswt.energy(periodic.Cell(*r['cell']),[tuple(t) for t in r['tiling']],nk=12)
    out['structures'][name]=dict(M_over_Mdice=xv,cell=r['cell'],tiling=r['tiling'],c_acoustic=round(r['c'],5),v_pinned=round(r['v'],5),F_folds=round(r['F'],5),e_lswt=round(float(E),6))
b=min(new,key=lambda p:p['c']); out['structures']['x3over5_min_c_with_hubs']=dict(M_over_Mdice=0.6,cell=b['cell'],tiling=b['tiling'],c_acoustic=round(b['c'],5),v_pinned=round(b['v'],5),F_folds=round(b['F'],5),e_lswt=round(b['e_lswt'],6))
json.dump(out,open('structures_for_qmc.json','w'),indent=1)
print({k:(v['cell'],v['c_acoustic'],v['e_lswt']) for k,v in out['structures'].items()})

