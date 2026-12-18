"""Independent damped Newton verification for small, convex binary logistic fits.
Inputs are fit-only. Pass the original loss/gradient, diagonal L2 penalties
and the original slope lower bound if applicable. Never change a fit gate.
"""
import json
from pathlib import Path
import numpy as np
from scipy.special import expit
from scipy.optimize import OptimizeResult

def refine(primary, fun, X, offset, y, penalty, tag, audit, *, lower=None,
           tolerance=1e-5, target=1e-8, maxiter=10000):
    X, offset, y, reg, t = [np.asarray(x,dtype=np.float64) for x in
                            (X,offset,y,penalty,primary.x)]
    t=t.copy()
    def require(ok,reason):
        if not ok:
            raise RuntimeError('Newton verification failed: '+reason)
    require(X.shape==(len(y),len(t)) and reg.shape==t.shape and offset.shape==y.shape
            and y.ndim==1 and len(y)>0 and 0<len(t)<=64,'shape')
    require(all(np.isfinite(x).all() for x in (X,offset,y,reg,t,primary.fun))
            and np.all((y==0)|(y==1)) and np.all(reg>=0),'nonfinite or invalid inputs')
    require(0<target<=tolerance and (lower is None or t[0]>=lower),'initial constraints')
    def stable(x):
        a=offset+X@x
        return float(np.logaddexp(0,np.where(y,-a,a)).mean()+.5*(reg*x)@x)
    def check(x):
        loss,g=fun(x)
        a=offset+X@x
        ref=stable(x)
        g0=X.T@np.where(y,-expit(-a),expit(a))/len(y)+reg*x
        require(np.isfinite([ref,loss]).all() and np.isfinite(g).all()
                and np.isfinite(a).all() and np.isfinite(g0).all(),'nonfinite fit')
        require(np.isclose(loss,ref,rtol=1e-10,atol=2e-12)
                and np.allclose(g,g0,rtol=1e-8,atol=1e-9),'objective or gradient mismatch')
        pg=g.copy()
        if lower is not None and x[0]==lower and pg[0]>0: pg[0]=0.
        h=expit(a)*expit(-a)
        H=X.T@(X*h[:,None])/len(y)+np.diag(reg)
        require(np.isfinite(H).all(),'nonfinite curvature')
        np.linalg.cholesky(H)
        return ref,g,float(np.max(np.abs(pg))),H
    val,g,err,H=check(t)
    initial=val
    record=dict(tag=tag,primary_status=str(primary.message),primary_success=bool(primary.success),
                initial_error=err,initial_loss=initial,steps=0)
    for _ in range(min(40,maxiter-int(primary.nit))):
        if err<=target:break
        free=np.ones(len(t),dtype=bool)
        if lower is not None and t[0]==lower and g[0]>0:free[0]=False
        direction=np.zeros_like(t)
        block=H[np.ix_(free,free)]
        scale=np.sqrt(np.diag(block))
        direction[free]=np.linalg.solve(block/scale[:,None]/scale[None,:],g[free]/scale)/scale
        require(np.isfinite(direction).all(),'invalid direction')
        for j in range(48):
            u=t-2.**(-j)*direction
            if lower is not None:u[0]=max(lower,u[0])
            change=float(g@(u-t))
            if change>=0:continue
            slack=8*np.finfo(float).eps*max(1.,abs(val))
            if stable(u)>val+1e-4*change+slack:continue
            v,gu,eu,Hu=check(u)
            if v>=val and eu>=err:continue
            t,val,g,err,H=u,v,gu,eu,Hu
            record['steps']+=1
            break
        else:break
    val,g,err,H=check(t)
    ok=bool(err<=tolerance and val<=initial+8*np.finfo(float).eps*max(1.,abs(initial))
            and (err<=target or (record['steps']>0 and err<record['initial_error'])))
    record.update(final_error=err,final_loss=val,success=ok)
    with Path(audit).open('a') as f:print(json.dumps(record,allow_nan=False),file=f)
    require(ok,'stationarity or descent')
    # Return a distinct solver result. The original status remains in the audit.
    return OptimizeResult(x=t,fun=fun(t)[0],jac=g,nit=int(primary.nit)+record['steps'],
                          success=True,status=0,message='Damped Newton verified',
                          newton_steps=record['steps'])

def self_test(folder):
    A=np.array([[2.,1.],[-1.,1.],[1.,1.],[-2.,1.]])
    y=np.array([1.,0.,0.,1.])
    reg=np.array([1.,1.])
    def obj(t):
        q=A@t
        return np.logaddexp(0,np.where(y,-q,q)).mean()+.5*t@t,A.T@(expit(q)-y)/4+t
    path=Path(folder)/'newton_selftest.jsonl'
    for x,success,bound in [([2e-8,0.],False,None),([.1,.2],True,None),([.1,.2],False,1e-6)]:
        t=np.array(x)
        a=OptimizeResult(x=t,fun=obj(t)[0],success=success,nit=3,message='simulated')
        r=refine(a,obj,A,np.zeros(4),y,reg,'toy',path,lower=bound)
        assert r.success and r.fun<=a.fun+2e-15 and r.newton_steps>0
        assert abs(r.x[0]-(bound or 0.))<1e-8 and abs(r.x[1])<1e-8
    for bad in [lambda t:(np.nan,obj(t)[1]),lambda t:(obj(t)[0],obj(t)[1]+1)]:
        try:refine(a,bad,A,np.zeros(4),y,reg,'bad',path)
        except RuntimeError:continue
        raise AssertionError('invalid fit accepted')

