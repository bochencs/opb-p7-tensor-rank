from fractions import Fraction
import numpy as np
from refine import Orbit
import sys


def correction(rank,seed):
    model=Orbit.__new__(Orbit)
    model.target=np.loadtxt('scratch/correction').ravel()
    model.idx=np.indices((8,8,8)).reshape(1,3,512)+np.arange(3)[None,:,None]*8+np.arange(rank)[:,None,None]*24
    data=np.loadtxt('scratch/correction_%d_-1_%d.raw'%(rank,seed)).reshape(-1,3,8)
    data[abs(data)<1e-8]=0
    free=data!=0
    for term,mask in zip(data,free):
        for mode in range(2):
            pivot=abs(term[mode]).argmax()
            scale=term[mode,pivot]
            term[mode]/=scale
            term[2]*=scale
            mask[mode,pivot]=False
    model.data=data.ravel()
    model.free=free.ravel()
    return model


def simplify(model,seed):
    point=model.data.copy()
    free=model.free.copy()
    rng=np.random.default_rng(seed)
    for step in range(25):
        choices=np.where(free)[0]
        choices=choices[np.argsort(abs(point[choices])*rng.uniform(.5,2,len(choices)))]
        for count in [6,3,1]:
            trial=point.copy()
            mask=free.copy()
            mask[choices[:count]]=False
            trial[choices[:count]]=0
            trial,err=model.fit(trial,mask)
            if err<1e-9 and abs(trial).max()<10:
                point=trial
                free=mask
                break
        else:break
    for step in range(50):
        mask=free & (abs(point)<1e-8)
        point[mask]=0
        free[mask]=False
        mat=model.jac(point)[:,free]
        _,singular,right=np.linalg.svd(mat,full_matrices=False)
        kernel=right[singular<1e-7]
        if not len(kernel):break
        flex=np.zeros(len(point))
        flex[free]=np.linalg.norm(kernel,axis=0)
        options=[]
        for idx in np.where(flex>.001)[0]:
            for val in [0,1,-1,.5,-.5,2,-2]:
                score=abs(point[idx]-val)/flex[idx]*(1 if val==0 else 2+abs(val))
                options.append((score,idx,val))
        for score,idx,val in sorted(options)[:4]:
            trial=point.copy()
            trial[idx]=val
            free[idx]=False
            trial,err=model.fit(trial,free)
            if err<1e-10 and abs(trial).max()<20:
                point=trial
                break
            free[idx]=True
        else:break
    approx=np.array([float(Fraction(value).limit_denominator(10000)) for value in point])
    print(seed,(abs(point)>1e-7).sum(),np.linalg.norm(model.residual(approx)),(abs(approx-point)>1e-10).sum(),flush=True)
    return point


if __name__=='__main__':
    for seed in sys.argv[1:]:
        point=simplify(correction(17,int(seed)),int(seed))
        np.savetxt('scratch/correct'+seed,point)
