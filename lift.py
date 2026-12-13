import numpy as np
from gauge import gauge
from refine import Orbit


def model_for(seed):
    model=Orbit.__new__(Orbit)
    model.target=np.loadtxt('scratch/split').ravel()
    model.idx=np.indices((8,8,8)).reshape(1,3,512)+np.arange(3)[None,:,None]*8+np.arange(19)[:,None,None]*24
    data=gauge(seed).reshape(-1,3,8)
    data[abs(data)<1e-7]=0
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


