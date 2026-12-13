import numpy as np
from scipy.optimize import least_squares
from pathlib import Path
import sys


class Orbit:
    def __init__(self, path):
        name, spec, seed = Path(path).name.split('-')
        self.order = int(spec[0])
        self.sizes = list(map(int,spec[1:]))
        self.data = np.loadtxt(path).reshape(-1,3,8)
        source = np.loadtxt('scratch/'+name)
        self.deg = source[0].astype(int)%self.order
        tensor = source[1:].reshape(8,8,8)
        coords = np.array(np.where((self.deg[:,None,None]^self.deg[None,:,None]^self.deg[None,None,:])==0))
        self.target = tensor[tuple(coords)]
        self.idx = coords[None,:,:]+np.arange(3)[None,:,None]*8+np.arange(len(self.data))[:,None,None]*24
        self.free = abs(self.data)>1e-9
        for term,mask in zip(self.data,self.free):
            for mode in range(2):
                pivot = abs(term[mode]).argmax()
                weight = term[mode,pivot]
                if weight:
                    term[mode]/=weight
                    term[2]*=weight
                    mask[mode,pivot]=False
        self.free = self.free.ravel()
        self.data = self.data.ravel()
        self.data[abs(self.data)<1e-10]=0

    def residual(self, point):
        return point[self.idx].prod(axis=1).sum(axis=0)-self.target

    def jac(self, point):
        factors = point[self.idx]
        result = np.zeros((len(point),len(self.target)))
        result[self.idx,np.arange(len(self.target))] = factors[:,[1,2,0]]*factors[:,[2,0,1]]
        return result.T

    def fit(self,point,free):
        trial=point.copy()
        def fun(values):
            trial[free]=values
            return self.residual(trial)
        def jac(values):
            trial[free]=values
            return self.jac(trial)[:,free]
        fit=least_squares(fun,point[free],jac=jac,method='lm' if free.sum()<=len(self.target) else 'trf',max_nfev=100,gtol=1e-14,xtol=1e-14,ftol=1e-14)
        trial[free]=fit.x
        return trial,np.linalg.norm(fit.fun)


