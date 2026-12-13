import numpy as np
from scipy.optimize import least_squares
import sys


def system(name, order, count):
    data = np.loadtxt('scratch/' + name + '.in')
    grades = data[:8].astype(int) % order
    coords = np.array(np.where((grades[:, None, None] ^ grades[None, :, None] ^ grades) == 0))
    target = data[8:].reshape(8,8,8)[tuple(coords)]
    indices = coords.T[:,None,:] + np.arange(count)[None,:,None]*24 + np.arange(3)*8
    rows = np.arange(len(target))[:,None,None]
    def evaluate(point):
        values = point[indices]
        residual = values.prod(axis=2).sum(axis=1) - target
        jacobian = np.zeros((len(target),len(point)),dtype=point.dtype)
        jacobian[rows,indices] = values[:,:,[1,2,0]]*values[:,:,[2,0,1]]
        return residual,jacobian
    return evaluate


def snap(point, evaluate):
    active = np.flatnonzero(abs(point)>1e-8)
    while True:
        residual,jacobian = evaluate(point)
        _,singular,basis = np.linalg.svd(jacobian[:,active],full_matrices=True)
        tangent = basis[sum(singular>1e-8):]
        if not len(tangent):break
        leverage = np.linalg.norm(tangent,axis=0)
        candidates = np.argsort(abs(point[active])/(leverage+1e-15))
        for pos in candidates[:8]:
            if leverage[pos]<1e-6:break
            trial = point.copy()
            trial[active[pos]]=0
            keep = np.delete(active,pos)
            def model(vector):
                trial[keep]=vector
                return evaluate(trial)
            fit = least_squares(lambda vec:model(vec)[0], trial[keep],jac=lambda vec:model(vec)[1][:,keep],
                                method='lm' if len(keep)<=len(residual) else 'trf',max_nfev=90,gtol=1e-13,ftol=1e-13,xtol=1e-13)
            model(fit.x)
            if fit.cost<1e-20 and max(abs(trial))<30:
                point=trial
                active=keep[abs(point[keep])>1e-8]
                point[abs(point)<1e-8]=0
                break
        else:break
    return point


if __name__=='__main__':
    name,order,source=sys.argv[1:4]
    for line in open('scratch/'+source):
        run,error,*values=map(float,line.split())
        if error>1e-10:continue
        point=np.array(values)
        evaluate=system(name,int(order),len(point)//24)
        residual,jacobian=evaluate(point)
        free=np.count_nonzero(point)-np.linalg.matrix_rank(jacobian[:,point!=0],tol=1e-8)-len(point)//12
        print(int(run),free,np.linalg.norm(residual),flush=True)
        if 'fit' in sys.argv:
            result=snap(point,evaluate).reshape(-1,8)
            result/=result[np.arange(len(result)),abs(result).argmax(axis=1),None]
            print(np.round(result,6),flush=True)
