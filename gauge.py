import numpy as np
import itertools


def gauge(seed):
    data=np.loadtxt('scratch/split_19_-1_%s.raw'%seed).reshape(-1,8)
    mat=np.zeros((57,3,3))
    off=~np.eye(3,dtype=bool)
    mat[:,off]=data[:,:6]
    mat[:,0,0]=data[:,6]
    mat[:,1,1]=data[:,7]-data[:,6]
    mat[:,2,2]=-data[:,7]
    left,singular,right=np.linalg.svd(mat)
    lines=[]
    for basis,values,dual in zip(left,singular,right):
        line=basis[:,0] if values[1]<1e-6 else dual[2]
        if all(abs(line@prev)<.999999 for prev in lines):lines.append(line)
    best=0
    for triple in itertools.combinations(lines,3):
        basis=np.array(triple).T
        if abs(np.linalg.det(basis))<.01:continue
        reduced=np.linalg.inv(basis)@mat@basis
        count=(abs(reduced)<1e-7).sum()
        if count>best:
            best=count
            data[:,:6]=reduced[:,off]
            data[:,6]=reduced[:,0,0]
            data[:,7]=-reduced[:,2,2]
    return data


