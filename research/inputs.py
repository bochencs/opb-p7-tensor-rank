import numpy as np
import sys, runpy

tracks = runpy.run_path(sys.argv[1])['TRACKS']
for track, grades in dict(octonion=[0,1,2,4,3,6,7,5],su3=[4,4,1,5,2,6,3,7],sl3=[1,2,1,3,2,3,0,0],m2c=range(8)).items():
    tensor = np.array(tracks[track][1]())
    if track=='m2c':
        basis = np.kron([[1,0,0,1],[0,1,1,0],[1,0,0,-1],[0,1,-1,0]],np.eye(2))
        tensor = np.einsum('ai,bj,ijk,kc->abc',basis,basis,tensor,np.linalg.inv(basis))
    for left,right,out in zip(*tensor.nonzero()):
        if grades[left]^grades[right]^grades[out]:
            raise ValueError(track)
    with open(track+'.in','w') as stream:
        print(*grades,*tensor.ravel(),file=stream)
