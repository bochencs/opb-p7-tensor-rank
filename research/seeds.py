import numpy as np
from fractions import Fraction
import json
from pathlib import Path
import runpy,sys
from itertools import product

def forms(dim,text):
    result=[]
    for word in text.split():
        vector=np.zeros(dim,dtype=int)
        sign=1
        for char in word:
            if char=='-':sign=-1
            else:
                vector[int(char)-1]=sign
                sign=1
        result.append(vector)
    return np.array(result)

def finish(left,right,tensor,den=1):
    basis=np.einsum('ri,rj->ijr',left,right).reshape(-1,len(left))
    target=np.array(tensor).reshape(len(left[0])**2,-1)*den
    out=np.rint(np.linalg.lstsq(basis,target,rcond=None)[0]).astype(int)
    if not np.array_equal(basis@out,target):raise ValueError(np.where(np.any(basis@out!=target,axis=1)))
    return np.stack((left,right,out),axis=1)

def combine(first,second):
    return np.array([[np.kron(left,right) for left,right in zip(one,two)] for one,two in product(first,second)])

output=Path(sys.argv[2])
output.mkdir(parents=True,exist_ok=False)
results={}

def dump(name,terms,tensor,den=1):
    if not np.array_equal(np.einsum('ri,rj,rk->ijk',*terms.transpose(1,0,2)),np.array(tensor)*den):raise ValueError(name)
    results[name]=[[left.tolist(),right.tolist(),[str(Fraction(int(value),den)) for value in out]] for left,right,out in terms]
    with (output/(name+'.seed')).open('w') as stream:
        print(len(terms),terms.shape[-1],den,file=stream)
        for term in terms:print(*term.ravel(),file=stream)

checker=runpy.run_path(sys.argv[1])
matrix=checker['matrix_algebra']
small=finish(forms(4,'14 34 1 4 12 3-1 2-4'),forms(4,'14 1 2-4 3-1 4 12 34'),matrix(2,1))
gauss=finish(forms(2,'1 2 12'),forms(2,'1 2 12'),matrix(1,2))
quat=finish(forms(4,'1234 1-23-4 12-3-4 1-2-34 1 2 3 4'),forms(4,'1234 1-23-4 12-3-4 1-2-34 1 4 2 3'),matrix(1,4),4)
large=finish(forms(9,'123-4-5-8-9 1-4 5 -145 45 1 -178 -17 78 123-5-6-7-8 8 -389 3-9 3 89 -356 3-6 56 2 6 4 7 9'),forms(9,'5 -25 -124-5-6-79 1-25 -12 1 1-36 3-6 -13 6 -134-5-6-78 57-8 5-8 7 -78 67-9 6-9 -79 4 8 3 2 9'),matrix(3,1))
for name,terms,den in [('m2c',combine(small,gauss),1),('m4r',combine(small,small),1),('m2h',combine(small,quat),4),('m3c',combine(large,gauss),1)]:
    if name=='m4r':terms=terms.reshape(-1,3,2,2,2,2).swapaxes(3,4).reshape(-1,3,16)
    dump(name,terms,checker['TRACKS'][name][1](),den)
tensor=np.array(checker['octonion']())
grades=[0,1,2,4,3,6,7,5]
unit=np.eye(8,dtype=int)
characters=np.array([[(-1)**((grade&mask).bit_count()) for grade in grades] for mask in range(8)])
signs=np.sign(tensor.sum(axis=(0,1)))
octaves=[[form,form,form*signs] for form in characters]
for left,right in product(range(8),repeat=2):
    diff=tensor[left,right]-abs(tensor[left,right])*signs
    if diff.any():octaves.append([unit[left],unit[right],8*diff])
dump('octonion',np.array(octaves),tensor,8)
for name in ['sl3','su3']:
    tensor=np.array(checker[name]())
    metric=np.eye(8,dtype=int)
    if name=='sl3':
        metric=metric[[2,4,0,5,1,3,6,7]]
        metric[6:,6:]=[[2,-1],[-1,2]]
    else:
        metric*=2
        metric[0,1]=metric[1,0]=-1
    terms=[]
    dual=np.rint(np.linalg.inv(metric)*6).astype(int)
    triples=[]
    if name=='sl3':
        for first,second in product([1,-1],repeat=2):
            third=first*second
            triples.append([first*unit[0]-third*unit[1]-unit[6]+2*unit[7],
                            second*unit[3]+first*unit[2]+unit[6]+unit[7],
                            third*unit[4]+second*unit[5]+2*unit[6]-unit[7]])
    else:
        for first,second in product([1,-1],repeat=2):
            third=first*second
            triples.append([first*(unit[2]+unit[3])+third*(unit[6]-unit[7])+unit[0]+unit[1],
                            second*(unit[4]-unit[5])+first*(unit[2]-unit[3])+unit[0]-2*unit[1],
                            third*(unit[6]+unit[7])+second*(unit[4]+unit[5])-2*unit[0]+unit[1]])
        triples.append([unit[2],unit[4],-16*unit[6]])
    for triple in triples:
        for axis in range(3):
            left,right=triple[axis],triple[(axis+1)%3]
            for direction in ([1,-1] if axis!=2 else [1]):
                out=-direction*triple[(axis+2)%3]-triple[1]
                terms.append([left+direction*right,left-direction*right,out@dual])
    dump(name,np.array(terms),tensor,48)
with (output/'decomp.json').open('w') as stream:json.dump(results,stream)
