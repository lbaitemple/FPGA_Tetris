"""Fit a neural placement-value model to search scores; not PPO."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS","2")
import numpy as np, json, sys
from pathlib import Path
files=sys.argv[1].split(',');out=sys.argv[2];epochs=int(sys.argv[3]);hidden=list(map(int,sys.argv[4].split(',')))
rng=np.random.default_rng(1182301)
data=np.concatenate([np.fromfile(f,dtype=np.float32).reshape(-1,73) for f in files])
X=data[:,:33].copy();scale=np.ones(33,dtype=np.float32);scale[13:]=6;X*=scale
Y=data[:,33:].copy();mask=Y>-998;Y=np.where(mask,np.clip(Y,-20,0)/5,0)
dims=[33,*hidden,40];W=[rng.normal(0,(2/i)**.5,(i,j)).astype(np.float32) for i,j in zip(dims,dims[1:])];B=[np.zeros(j,dtype=np.float32) for j in dims[1:]]
params=W+B;m=[np.zeros_like(x) for x in params];v=[np.zeros_like(x) for x in params];t=0
N=len(X)
if len(sys.argv)>5:
 c=json.loads(Path(sys.argv[5]).read_text())["network"]
 for i in range(len(W)):
  W[i][...]=np.array(c["weights"][i],dtype=np.float32).reshape(-1,dims[i])[:dims[i+1]].T
  if i==0:W[i]/=scale[:,None]
  B[i][...]=c["biases"][i][:dims[i+1]]
def forward(x):
 a=[x]
 for i,(w,b) in enumerate(zip(W,B)):
  z=a[-1]@w+b;a.append(np.maximum(z,0) if i<len(W)-1 else z)
 return a
def save():
 w=[(w*scale[:,None] if i==0 else w).T.tolist() for i,w in enumerate(W)];b=[b.tolist() for b in B];w[-1].append([0.0]*hidden[-1]);b[-1].append(0.0)
 Path(out).write_text(json.dumps({"hidden":hidden,"network":{"architecture":[33,*hidden,41],"weights":[[v for row in a for v in row] for a in w],"biases":b,"actionCount":40},"samples":N,"method":"supervised regression of normalized placement-search scores, not PPO"}))
for ep in range(epochs):
 order=rng.permutation(N);lr=.002 if ep<epochs*.7 else .0007;loss=0.
 for start in range(0,N,256):
  idx=order[start:start+256];a=forward(X[idx]);diff=(a[-1]-Y[idx])*mask[idx];loss+=(diff*diff).sum();delta=np.clip(diff,-1,1)/max(1,mask[idx].sum())
  gw=[None]*len(W);gb=[None]*len(W)
  for i in range(len(W)-1,-1,-1):
   gw[i]=a[i].T@delta;gb[i]=delta.sum(axis=0)
   if i:delta=(delta@W[i].T)*(a[i]>0)
  t+=1
  for j,(p,g) in enumerate(zip(params,gw+gb)):
   m[j]=.9*m[j]+.1*g;v[j]=.999*v[j]+.001*g*g;p-=lr*(m[j]/(1-.9**t))/(np.sqrt(v[j]/(1-.999**t))+1e-8)
 if (ep+1)%10==0 or ep==epochs-1:print(ep+1,loss/mask.sum(),flush=True);save()
