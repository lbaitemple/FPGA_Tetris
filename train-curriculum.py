"""Reproducible CPU NumPy behavioral cloning (not PPO).
Input records: 33 uint8 FPGA observations + teacher action byte."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS","2")
import numpy as np, json, sys
from pathlib import Path
files=sys.argv[1].split(',')
out=sys.argv[2]
hidden=list(map(int,sys.argv[3].split(',')))
epochs=int(sys.argv[4])
base=sys.argv[5] if len(sys.argv)>5 else ''
pieces=list(map(int,sys.argv[6].split(","))) if len(sys.argv)>6 else None
rng=np.random.default_rng(711523)
data=np.concatenate([np.fromfile(f,dtype=np.uint8).reshape(-1,34) for f in files])
x=data[:,:33].astype(np.float32)/255.
y=data[:,33].astype(np.int64)
# Increase weight of small height / hole differences; fold the gain into the
# first layer when exporting. No observation format changes.
scale=np.ones(33,dtype=np.float32);scale[13:]=6
x*=scale
dims=[33,*hidden,5]
W=[rng.normal(0,(2/i)**.5,(i,j)).astype(np.float32) for i,j in zip(dims,dims[1:])]
B=[np.zeros(j,dtype=np.float32) for j in dims[1:]]
if base:
 c=json.loads(Path(base).read_text())
 for i in range(len(W)):
  w=np.array(c["network"]["weights"][i],dtype=np.float32).reshape(-1,dims[i])[:dims[i+1],:].T.copy()
  if i==0:w/=scale[:,None]
  W[i]=w; B[i]=np.array(c["network"]["biases"][i][:dims[i+1]],dtype=np.float32)
params=[*W,*B];m=[np.zeros_like(p) for p in params];v=[np.zeros_like(p) for p in params];it=0
N=len(y);split=rng.permutation(N);valid=split[:min(3000,N//8)];train=split[len(valid):]
batch=512
def forward(xx):
 a=[xx]
 for w,b in zip(W,B):
  z=a[-1]@w+b
  a.append(np.maximum(z,0) if w is not W[-1] else z)
 return a
def save():
 # full critic output is zero, fresh optimizer; preserve exact actor format.
 w=[(w*scale[:,None] if i==0 else w).T.tolist() for i,w in enumerate(W)]
 b=[b.tolist() for b in B]
 w[-1].append([0.0]*hidden[-1]);b[-1].append(0.0)
 net={"architecture":[33,*hidden,6],"weights":[[v for row in a for v in row] for a in w],"biases":b,"actionCount":5}
 ref=json.loads(Path("reference-checkpoint.json").read_text())
 ck={k:v for k,v in ref.items() if k in ["version","weights","config","targetPlan","compute","lr","gravity"]}
 ck.update(hidden=hidden,network=net,updates=0,totalActions=0,history=[],diagnostics=[],optimizer=None,source="Normal-game behavioral cloning on empty-board games; no PPO updates yet",trainingSamples=int(N))
 ck["config"].update(practice=0,gravity=5,demoAssist=1,allowedPieces=pieces,entropy=.002,guidance=1)
 ck["targetPlan"].update(mode="fixed")
 ck["compute"].update(backend="cpu",parallel=16,rollout=2048,minibatch=128,gpuInference=False)
 ck["lr"]=0.000025
 ck["weights"]=dict(line=12,hole=2,height=.25,over=20,survive=0)
 ck["fullGoalSettings"]=dict(lines=20,rate=95,stop=False)
 Path(out).write_text(json.dumps(ck))
for ep in range(epochs):
 order=rng.permutation(train);loss=0.
 lr=.002 if not base else .0007
 if ep>=epochs*.7:lr*=.35
 for start in range(0,len(order),batch):
  idx=order[start:start+batch];a=forward(x[idx]);log=a[-1];log-=log.max(axis=1,keepdims=True);p=np.exp(log);p/=p.sum(axis=1,keepdims=True)
  yy=y[idx];loss-=np.log(np.maximum(p[np.arange(len(idx)),yy],1e-12)).sum();p[np.arange(len(idx)),yy]-=1;p/=len(idx)
  gw=[None]*len(W);gb=[None]*len(W);delta=p
  for i in range(len(W)-1,-1,-1):
   gw[i]=a[i].T@delta;gb[i]=delta.sum(axis=0)
   if i:delta=(delta@W[i].T)*(a[i]>0)
  it+=1
  for j,(param,g) in enumerate(zip(params,gw+gb)):
   m[j]*=.9;m[j]+=.1*g;v[j]*=.999;v[j]+=.001*g*g
   param-=lr*(m[j]/(1-.9**it))/(np.sqrt(v[j]/(1-.999**it))+1e-8)
 if (ep+1)%5==0 or ep==epochs-1:
  pred=forward(x[valid])[-1].argmax(axis=1);acc=(pred==y[valid]).mean()
  print(f"epoch {ep+1}: loss {loss/len(train):.4f}, held-out label accuracy {acc:.3f}",flush=True);save();Path(out+"."+str(ep+1)).write_bytes(Path(out).read_bytes())
