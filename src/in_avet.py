from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class InAVETConfig:
    k: int = 300
    g: int = 16

def in_avet(features, seed=1, config=InAVETConfig()):
    x=np.asarray(features,dtype=np.float32)
    if x.shape[-1] != 512: raise ValueError(f"expected 512-D features, got {x.shape}")
    n=256; flat=x.reshape(-1,512); u=flat[:,:n]; v=flat[:,n:]
    rng=np.random.default_rng(int(seed)); R=rng.normal(0,1/np.sqrt(n),(config.k,n,n)).astype(np.float32); A=rng.normal(0,1/np.sqrt(n),(config.k,config.g,n)).astype(np.float32); B=rng.normal(0,1/np.sqrt(n),(config.k,config.g,n)).astype(np.float32)
    out=np.empty((flat.shape[0],config.k),dtype=np.int32)
    for i in range(config.k): out[:,i]=np.argmax(u@A[i].T + np.abs(v@R[i].T)@B[i].T,axis=1)
    return out.reshape(*x.shape[:-1],config.k)
