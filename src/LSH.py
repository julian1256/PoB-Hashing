import torch
from torch import nn
import torch.nn.functional as F

# Abstract LSH-based BTP
# Will be instantiated.
class LSH:
    def __init__(self):
        pass
    
    def setup(self):
        NotImplemented
    
    def hashing(self, x, R):
        NotImplemented
    
    def score(self, y, template):
        NotImplemented
        
    def lsp(self, template):
        NotImplemented
        

    
# Implementation of GRP-IoM
# Reference: [JLH+17] Ranking Based Locality Sensitive Hashing Enabled Cancelable Biometrics: Index-of-Max Hashing
class GRP(LSH):
    def __init__(self, m, q, emb_size, device="cpu", seed=None):
        super().__init__()
        self.m = m
        self.q = q
        self.emb_size = emb_size
        self.device = device
        self.seed = seed
    
    def setup(self, seed=None):
        generator = None
        effective_seed = self.seed if seed is None else seed
        if effective_seed is not None:
            generator = torch.Generator(device=self.device)
            generator.manual_seed(int(effective_seed))
        R = torch.randn((self.m * self.q, self.emb_size), device = self.device, generator=generator)
        return R.to(self.device)
           
    def hashing(self, x, R = None):
        if R == None:
            R = self.setup()
        x = x.to(self.device)
        R = R.to(self.device)
        code = torch.mm(x, R.T)
        code = code.reshape(-1, self.m, self.q)
        code = code.argmax(dim = -1)
        template = (code, R)
        return template
    
    def score(self, y, template):
        code, R = template
        code = code.to(self.device)
        R = R.to(self.device)
        code_y, _ = self.hashing(y, R)
        return (code == code_y).sum(dim=-1)
    
    def lsp(self, template):
        code, R = template
        code = code.to(self.device)
        def GRP_lsp(x):                
            temp = torch.mm(x.to(self.device), R.T).reshape(-1, self.m, self.q)
            value = temp.gather(-1, code.unsqueeze(-1)).reshape(-1, self.m,1).expand(-1, self.m, self.q)
            return value - temp         
        return GRP_lsp
    
# Implemenation of URP-IoM
# Reference: [JLH+17] Ranking Based Locality Sensitive Hashing Enabled Cancelable Biometrics: Index-of-Max Hashing
class URP(LSH):
    def __init__(self, m, w, p, emb_size, device="cpu", seed=None):
        super().__init__()
        self.m = m
        self.w = w
        self.p = p
        self.emb_size = emb_size
        self.device = device
        self.seed = seed
        
    def setup(self, seed=None):
        generator = None
        effective_seed = self.seed if seed is None else seed
        if effective_seed is not None:
            generator = torch.Generator(device=self.device)
            generator.manual_seed(int(effective_seed))
        R = torch.randn(self.m * self.p, self.emb_size, device=self.device, generator=generator).argsort()
        return R.to(self.device)
    
    def hashing(self, x, R=None):
        if R == None:
            R = self.setup()
        R = R.to(self.device)    
        x = x.to(self.device)
        code = x[:, R].reshape(-1, self.m, self.p, self.emb_size)
        code = code.prod(dim = 2)[:,:,:self.w].argmax(2)
        template = (code, R)
        return template
    
    def score(self, y, template):
        code, R = template
        code = code.to(self.device)
        code_y, _ = self.hashing(y, R)
        return (code == code_y).sum(dim=-1)
    
    def lsp(self, template):
        code, R = template
        code = code.to(self.device)
        R = R.to(self.device)
        def URP_lsp(x):
            temp = x[:,R].reshape(-1, self.m, self.p, self.emb_size)
            temp = temp.prod(dim = 2)[:,:,:self.w]
            value = temp.gather(-1, code.unsqueeze(-1)).reshape(-1, self.m, 1).expand(-1, self.m, self.w)
            return (value - temp)
        return URP_lsp
    

# Implemenation of IMM
# Reference: [YLH+22] Indexing-Min–Max Hashing: Relaxing the Security–Performance Tradeoff for Cancelable Fingerprint Templates
from scipy.linalg import hadamard
class IMM(LSH):
    def __init__(self, m, r, emb_size, device="cpu", seed=None):
        super().__init__()
        self.m = m
        self.r = r
        self.emb_size = emb_size
        self.device = device
        self.seed = seed
    
    def setup(self, seed=None):
        generator = None
        effective_seed = self.seed if seed is None else seed
        if effective_seed is not None:
            generator = torch.Generator(device=self.device)
            generator.manual_seed(int(effective_seed))
        H = torch.Tensor(hadamard(self.emb_size))
        R = torch.argsort(torch.rand(self.m, self.emb_size, device=self.device, generator=generator), dim=1)[:,:self.r]
        H_n = H[R.to(H.device)]
        return H_n.to(self.device)
        
    def hashing(self, x, H=None):
        if H == None:
            H = self.setup() 
        H = H.to(self.device)    
        mat = H.matmul(x.T).transpose(0,2).transpose(1,2)
        code = torch.cat((mat.argmax(dim =2), mat.argmin(dim =2)), dim = 1)
        template = (code, H)
        return template
    
    def score(self, y, template):
        code, R = template
        code = code.to(self.device)
        code_y, _ = self.hashing(y, R)
        return (code == code_y).sum(dim=-1)
    
    def lsp(self, template):
        code, R = template
        code = code.to(self.device)
        R = R.to(self.device)
        code_max = code[:,:code.size(1)//2]
        code_min = code[:,code.size(1)//2:]
        def IMM_lsp(x):
            x = x.to(self.device)
            temp = R.matmul(x.T).transpose(0,2).transpose(1,2)
            value_max = temp.gather(-1, code_max.unsqueeze(-1)).expand_as(temp)
            value_min = temp.gather(-1, code_min.unsqueeze(-1)).expand_as(temp)
            return torch.cat(((value_max - temp), (temp - value_min)), dim = 0)
        return IMM_lsp
