import torch
def fixed_cov(other,*,stride):
    B,L,H,D=other.shape
    z=other[:,::stride].transpose(1,2).reshape(B*H,-1,D).float()
    z=(z-z.mean(1,keepdim=True)).to(other.dtype)
    c=torch.bmm(z.transpose(1,2),z,out_dtype=torch.float32)/z.size(1)
    c=(c+c.transpose(1,2))*.5
    return (c/c.diagonal(dim1=-2,dim2=-1).mean(-1).clamp_min(1e-8)[:,None,None]).contiguous()
