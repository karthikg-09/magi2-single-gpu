"""FA4 BSA adapter for fixed-length SP Q and global KV. SM103 inference only."""
import torch
from flash_attn.cute.interface import _flash_attn_fwd
from flash_attn.cute.block_sparsity import BlockSparseTensorsTorch

def attend(q,k,v,cnt,idx):
    zeros=torch.zeros_like(cnt)
    sp=BlockSparseTensorsTorch(zeros,zeros.unsqueeze(-1),cnt,idx,block_size=(256,128))
    return _flash_attn_fwd(q,k,v,block_sparse_tensors=sp,pack_gqa=False,return_lse=True)[:2]

