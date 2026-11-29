from __future__ import annotations
import torch
from torch import nn

class CausalConv1d(nn.Conv1d):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs); self.left=(self.kernel_size[0]-1)*self.dilation[0]
    def forward(self,x):
        return super().forward(nn.functional.pad(x,(self.left,0)))

class TCNEncoder(nn.Module):
    def __init__(self,in_dim,hidden,layers=4,dropout=.1):
        super().__init__(); mods=[]
        for i in range(layers):
            inc=in_dim if i==0 else hidden
            mods += [CausalConv1d(inc,hidden,3,dilation=2**i),nn.GroupNorm(8,hidden),nn.GELU(),nn.Dropout(dropout)]
        self.net=nn.Sequential(*mods)
    def forward(self,x): return self.net(x.transpose(1,2))[:,:,-1]

class GraphConv(nn.Module):
    def __init__(self,dim): super().__init__(); self.self_fc=nn.Linear(dim,dim); self.neigh_fc=nn.Linear(dim,dim); self.norm=nn.LayerNorm(dim)
    def forward(self,x,adj):
        deg=adj.sum(-1,keepdim=True).clamp_min(1); neigh=torch.einsum('ij,bjd->bid',adj,x)/deg
        return self.norm(x+torch.relu(self.self_fc(x)+self.neigh_fc(neigh)))
