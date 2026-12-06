"""Compact additive-skip change detector; compatible with the original RGB weights."""
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

class ConvBlock(nn.Module):
    def __init__(self, a, b):
        super().__init__(); self.c1 = nn.Conv2d(a,b,3,padding=1); self.c2 = nn.Conv2d(b,b,3,padding=1)
    def forward(self,x): return F.relu(self.c2(F.relu(self.c1(x))))

class DownStride(nn.Module):
    def __init__(self,a,b):
        super().__init__(); self.c = nn.Conv2d(a,b,3,stride=2,padding=1)
    def forward(self,x): return F.relu(self.c(x))

class UpNN(nn.Module):
    def __init__(self,a,b):
        super().__init__(); self.c = nn.Conv2d(a,b,3,padding=1)
    def forward(self,x): return F.relu(self.c(F.interpolate(x,scale_factor=2,mode='nearest')))

class CertTinyCDNet(nn.Module):
    """Single-logit CD network. depth = number of downsampling stages (2 or 3)."""
    def __init__(self, in_channels=3, base=16, depth=2):
        super().__init__()
        if in_channels < 1 or base < 1 or depth not in (2,3): raise ValueError('positive channels/base and depth 2 or 3 required')
        self.in_channels, self.base, self.depth = in_channels,base,depth
        self.stem=ConvBlock(2*in_channels,base)
        for i in range(1,depth+1):
            a,b=base*2**(i-1),base*2**i
            setattr(self,f'down{i}',DownStride(a,b)); setattr(self,f'enc{i+1}',ConvBlock(b,b))
        for i in reversed(range(depth)):
            a,b=base*2**(i+1),base*2**i
            setattr(self,f'up{i}',UpNN(a,b)); setattr(self,f'dec{i+1}',ConvBlock(b,b))
        self.outc=nn.Conv2d(base,1,1)
    def validate_pair(self,a,b):
        if a.shape != b.shape or a.ndim!=4 or a.shape[1]!=self.in_channels: raise ValueError('expected equal N,C,H,W input pairs with configured channels')
        if a.shape[0]<1 or min(a.shape[-2:])<2**self.depth or any(s%(2**self.depth) for s in a.shape[-2:]): raise ValueError(f'height and width must be positive multiples of {2**self.depth}')
        if a.device!=b.device or a.dtype!=b.dtype or not a.is_floating_point(): raise ValueError('inputs must share floating dtype and device')
        if not torch.isfinite(a).all() or not torch.isfinite(b).all(): raise ValueError('inputs must be finite')
    def forward_encoder(self,a,b):
        feats=[self.stem(torch.cat((a,b),1))]
        for i in range(1,self.depth+1): feats.append(getattr(self,f'enc{i+1}')(getattr(self,f'down{i}')(feats[-1])))
        return tuple(feats)
    def forward_features(self,*feats):
        x=feats[-1]
        for i in reversed(range(self.depth)): x=getattr(self,f'dec{i+1}')(getattr(self,f'up{i}')(x)+feats[i])
        return x
    def forward_decoder(self,*feats): return self.outc(self.forward_features(*feats))
    def forward(self,a,b):
        self.validate_pair(a,b); return self.forward_decoder(*self.forward_encoder(a,b))
    @property
    def config(self): return dict(in_channels=self.in_channels,base=self.base,depth=self.depth)

def load_model(path, device='cpu'):
    """Load tensor-only state dictionaries or supported legacy checkpoint dictionaries."""
    obj=torch.load(Path(path),map_location='cpu',weights_only=True)
    state=obj.get('model_state_dict',obj)
    if all(k.startswith('core.') for k in state): state={k[5:]:v for k,v in state.items()}
    w=state['stem.c1.weight']; cfg=dict(in_channels=w.shape[1]//2,base=w.shape[0],depth=3 if 'down3.c.weight' in state else 2)
    model=CertTinyCDNet(**cfg); model.load_state_dict(state,strict=True)
    return model.to(device).eval()

def save_model(model,path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    torch.save({'model_state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},'config':model.config},path)
