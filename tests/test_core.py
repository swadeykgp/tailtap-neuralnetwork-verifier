import torch
import pytest
import numpy as np
from pathlib import Path
from tailtap_cd import CertTinyCDNet, Verifier, interval_bounds, certified_loss, project_conv_l1, mask_metrics, pareto_front, select_model, load_model, save_model
from tailtap_cd.data import PairedDataset, split_dataset
from tailtap_cd.cli import main

torch.set_num_threads(1)

@pytest.mark.parametrize('depth,channels',[(2,3),(3,13)])
def test_nominal_and_sample_containment(depth,channels):
    torch.manual_seed(17); m=CertTinyCDNet(channels,2,depth).double().eval(); v=Verifier(m); a=torch.rand(1,channels,8,8,dtype=torch.double); b=torch.rand_like(a); coords=[(0,0),(3,4),(7,7)]
    with torch.no_grad(): z=m(a,b)[0,0]
    r0=v.certify(a,b,0.,'crown',coords,chunk_size=2)
    torch.testing.assert_close(r0.lower[r0.evaluated],z[r0.evaluated]); torch.testing.assert_close(r0.upper[r0.evaluated],z[r0.evaluated])
    base=v.certify(a,b,.02,'ibp',coords)
    for method in ('tailtap','head','crown'):
        r=v.certify(a,b,.02,method,coords,chunk_size=2)
        assert torch.all(r.lower[r.evaluated]>=base.lower[r.evaluated]-1e-10)
        assert torch.all(r.upper[r.evaluated]<=base.upper[r.evaluated]+1e-10)
        assert torch.isnan(r.lower[~r.evaluated]).all()
        for _ in range(12):
            with torch.no_grad(): sample=m(a+(torch.rand_like(a)*2-1)*.02,b+(torch.rand_like(b)*2-1)*.02)[0,0][r.evaluated]
            assert (sample>=r.lower[r.evaluated]-1e-9).all() and (sample<=r.upper[r.evaluated]+1e-9).all()

def test_exact_linear_active_case():
    # Positive weights/inputs keep every ReLU active. All extrema occur at the two box corners.
    m=CertTinyCDNet(1,1,2).double().eval()
    with torch.no_grad():
        for p in m.parameters(): p.fill_(.05)
    a=torch.ones(1,1,4,4,dtype=torch.double); b=a.clone(); v=Verifier(m)
    r=v.certify(a,b,.1,'crown',chunk_size=3)
    with torch.no_grad(): l=m(a-.1,b-.1)[0,0]; u=m(a+.1,b+.1)[0,0]
    torch.testing.assert_close(r.lower,l); torch.testing.assert_close(r.upper,u)
    assert r.certified_change.all()

def test_relu_crossing_affine_lower():
    # Direct single-ReLU graph: ReLU([-1,2]), including negative specification.
    from tailtap_cd.bounds import IntervalGraph
    g=object.__new__(IntervalGraph); g.nodes=[]
    lo=torch.tensor([[[[-1.]]]],dtype=torch.double); hi=torch.tensor([[[[2.]]]],dtype=torch.double)
    g.input=g.add('input','box',(),lo,hi); g.output=g.relu('relu',g.input)
    c=torch.tensor([[0,0]])
    assert g.affine_lower(c,1.,{g.input}).item()<=0
    assert -g.affine_lower(c,-1.,{g.input}).item()==pytest.approx(2.)

def test_training_gradient_and_projection():
    torch.manual_seed(4); m=CertTinyCDNet(3,2); a=torch.rand(2,3,8,8); b=torch.rand_like(a); y=torch.ones(2,1,8,8)
    with torch.no_grad(): m.outc.bias.fill_(-1.)
    l,_=certified_loss(m,a,b,y,epsilon=.01,weight=.2); l.backward(); grad=m.outc.bias.grad.clone(); m.zero_grad()
    clean,_=certified_loss(m,a,b,y,weight=0.); clean.backward(); assert not torch.allclose(grad,m.outc.bias.grad)
    project_conv_l1(m,.5)
    for layer in m.modules():
        if isinstance(layer,torch.nn.Conv2d): assert (layer.weight.abs().sum((1,2,3))<=.500001).all()

def test_checkpoint_and_diagnostics():
    p=Path(__file__).resolve().parents[1]/'models/rgb_base16.pt'; m=load_model(p); assert sum(x.numel() for x in m.parameters())==164929
    x=torch.rand(1,3,8,8); v=Verifier(m); r=v.certify(x,x,1e-4,coordinates=[(3,4)],method='tailtap'); assert r.evaluated.sum()==1
    d=v.diagnostics(x,x,.01); assert d[0]['mean_width']==pytest.approx(.02); assert all(q['max_width']>=q['mean_width']>=0 for q in d)

def test_masks_and_selection():
    c=np.array([[1,1,0],[0,0,1]],bool); m=mask_metrics(c,np.ones_like(c),c)
    assert m['components']==2 and m['min_component']==1 and m['overlap']==.5 and m['false_positive_fraction']==0
    rows=[dict(f1=.7,coverage=.4,params=100),dict(f1=.6,coverage=.3,params=120),dict(f1=.8,coverage=.2,params=200)]
    assert len(pareto_front(rows))==2 and select_model(rows,150)==rows[0]

def test_cli_and_dataset(tmp_path):
    root=tmp_path/'data'
    for d in ('time1','time2','label'): (root/d).mkdir(parents=True)
    for i in range(4):
        for d in ('time1','time2'): np.save(root/d/f'{i}.npy',np.random.default_rng(i).random((3,8,8),dtype=np.float32))
        np.save(root/'label'/f'{i}.npy',np.zeros((8,8),dtype=np.uint8))
    ds=PairedDataset(root); tr,va=split_dataset(ds,seed=42); assert len(tr)==3 and len(va)==1
    out=tmp_path/'train'; main(['train','--data',str(root),'--output',str(out),'--base','2','--epochs','1','--batch-size','2'])
    args=['--weights',str(out/'best.pt'),'--time1',str(root/'time1/0.npy'),'--time2',str(root/'time2/0.npy')]
    main(['predict',*args,'--output',str(tmp_path/'pred')]); assert (tmp_path/'pred/change.png').exists()
    main(['certify',*args,'--output',str(tmp_path/'cert'),'--epsilon','0.01','--method','tailtap']); r=np.load(tmp_path/'cert/bounds.npz'); assert r['evaluated'].all()
    main(['diagnose',*args,'--output',str(tmp_path/'diag'),'--epsilon','0.01']); assert (tmp_path/'diag/interval_widths.json').exists()

def test_invalid_and_empty():
    v=Verifier(CertTinyCDNet(3,1)); x=torch.zeros(1,3,4,4)
    with pytest.raises(ValueError): v.certify(x,x,-.1)
    with pytest.raises(ValueError): v.certify(x,x,.1,coordinates=[(4,0)])
    r=v.certify(x,x,.1,coordinates=[]); assert not r.evaluated.any() and not r.certified_change.any()

def test_evaluation_and_negative_certificate():
    from tailtap_cd import evaluate_dataset
    m=CertTinyCDNet(1,1,2).double(); a=torch.ones(1,1,4,4,dtype=torch.double); b=a.clone()
    with torch.no_grad():
        for p in m.parameters(): p.zero_()
        m.outc.bias.fill_(-1.)
    r=Verifier(m).certify(a,b,.1,'tailtap',clip=(0,1))
    assert r.certified_no_change.all() and not r.certified_change.any()
    with torch.no_grad(): m.outc.bias.fill_(1.)
    stats=evaluate_dataset(m,[(a[0],b[0],torch.ones(1,4,4))],.1,pixels_per_image=3)
    assert stats['coverage']==1 and stats['evaluated_positive_pixels']==3 and stats['f1']==1
