import torch
from torch.nn import functional as F
from .pilot10 import objective, protocol, parent, TRAIN, DEV, AUDIT, ARMS


def test_listwise_matches_registered_control():
    s=torch.tensor([[1.,2.,3.],[0.,1.,2.]],requires_grad=True); g=torch.tensor([[0.,2.,1.],[0.,0.,0.]])
    gain=2**g-1; target=gain/gain.sum(-1,keepdim=True).clamp_min(1)
    expected=(-(s.log_softmax(-1)*target).sum(-1)*(gain.sum(-1)>0)).mean()
    torch.testing.assert_close(objective(s,g,'listwise'),expected,rtol=0,atol=0)


def test_pairwise_and_detached_weights():
    g=torch.tensor([[2.,1.,0.,0.]])
    s=torch.tensor([[.1,.4,-.3,.9]],requires_grad=True)
    diff=torch.stack([s[0,j]-s[0,i] for i,j in ((0,1),(0,2),(0,3),(1,2),(1,3))])
    w=1+3*diff.detach().sigmoid()
    for arm,expected in [('pairwise',F.softplus(diff).mean()),('hard',(w*F.softplus(diff)).sum()/w.sum())]:
        a=objective(s,g,arm); torch.testing.assert_close(a,expected)
        torch.testing.assert_close(torch.autograd.grad(a,s,retain_graph=True)[0],torch.autograd.grad(expected,s,retain_graph=True)[0])


def test_permutation_zero_and_order():
    s=torch.tensor([[2.,1.,0.]],requires_grad=True); g=torch.tensor([[2.,1.,0.]])
    for arm in ARMS:
        a=objective(s,g,arm); b=objective(s.flip(-1),g.flip(-1),arm); torch.testing.assert_close(a,b)
        zero=objective(s,torch.zeros_like(g),arm); assert float(zero.detach())==0 and torch.equal(torch.autograd.grad(zero,s)[0],torch.zeros_like(s))
        if arm!='listwise': assert a<objective(-s,g,arm)


def test_protocol_parent_and_split():
    assert not(set(TRAIN)&set(DEV+AUDIT) or set(DEV)&set(AUDIT))
    p=protocol(); assert p['train_pool']=='idf' and p['batch']==16 and p['epochs']==2
    for seed in p['seeds']:
        a=parent(seed); b=parent(seed); assert all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items())
