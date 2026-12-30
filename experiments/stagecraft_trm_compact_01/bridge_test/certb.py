import torch
import numpy as np
def cert_b_hg2(xk,yk,w4,gammas,uvecs):
    """Clifford HG-2 invariant with activation-realized generators."""
    import numpy as _np
    xk=_np.asarray(xk,dtype=float); yk=_np.asarray(yk,dtype=float); w4=_np.asarray(w4,dtype=float)
    d4=float((w4**2*(xk-yk)**2).sum())
    U=_np.asarray(uvecs,dtype=float)  # [4, D] basis vectors (normalized rows)
    Q=U@U.T
    act_g=[]
    for k in range(4):
        acc=torch.zeros(4,4,dtype=torch.complex128)
        for j in range(4):
            acc=acc+float(Q[k,j])*gammas[j]
        act_g.append(acc)
    Dx=sum(w4[i]*xk[i]*act_g[i] for i in range(4))
    Dy=sum(w4[i]*yk[i]*act_g[i] for i in range(4))
    Ma=(Dx-Dy)@(Dx-Dy)
    I4=torch.eye(4,dtype=torch.complex128)
    resid_act=float((Ma-d4*I4).norm()/(d4*I4.norm()+1e-30))
    Dxe=sum(w4[i]*xk[i]*gammas[i] for i in range(4))
    Dye=sum(w4[i]*yk[i]*gammas[i] for i in range(4))
    Me=(Dxe-Dye)@(Dxe-Dye)
    resid_exact=float((Me-d4*I4).norm()/(d4*I4.norm()+1e-30))
    return {"d4":d4,"residual_exact":resid_exact,"residual_activation":resid_act,"gram_offdiag_max":float(abs(Q-_np.eye(4)).max())}
