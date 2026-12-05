import torch

def apply_rope(x,positions,base=10000):
    B,H,T,D=x.shape

    assert D%2==0

    # 旋转频率
    inv_freq=1.0/(
        base**(
            torch.arange(0,D,2,device=x.device).float()/D
        )
    )

    angles=positions.float()[:, None]*inv_freq[None,:]

    cos=angles.cos()[None,None,:,:]
    sin=angles.sin()[None,None,:,:]

    x_even=x[..., 0::2]
    x_odd=x[..., 1::2]

    out_even=x_even*cos-x_odd*sin
    out_odd=x_even*sin+x_odd*cos

    out=torch.stack(
        [out_even, out_odd], dim=-1
    ).flatten(-2)

    return out