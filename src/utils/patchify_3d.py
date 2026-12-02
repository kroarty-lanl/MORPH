import torch

_patch_index_cache = {}

def _get_patch_index(D, H, W, pz, py, px, device):
    key = (D, H, W, pz, py, px, device)
    cached = _patch_index_cache.get(key)
    if cached is not None:
        return cached

    nz, ny, nx = D // pz, H // py, W // px
    iz = torch.arange(nz); iy = torch.arange(ny); ix = torch.arange(nx)
    oz = torch.arange(pz); oy = torch.arange(py); ox = torch.arange(px)

    z = (iz[:, None, None, None, None, None] * pz + oz[None, None, None, :, None, None])
    y = (iy[None, :, None, None, None, None] * py + oy[None, None, None, None, :, None])
    x = (ix[None, None, :, None, None, None] * px + ox[None, None, None, None, None, :])

    flat = (z * H + y) * W + x
    idx_cpu = flat.reshape(-1).contiguous()
    inv_idx_cpu = torch.argsort(idx_cpu)

    idx = idx_cpu.to(device)
    inv_idx = inv_idx_cpu.to(device)

    _patch_index_cache[key] = (idx, inv_idx)
    return idx, inv_idx


def custom_patchify_3d(x, patch_size):
    """
    Flexible 3D patch extraction with debug prints:
      - patch_size: int or (pD, pH, pW)
      - if any axis < requested patch_size, we take exactly 1 patch along that axis of full size
    """
    # ——— 0) input shape ———
    B, C, D, H, W = x.shape
    # print(f"[patchify] input shape:   B={B}, C={C}, D={D}, H={H}, W={W}")

    # ——— 1) unpack patch size ———
    if isinstance(patch_size, (tuple, list)):
        pz, py, px = patch_size
    else:
        pz = py = px = patch_size
    # print(f"[patchify] requested patch size: pz={pz}, py={py}, px={px}")

    # ——— 2) adjust for small axes ———
    pz = pz if D >= pz else D
    py = py if H >= py else H
    px = px if W >= px else W
    # print(f"[patchify] adjusted patch size: pz={pz}, py={py}, px={px}")

    # ——— 3) compute number of patches per axis ———
    nz, ny, nx = D // pz, H // py, W // px
    assert D % pz == 0 and H % py == 0 and W % px == 0, \
           f"Dimensions {(D,H,W)} must be divisible by patches {(pz,py,px)}"

    n_patches = nz * ny * nx
    patch_vol = pz * py * px
    idx, _ = _get_patch_index(D, H, W, pz, py, px, x.device)
    x = x.reshape(B, C, D * H * W)
    x = x.index_select(dim=2, index=idx)
    x = x.reshape(B, C, n_patches, patch_vol)
    x = x.permute(0, 2, 1, 3)
    x = x.reshape(B, n_patches, C * patch_vol)
    return x


def custom_unpatchify_3d(x, D, H, W, pz, py, px):
    B, n_patches, feat = x.shape
    patch_vol = pz * py * px
    C = feat // patch_vol
    _, inv_idx = _get_patch_index(D, H, W, pz, py, px, x.device)
    x = x.reshape(B, n_patches, C, patch_vol)
    x = x.permute(0, 2, 1, 3)
    x = x.reshape(B, C, n_patches * patch_vol)
    x = x.index_select(dim=2, index=inv_idx)
    x = x.reshape(B, C, D, H, W)
    return x
