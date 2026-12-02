import torch
import torch.nn as nn
import torch.nn.functional as F

def _pad_channel(t, dim, target):
    cur = t.shape[dim]
    if cur >= target:
        return t
    pad_shape = list(t.shape)
    pad_shape[dim] = target - cur
    return torch.cat([t, t.new_zeros(pad_shape)], dim=dim)

def _padded_conv3d(x, conv, tile=32, keep_padded=False):
    # Conv3d channel counts (e.g. conv_filter/hidden_dim=8 for the Ti
    # model) become a tiled dimension once lowered on Tenstorrent, which
    # trips tilize when < 32. Pad in/out channels to the tile width with
    # zero channels/weight rows for this op only — the stored Conv3d
    # weight/bias (and hence checkpoint shapes) are untouched.
    #
    # keep_padded=True skips slicing the output back down to out_ch,
    # leaving it zero-padded to the tile width. Real output channels only
    # depend on real input channels (the extra input channels and the
    # extra weight rows/cols are all zero), so chaining padded tensors
    # across consecutive conv layers without slicing in between is exact
    # — and it avoids XLA fusing the slice-then-repad into a boolean
    # select/pad pattern that the HLO->MHLO converter chokes on.
    out_ch, in_ch = conv.weight.shape[0], conv.weight.shape[1]
    out_p = ((out_ch + tile - 1) // tile) * tile
    in_p = ((in_ch + tile - 1) // tile) * tile
    if out_p == out_ch and in_p == in_ch:
        return conv(x)
    w = _pad_channel(_pad_channel(conv.weight, 0, out_p), 1, in_p)
    b = _pad_channel(conv.bias, 0, out_p) if conv.bias is not None else None
    x = _pad_channel(x, 1, in_p)
    y = F.conv3d(x, w, b, stride=conv.stride, padding=conv.padding,
                 dilation=conv.dilation, groups=conv.groups)
    return y if keep_padded else y[:, :out_ch]

class ConvOperator(nn.Module):
    def __init__(self, max_in_ch, conv_filter, hidden_dim=8):
        """
        A conv‐operator that can take 1..max_in_ch channels dynamically,
        by padding to max_in_ch and projecting down via a 1×1 conv.

        Args:
            max_in_ch  (int): maximum channels you'll ever see (e.g. 3).
            conv_filter(int): final number of output feature maps.
            hidden_dim (int): intermediate channel count after 1×1 conv
                              (defaults to 8).
        """
        super().__init__()
        self.max_in_ch = max_in_ch
        self.hidden_dim = hidden_dim

        # 1×1×1 projection from max_in_ch → hidden_dim
        self.input_proj = nn.Conv3d(max_in_ch, hidden_dim,
                                    kernel_size=1, bias=False)
        

        # now build the “doubling” stack from hidden_dim → conv_filter
        layers = []
        prev = hidden_dim
        # double up until we hit conv_filter
        while prev < conv_filter:
            nxt = min(prev * 2, conv_filter)
            layers += [
                nn.Conv3d(prev, nxt, kernel_size=3, padding=1, bias=False),
                nn.LeakyReLU(0.2, inplace=True)
            ]
            prev = nxt
            
        # (if hidden_dim == conv_filter, this just does one final conv below)
        layers += [
            nn.Conv3d(prev, conv_filter, kernel_size=3, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True)
        ]
        self.conv_stack = nn.Sequential(*layers)

    def forward(self, x):
        # x: (B*t*F, in_ch, D, H, W)
        in_ch = x.shape[1]         # in_ch: actual number of input channels (1 … max_in_ch)
        # pad to max_in_ch if needed
        if in_ch < self.max_in_ch:
            pad_sz = self.max_in_ch - in_ch            # how many channels we need to add
            # create a zero‐tensor of shape (batch, pad_sz, D, H, W)
            pad = x.new_zeros(x.size(0), pad_sz, *x.shape[2:])  # → (B*t*F, pad_sz, D, H, W)
            # concatenate along the channel dimension →
            # resulting shape is (B*t*F, max_in_ch, D, H, W)
            x = torch.cat([x, pad], dim=1)

        # project down to hidden_dim with 1×1×1 conv; keep the result
        # zero-padded to the tile width the whole way through the stack
        # (including through LeakyReLU, since leaky_relu(0) == 0) so
        # nothing ever needs to slice-then-repad mid-stack — that round
        # trip is what XLA was fusing into a boolean select/pad(pred)
        # pattern the HLO->MHLO converter chokes on. Slice back to the
        # real conv_filter channel count exactly once, after the stack.
        x = _padded_conv3d(x, self.input_proj, keep_padded=True)
        for layer in self.conv_stack:
            if isinstance(layer, nn.Conv3d):
                x = _padded_conv3d(x, layer, keep_padded=True)
            else:
                x = layer(x)
        conv_filter = self.conv_stack[-2].weight.shape[0]
        return x[:, :conv_filter]
