import torch
import torch.nn as nn

_EDGES = (
    (0, 1), (0, 2), (1, 3), (2, 4), (0, 5), (0, 6), (5, 6),
    (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12),
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
)
_G4 = ((0, 1, 2, 3, 4), (5, 7, 9), (6, 8, 10), (11, 12, 13, 14, 15, 16))


def _adj():
    a = torch.eye(17)
    for i, j in _EDGES:
        a[i, j] = 1
        a[j, i] = 1
    return a


class LAGAT(nn.Module):
    def __init__(self, dim, heads=4):
        super().__init__()
        self.heads = heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.proj = nn.Linear(dim, dim)
        bias = torch.zeros(17, 17)
        bias = bias.masked_fill(_adj() == 0, -1e4)
        self.bias = nn.Parameter(bias)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        b, n, c = x.shape
        h = self.heads
        q = self.q(self.norm(x)).view(b, n, h, c // h).transpose(1, 2)
        k = self.k(self.norm(x)).view(b, n, h, c // h).transpose(1, 2)
        v = self.v(self.norm(x)).view(b, n, h, c // h).transpose(1, 2)
        attn = (q @ k.transpose(-2, -1)) * (c // h) ** -0.5
        attn = (attn + self.bias).softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(b, n, c)
        return x + self.proj(out)


class Relay(nn.Module):
    def __init__(self, dim, n_relay, heads=4):
        super().__init__()
        self.heads = heads
        self.relay = nn.Parameter(torch.zeros(1, n_relay, dim))
        nn.init.trunc_normal_(self.relay, std=0.02)
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.self_qkv = nn.Linear(dim, dim * 3)
        self.self_proj = nn.Linear(dim, dim)
        self.ffn = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))

    def _attn(self, q, k, v):
        b, nq, c = q.shape
        h = self.heads
        q = q.view(b, nq, h, c // h).transpose(1, 2)
        k = k.view(b, k.shape[1], h, c // h).transpose(1, 2)
        v = v.view(b, v.shape[1], h, c // h).transpose(1, 2)
        a = (q @ k.transpose(-2, -1)) * (c // h) ** -0.5
        return (a.softmax(dim=-1) @ v).transpose(1, 2).reshape(b, nq, c)

    def forward(self, tokens):
        b = tokens.shape[0]
        r = self.relay.expand(b, -1, -1)
        r = r + self.proj(self._attn(self.q(self.norm_q(r)), self.k(self.norm_kv(tokens)), self.v(self.norm_kv(tokens))))
        qkv = self.self_qkv(self.norm2(r)).chunk(3, dim=-1)
        r = r + self.self_proj(self._attn(*qkv))
        return r + self.ffn(r)


class SkelFormer(nn.Module):
    def __init__(self, num_classes=5, dim=64):
        super().__init__()
        self.embed = nn.Linear(3, dim)
        self.temp = nn.Sequential(nn.Conv1d(dim, dim, 5, padding=2), nn.GELU(), nn.Conv1d(dim, dim, 5, padding=2))
        self.gat = LAGAT(dim)
        self.relay8 = Relay(dim, 8)
        self.relay4 = Relay(dim, 4)
        self.relay2 = Relay(dim, 2)
        self.pos = nn.Parameter(torch.zeros(1, 64, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.t_norm = nn.LayerNorm(dim)
        self.t_attn = nn.MultiheadAttention(dim, 4, batch_first=True)
        self.head = nn.Linear(dim, num_classes)

    def _group(self, x):
        return torch.stack([x[:, list(idx), :].mean(dim=1) for idx in _G4], dim=1)

    def forward(self, x):
        b, t, v, _ = x.shape
        h = self.embed(x)
        y = h.permute(0, 2, 3, 1).reshape(b * v, -1, t)
        y = self.temp(y).reshape(b, v, -1, t).permute(0, 3, 1, 2)
        h = h + y
        h = h.reshape(b * t, v, -1)
        h = self.gat(h)
        h = h + self.relay8(h).mean(dim=1, keepdim=True)
        g4 = self._group(h)
        g4 = g4 + self.relay4(g4).mean(dim=1, keepdim=True)
        upper = g4[:, :3].mean(dim=1)
        lower = g4[:, 3]
        g2 = torch.stack((upper, lower), dim=1)
        r = self.relay2(g2).mean(dim=1).view(b, t, -1)
        r = r + self.pos[:, :t]
        r = r + self.t_attn(self.t_norm(r), self.t_norm(r), self.t_norm(r), need_weights=False)[0]
        return self.head(r.mean(dim=1))
