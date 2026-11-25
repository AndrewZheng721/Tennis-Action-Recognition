import torch
import torch.nn as nn


class STBlock(nn.Module):
    def __init__(self, dim, heads, drop=0.1):
        super().__init__()
        self.norm_s = nn.LayerNorm(dim)
        self.spatial = nn.MultiheadAttention(dim, heads, dropout=drop, batch_first=True)
        self.norm_t = nn.LayerNorm(dim)
        self.temporal = nn.MultiheadAttention(dim, heads, dropout=drop, batch_first=True)
        self.norm_f = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(), nn.Dropout(drop), nn.Linear(dim * 4, dim))

    def forward(self, x):
        b, t, n, c = x.shape
        s = x.reshape(b * t, n, c)
        s = s + self.spatial(self.norm_s(s), self.norm_s(s), self.norm_s(s), need_weights=False)[0]
        s = s.reshape(b, t, n, c).permute(0, 2, 1, 3).reshape(b * n, t, c)
        s = s + self.temporal(self.norm_t(s), self.norm_t(s), self.norm_t(s), need_weights=False)[0]
        s = s.reshape(b, n, t, c).permute(0, 2, 1, 3)
        return s + self.ffn(self.norm_f(s))


class SkeletonPrompt(nn.Module):
    def __init__(self, num_classes=5, dim=128, depth=4, heads=4, n_prompt=8, maxlen=64):
        super().__init__()
        self.n_prompt = n_prompt
        self.embed = nn.Linear(3, dim)
        self.pos = nn.Parameter(torch.zeros(1, 17, dim))
        self.temp = nn.Parameter(torch.zeros(1, maxlen, 1, dim))
        self.prompt = nn.Parameter(torch.zeros(1, 1, n_prompt, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.trunc_normal_(self.temp, std=0.02)
        nn.init.trunc_normal_(self.prompt, std=0.02)
        self.blocks = nn.ModuleList([STBlock(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.cls = nn.Linear(dim, num_classes)

    def forward(self, x):
        b, t, _, _ = x.shape
        h = self.embed(x) + self.pos + self.temp[:, :t]
        h = torch.cat([self.prompt.expand(b, t, -1, -1), h], dim=2)
        for block in self.blocks:
            h = block(h)
        h = self.norm(h)
        return self.cls(h[:, :, : self.n_prompt].mean(dim=(1, 2)))
