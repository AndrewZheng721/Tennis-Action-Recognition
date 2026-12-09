from collections import OrderedDict

import torch
import torch.nn as nn


def trunc_normal_(tensor, std=0.02):
    return nn.init.trunc_normal_(tensor, std=std)


class DropPath(nn.Module):
    def __init__(self, p=0.0):
        super().__init__()
        self.p = p

    def forward(self, x):
        if self.p == 0.0 or not self.training:
            return x
        keep = 1 - self.p
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep)
        return x * mask / keep


class MLP(nn.Module):
    def __init__(self, in_features, hidden_features, drop=0.0):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, in_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.drop(self.act(self.fc1(x)))
        return self.drop(self.fc2(x))


class Attention(nn.Module):
    def __init__(self, dim, num_heads, mode, attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        self.num_heads = num_heads
        self.mode = mode
        self.scale = (dim // num_heads) ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, seqlen):
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        if self.mode == "spatial":
            attn = (q @ k.transpose(-2, -1)) * self.scale
            attn = self.attn_drop(attn.softmax(dim=-1))
            x = (attn @ v).transpose(1, 2).reshape(b, n, c)
        else:
            hd = c // self.num_heads
            qt = q.reshape(-1, seqlen, self.num_heads, n, hd).permute(0, 2, 3, 1, 4)
            kt = k.reshape(-1, seqlen, self.num_heads, n, hd).permute(0, 2, 3, 1, 4)
            vt = v.reshape(-1, seqlen, self.num_heads, n, hd).permute(0, 2, 3, 1, 4)
            attn = (qt @ kt.transpose(-2, -1)) * self.scale
            attn = self.attn_drop(attn.softmax(dim=-1))
            x = (attn @ vt).permute(0, 3, 2, 1, 4).reshape(b, n, c)
        return self.proj_drop(self.proj(x))


class Block(nn.Module):
    def __init__(self, dim, num_heads, drop, attn_drop, drop_path, mode):
        super().__init__()
        self.mode = mode
        self.norm1_s = nn.LayerNorm(dim)
        self.attn_s = Attention(dim, num_heads, "spatial", attn_drop, drop)
        self.norm1_t = nn.LayerNorm(dim)
        self.attn_t = Attention(dim, num_heads, "temporal", attn_drop, drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()
        self.norm2_s = nn.LayerNorm(dim)
        self.norm2_t = nn.LayerNorm(dim)
        self.mlp_s = MLP(dim, dim * 4, drop)
        self.mlp_t = MLP(dim, dim * 4, drop)

    def _spatial(self, x, seqlen):
        x = x + self.drop_path(self.attn_s(self.norm1_s(x), seqlen))
        return x + self.drop_path(self.mlp_s(self.norm2_s(x)))

    def _temporal(self, x, seqlen):
        x = x + self.drop_path(self.attn_t(self.norm1_t(x), seqlen))
        return x + self.drop_path(self.mlp_t(self.norm2_t(x)))

    def forward(self, x, seqlen):
        if self.mode == "stage_ts":
            return self._spatial(self._temporal(x, seqlen), seqlen)
        return self._temporal(self._spatial(x, seqlen), seqlen)


class DSTformer(nn.Module):
    def __init__(self, dim_in=3, dim_feat=256, dim_rep=512, depth=5, num_heads=8, num_joints=17, maxlen=243, drop_rate=0.0, attn_drop_rate=0.0, drop_path_rate=0.0):
        super().__init__()
        self.joints_embed = nn.Linear(dim_in, dim_feat)
        self.pos_drop = nn.Dropout(drop_rate)
        dpr = torch.linspace(0, drop_path_rate, depth).tolist()
        self.blocks_st = nn.ModuleList([Block(dim_feat, num_heads, drop_rate, attn_drop_rate, dpr[i], "stage_st") for i in range(depth)])
        self.blocks_ts = nn.ModuleList([Block(dim_feat, num_heads, drop_rate, attn_drop_rate, dpr[i], "stage_ts") for i in range(depth)])
        self.norm = nn.LayerNorm(dim_feat)
        self.pre_logits = nn.Sequential(OrderedDict([("fc", nn.Linear(dim_feat, dim_rep)), ("act", nn.Tanh())]))
        self.head = nn.Linear(dim_rep, 3)
        self.temp_embed = nn.Parameter(torch.zeros(1, maxlen, 1, dim_feat))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_joints, dim_feat))
        trunc_normal_(self.temp_embed)
        trunc_normal_(self.pos_embed)
        self.ts_attn = nn.ModuleList([nn.Linear(dim_feat * 2, 2) for _ in range(depth)])
        for layer in self.ts_attn:
            layer.weight.data.fill_(0)
            layer.bias.data.fill_(0.5)
        self.dim_feat = dim_feat
        self.dim_rep = dim_rep

    def get_representation(self, x):
        b, f, j, c = x.shape
        x = self.joints_embed(x.reshape(-1, j, c))
        x = x + self.pos_embed
        x = x.reshape(b, f, j, -1) + self.temp_embed[:, :f]
        x = self.pos_drop(x.reshape(b * f, j, -1))
        for i, (st, ts) in enumerate(zip(self.blocks_st, self.blocks_ts)):
            x_st = st(x, f)
            x_ts = ts(x, f)
            alpha = self.ts_attn[i](torch.cat([x_st, x_ts], dim=-1)).softmax(dim=-1)
            x = x_st * alpha[:, :, 0:1] + x_ts * alpha[:, :, 1:2]
        x = self.norm(x).reshape(b, f, j, -1)
        return self.pre_logits(x)

    def lift(self, x):
        return self.head(self.get_representation(x))


def coco_to_h36m(x):
    y = x.new_zeros(x.shape)
    y[..., 0, :] = (x[..., 11, :] + x[..., 12, :]) * 0.5
    y[..., 1, :] = x[..., 12, :]
    y[..., 2, :] = x[..., 14, :]
    y[..., 3, :] = x[..., 16, :]
    y[..., 4, :] = x[..., 11, :]
    y[..., 5, :] = x[..., 13, :]
    y[..., 6, :] = x[..., 15, :]
    y[..., 8, :] = (x[..., 5, :] + x[..., 6, :]) * 0.5
    y[..., 7, :] = (y[..., 0, :] + y[..., 8, :]) * 0.5
    y[..., 9, :] = (y[..., 8, :] + x[..., 0, :]) * 0.5
    y[..., 10, :] = x[..., 0, :]
    y[..., 11, :] = x[..., 5, :]
    y[..., 12, :] = x[..., 7, :]
    y[..., 13, :] = x[..., 9, :]
    y[..., 14, :] = x[..., 6, :]
    y[..., 15, :] = x[..., 8, :]
    y[..., 16, :] = x[..., 10, :]
    return y


class MotionBERT(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()
        self.backbone = DSTformer(drop_rate=0.1, attn_drop_rate=0.1, drop_path_rate=0.1)
        self.cls = nn.Linear(self.backbone.dim_rep, num_classes)

    def forward(self, x):
        rep = self.backbone.get_representation(coco_to_h36m(x))
        return self.cls(rep.mean(dim=(1, 2)))
