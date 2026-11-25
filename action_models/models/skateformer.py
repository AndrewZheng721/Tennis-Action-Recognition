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


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features, drop=0.0):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, in_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.drop(self.act(self.fc1(x)))
        return self.drop(self.fc2(x))


def type_1_partition(x, partition_size):
    b, c, t, v = x.shape
    n, k = partition_size
    x = x.view(b, c, t // n, n, v // k, k)
    return x.permute(0, 2, 4, 3, 5, 1).contiguous().view(-1, n, k, c)


def type_1_reverse(parts, original_size, partition_size):
    t, v = original_size
    n, k = partition_size
    b = int(parts.shape[0] / (t * v / n / k))
    x = parts.view(b, t // n, v // k, n, k, -1)
    return x.permute(0, 5, 1, 3, 2, 4).contiguous().view(b, -1, t, v)


def type_2_partition(x, partition_size):
    b, c, t, v = x.shape
    n, k = partition_size
    x = x.view(b, c, t // n, n, k, v // k)
    return x.permute(0, 2, 5, 3, 4, 1).contiguous().view(-1, n, k, c)


def type_2_reverse(parts, original_size, partition_size):
    t, v = original_size
    n, k = partition_size
    b = int(parts.shape[0] / (t * v / n / k))
    x = parts.view(b, t // n, v // k, n, k, -1)
    return x.permute(0, 5, 1, 3, 4, 2).contiguous().view(b, -1, t, v)


def type_3_partition(x, partition_size):
    b, c, t, v = x.shape
    n, k = partition_size
    x = x.view(b, c, n, t // n, v // k, k)
    return x.permute(0, 3, 4, 2, 5, 1).contiguous().view(-1, n, k, c)


def type_3_reverse(parts, original_size, partition_size):
    t, v = original_size
    n, k = partition_size
    b = int(parts.shape[0] / (t * v / n / k))
    x = parts.view(b, t // n, v // k, n, k, -1)
    return x.permute(0, 5, 3, 1, 2, 4).contiguous().view(b, -1, t, v)


def type_4_partition(x, partition_size):
    b, c, t, v = x.shape
    n, k = partition_size
    x = x.view(b, c, n, t // n, k, v // k)
    return x.permute(0, 3, 5, 2, 4, 1).contiguous().view(-1, n, k, c)


def type_4_reverse(parts, original_size, partition_size):
    t, v = original_size
    n, k = partition_size
    b = int(parts.shape[0] / (t * v / n / k))
    x = parts.view(b, t // n, v // k, n, k, -1)
    return x.permute(0, 5, 3, 1, 4, 2).contiguous().view(b, -1, t, v)


def rel_index(n):
    coord = torch.arange(n)
    return coord[:, None] - coord[None, :] + n - 1


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, rel_type, num_heads, partition_size, attn_drop=0.0, rel=True):
        super().__init__()
        self.rel_type = rel_type
        self.num_heads = num_heads
        self.partition_size = partition_size
        self.scale = num_heads ** -0.5
        self.attn_area = partition_size[0] * partition_size[1]
        self.attn_drop = nn.Dropout(attn_drop)
        self.rel = rel
        if rel and rel_type in ("type_1", "type_3"):
            self.relative_position_bias_table = nn.Parameter(torch.zeros(2 * partition_size[0] - 1, num_heads))
            self.register_buffer("relative_position_index", rel_index(partition_size[0]), persistent=False)
            trunc_normal_(self.relative_position_bias_table, std=0.02)
        elif rel:
            self.relative_position_bias_table = nn.Parameter(
                torch.zeros(2 * partition_size[0] - 1, partition_size[1], partition_size[1], num_heads)
            )
            self.register_buffer("relative_position_index", rel_index(partition_size[0]), persistent=False)
            trunc_normal_(self.relative_position_bias_table, std=0.02)

    def _bias(self):
        n, k = self.partition_size
        if self.rel_type in ("type_1", "type_3"):
            bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(n, n, -1)
            bias = bias.unsqueeze(1).unsqueeze(3).repeat(1, k, 1, k, 1, 1).view(self.attn_area, self.attn_area, -1)
            return bias.permute(2, 0, 1).contiguous().unsqueeze(0)
        bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(n, n, k, k, -1)
        bias = bias.permute(0, 2, 1, 3, 4).contiguous().view(self.attn_area, self.attn_area, -1)
        return bias.permute(2, 0, 1).contiguous().unsqueeze(0)

    def forward(self, x):
        b, n, c = x.shape
        qkv = x.reshape(b, n, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn = (q * self.scale) @ k.transpose(-2, -1)
        if self.rel:
            attn = attn + self._bias()
        attn = self.attn_drop(attn.softmax(dim=-1))
        return (attn @ v).transpose(1, 2).reshape(b, n, -1)


class SkateFormerBlock(nn.Module):
    def __init__(self, channels, num_points, kernel_size, num_heads, sizes, attn_drop, drop, rel, drop_path, mlp_ratio):
        super().__init__()
        self.partition_function = [type_1_partition, type_2_partition, type_3_partition, type_4_partition]
        self.reverse_function = [type_1_reverse, type_2_reverse, type_3_reverse, type_4_reverse]
        self.partition_size = list(sizes)
        self.norm_1 = nn.LayerNorm(channels)
        self.mapping = nn.Linear(channels, 2 * channels)
        self.gconv = nn.Parameter(torch.zeros(num_heads // 4, num_points, num_points))
        trunc_normal_(self.gconv, std=0.02)
        self.tconv = nn.Conv2d(
            channels // 4,
            channels // 4,
            kernel_size=(kernel_size, 1),
            padding=((kernel_size - 1) // 2, 0),
            groups=num_heads // 4,
        )
        self.attention = nn.ModuleList(
            [
                MultiHeadSelfAttention(
                    rel_type=f"type_{i + 1}",
                    num_heads=num_heads // 8,
                    partition_size=sizes[i],
                    attn_drop=attn_drop,
                    rel=rel,
                )
                for i in range(4)
            ]
        )
        self.proj = nn.Linear(channels, channels)
        self.proj_drop = nn.Dropout(drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()
        self.norm_2 = nn.LayerNorm(channels)
        self.mlp = Mlp(channels, int(mlp_ratio * channels), drop=drop)

    def forward(self, x):
        b, c, t, v = x.shape
        x = x.permute(0, 2, 3, 1).contiguous()
        skip = x
        f = self.mapping(self.norm_1(x)).permute(0, 3, 1, 2).contiguous()
        f_conv, f_attn = torch.split(f, [c // 2, 3 * c // 2], dim=1)
        parts = torch.chunk(f_conv, 2, dim=1)
        g_in = torch.chunk(parts[0], self.gconv.shape[0], dim=1)
        g = torch.cat([torch.einsum("nctu,vu->nctv", g_in[i], self.gconv[i]) for i in range(self.gconv.shape[0])], dim=1)
        y = [g, self.tconv(parts[1])]
        for i, branch in enumerate(torch.chunk(f_attn, 4, dim=1)):
            n, k = self.partition_size[i]
            part = self.partition_function[i](branch, (n, k))
            part = part.view(-1, n * k, branch.shape[1])
            y.append(self.reverse_function[i](self.attention[i](part), (t, v), (n, k)))
        out = self.proj_drop(self.proj(torch.cat(y, dim=1).permute(0, 2, 3, 1).contiguous()))
        out = skip + self.drop_path(out)
        out = out + self.drop_path(self.mlp(self.norm_2(out)))
        return out.permute(0, 3, 1, 2).contiguous()


class PatchMergingTconv(nn.Module):
    def __init__(self, dim_in, dim_out, kernel_size=7, stride=2):
        super().__init__()
        pad = (kernel_size - 1) // 2
        self.reduction = nn.Conv2d(dim_in, dim_out, kernel_size=(kernel_size, 1), padding=(pad, 0), stride=(stride, 1))
        self.bn = nn.BatchNorm2d(dim_out)

    def forward(self, x):
        return self.bn(self.reduction(x))


class SkateFormerStage(nn.Module):
    def __init__(self, depth, in_channels, out_channels, first, num_points, kernel_size, num_heads, sizes, attn_drop, drop, rel, drop_path, mlp_ratio):
        super().__init__()
        blocks = []
        for i in range(depth):
            down = i == 0 and not first
            blocks.append(
                nn.ModuleDict(
                    {
                        "down": PatchMergingTconv(in_channels if i == 0 else out_channels, out_channels, kernel_size) if down else nn.Identity(),
                        "block": SkateFormerBlock(
                            out_channels,
                            num_points,
                            kernel_size,
                            num_heads,
                            sizes,
                            attn_drop,
                            drop,
                            rel,
                            drop_path[i],
                            mlp_ratio,
                        ),
                    }
                )
            )
        self.blocks = nn.ModuleList(blocks)

    def forward(self, x):
        for block in self.blocks:
            x = block["block"](block["down"](x))
        return x


class SkateFormerNet(nn.Module):
    def __init__(self, num_classes=5, num_points=18, num_frames=64, num_heads=32):
        super().__init__()
        embed_dim = 96
        channels = (96, 192, 192, 192)
        depths = (2, 2, 2, 2)
        sizes = ((8, 3), (8, 6), (8, 3), (8, 6))
        self.embed_dim = embed_dim
        stem = []
        c_in = 3
        for c_out in (6, 9, embed_dim):
            stem.append(nn.Conv2d(c_in, c_out, kernel_size=1))
            if c_out != embed_dim:
                stem.append(nn.GELU())
            c_in = c_out
        self.stem = nn.Sequential(*stem)
        self.joint_person_embedding = nn.Parameter(torch.zeros(embed_dim, num_points))
        trunc_normal_(self.joint_person_embedding, std=0.02)
        dpr = torch.linspace(0, 0.1, sum(depths)).tolist()
        stages = []
        for i, (depth, channel) in enumerate(zip(depths, channels)):
            stages.append(
                SkateFormerStage(
                    depth,
                    embed_dim if i == 0 else channels[i - 1],
                    channel,
                    i == 0,
                    num_points,
                    7,
                    num_heads,
                    sizes,
                    0.1,
                    0.0,
                    True,
                    dpr[sum(depths[:i]) : sum(depths[: i + 1])],
                    4.0,
                )
            )
        self.stages = nn.ModuleList(stages)
        self.head = nn.Linear(channels[-1], num_classes)
        self.num_frames = num_frames

    def forward(self, x, index_t):
        b, _, t, v, _ = x.shape
        x = x.view(b, 3, t, v)
        x = self.stem(x)
        te = x.new_zeros(b, t, self.embed_dim)
        div = torch.exp(torch.arange(0, self.embed_dim, 2, device=x.device, dtype=torch.float32) * -(torch.log(torch.tensor(10000.0, device=x.device)) / self.embed_dim))
        te[:, :, 0::2] = torch.sin(index_t.unsqueeze(-1) * div)
        te[:, :, 1::2] = torch.cos(index_t.unsqueeze(-1) * div)
        x = x + torch.einsum("btc,cv->bctv", te, self.joint_person_embedding)
        for stage in self.stages:
            x = stage(x)
        return self.head(x.mean(dim=(2, 3)))


_ORDER = (0, 1, 3, 2, 4, 5, 7, 9, 6, 8, 10, 11, 13, 15, 12, 14, 16)


class SkateFormer(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()
        self.net = SkateFormerNet(num_classes=num_classes)

    def forward(self, x):
        neck = (x[:, :, 5] + x[:, :, 6]) * 0.5
        joints = [x[:, :, i] for i in (0, 1, 3)]
        joints += [x[:, :, 2], x[:, :, 4], neck]
        joints += [x[:, :, i] for i in _ORDER[5:]]
        x = torch.stack(joints, dim=2).permute(0, 3, 1, 2).unsqueeze(-1)
        b, _, t, _, _ = x.shape
        index = torch.arange(t, device=x.device, dtype=torch.float32).unsqueeze(0).expand(b, t)
        return self.net(x, index)
