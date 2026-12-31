"""SmolLM2-135M (a Llama) in plain PyTorch: forward pass, training step, batched sampling with a cache."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

N, DIM, HEADS, KV, HID, VOCAB, THETA = 30, 576, 9, 3, 1536, 49152, 100000.0
HD = DIM // HEADS
SCALE = 1024.0  # float16 gradients would round small values to zero


class Norm(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(DIM))

    def forward(self, x):
        return F.rms_norm(x, (DIM,), self.weight, 1e-5)


def rotate(x, pos):
    f = THETA ** (-torch.arange(0, HD, 2, device=x.device).float() / HD)
    a = pos[:, None, :, None].float() * f
    cos, sin = a.cos().to(x.dtype), a.sin().to(x.dtype)
    x1, x2 = x[..., : HD // 2], x[..., HD // 2:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        lin = lambda a, b: nn.Linear(a, b, bias=False)
        self.input_layernorm, self.post_attention_layernorm = Norm(), Norm()
        self.self_attn = nn.ModuleDict(dict(q_proj=lin(DIM, DIM), k_proj=lin(DIM, KV * HD),
                                            v_proj=lin(DIM, KV * HD), o_proj=lin(DIM, DIM)))
        self.mlp = nn.ModuleDict(dict(gate_proj=lin(DIM, HID), up_proj=lin(DIM, HID), down_proj=lin(HID, DIM)))

    def forward(self, x, pos, mask, cache):
        b, t, _ = x.shape
        h, a = self.input_layernorm(x), self.self_attn
        q = rotate(a['q_proj'](h).view(b, t, HEADS, HD).transpose(1, 2), pos)
        k = rotate(a['k_proj'](h).view(b, t, KV, HD).transpose(1, 2), pos)
        v = a['v_proj'](h).view(b, t, KV, HD).transpose(1, 2)
        if cache is not None:
            if cache:
                k, v = torch.cat([cache[0], k], 2), torch.cat([cache[1], v], 2)
            cache[:] = [k, v]
        r = HEADS // KV
        y = F.scaled_dot_product_attention(q, k.repeat_interleave(r, 1), v.repeat_interleave(r, 1), attn_mask=mask)
        x = x + a['o_proj'](y.transpose(1, 2).reshape(b, t, DIM))
        h, m = self.post_attention_layernorm(x), self.mlp
        return x + m['down_proj'](F.silu(m['gate_proj'](h)) * m['up_proj'](h))


class Small(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(VOCAB, DIM)
        self.layers = nn.ModuleList(Block() for _ in range(N))
        self.norm = Norm()

    def forward(self, ids, seen, cache=None):
        """seen: 1 for real tokens, 0 for padding on the left; covers the cache and ids."""
        t, full = ids.shape[1], seen.shape[1]
        pos = (seen.cumsum(1) - 1).clamp(min=0)[:, -t:]
        causal = torch.ones(t, full, dtype=torch.bool, device=ids.device).tril(full - t)
        mask = causal[None, None] & seen[:, None, None, :].bool()
        mask = mask | torch.eye(full, dtype=torch.bool, device=ids.device)[-t:][None, None]
        x = self.embed_tokens(ids)
        for i, layer in enumerate(self.layers):
            x = layer(x, pos, mask, None if cache is None else cache[i])
        return self.norm(x)

    def logits(self, h):
        return h @ self.embed_tokens.weight.T


def load(path, device):
    w = {k.removeprefix('model.'): v.float() for k, v in load_file(path).items() if k != 'lm_head.weight'}
    m = Small()
    m.load_state_dict(w)
    return m.to(device)


def left_pad(seqs, device):
    n = max(map(len, seqs))
    ids = torch.tensor([[0] * (n - len(s)) + s for s in seqs], device=device)
    seen = torch.tensor([[0] * (n - len(s)) + [1] * len(s) for s in seqs], device=device)
    return ids, seen


def train(m, pairs, steps, batch=16, lr=1e-4, seed=0):
    """pairs: (prompt ids, answer ids). Only the answer counts in the loss."""
    dev = next(m.parameters()).device
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.01)
    order, m_loss = [], 0.0
    for s in range(steps):
        if len(order) < batch:
            order += torch.randperm(len(pairs), generator=g).tolist()
        pick, order = [pairs[i] for i in order[:batch]], order[batch:]
        ids, seen = left_pad([p + a for p, a in pick], dev)
        target = ids.clone()
        for r, (p, a) in enumerate(pick):
            target[r, : ids.shape[1] - len(a)] = -100
        for gr in opt.param_groups:
            gr['lr'] = lr * min(1, (s + 1) / 20) * (1 - s / steps)
        with torch.autocast(dev.type, dtype=torch.float16 if dev.type == 'cuda' else torch.bfloat16):
            h = m(ids[:, :-1], seen[:, :-1])
        keep = target[:, 1:] != -100
        loss = F.cross_entropy(m.logits(h[keep].float()), target[:, 1:][keep])
        opt.zero_grad(set_to_none=True)
        (loss * SCALE).backward()
        for p in m.parameters():
            p.grad /= SCALE
        nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        m_loss = 0.95 * m_loss + 0.05 * loss.item() if s else loss.item()
    return m_loss


@torch.no_grad()
def answer(m, prompts, temperature=0.0, max_new=40, batch=96, eos=0):
    """One answer per prompt; greedy when temperature is 0."""
    dev, out = next(m.parameters()).device, [None] * len(prompts)
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    for c in range(0, len(order), batch):
        part = order[c:c + batch]
        ids, seen = left_pad([prompts[i] for i in part], dev)
        cache, done, got = [[] for _ in range(N)], torch.zeros(len(part), dtype=torch.bool, device=dev), []
        for _ in range(max_new):
            with torch.autocast(dev.type, dtype=torch.float16 if dev.type == 'cuda' else torch.bfloat16):
                h = m(ids, seen, cache)
            z = m.logits(h[:, -1].float())
            nxt = z.argmax(-1) if temperature == 0 else torch.multinomial((z / temperature).softmax(-1), 1)[:, 0]
            nxt = torch.where(done, eos, nxt)
            got.append(nxt)
            done |= nxt == eos
            if done.all():
                break
            ids, seen = nxt[:, None], torch.cat([seen, torch.ones_like(seen[:, :1])], 1)
        del cache, ids, seen
        for r, row in zip(part, torch.stack(got, 1).tolist()):
            out[r] = row[: row.index(eos)] if eos in row else row
    return out
