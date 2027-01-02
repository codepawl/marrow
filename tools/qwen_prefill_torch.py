"""Compiled FP16 Torch peers for bench_cuda_prefill. Only one request runs at a time."""
from __future__ import annotations

import json
from time import perf_counter

import torch
from torch.nn import functional as F
from safetensors import safe_open


FP16_OPTIONS = {"emulate_precision_casts": True}


def weights(path, cfg):
    with safe_open(str(path / "model.safetensors"), framework="pt", device="cpu") as source:
        def get(name):
            return source.get_tensor(name + ".weight")

        def gpu(value):
            return value.to(dtype=torch.float16, device="cuda").contiguous()

        embed = get("model.embed_tokens")
        head = get("lm_head") if "lm_head.weight" in source.keys() else embed
        tied = torch.equal(head, embed)
        embedding = gpu(embed)
        output = embedding if tied else gpu(head)
        layers = []
        for index in range(cfg["num_hidden_layers"]):
            prefix = f"model.layers.{index}."
            def layer(key):
                return gpu(get(prefix + key))

            def pack(*keys):
                return gpu(torch.cat([get(prefix + k + "_proj") for k in keys]))

            layers.append((
                layer("input_layernorm"),
                pack("self_attn.q", "self_attn.k", "self_attn.v"),
                layer("self_attn.o_proj"),
                layer("post_attention_layernorm"),
                pack("mlp.gate", "mlp.up"),
                layer("mlp.down_proj"),
                layer("self_attn.q_norm") if cfg["model_type"] == "qwen3" else None,
                layer("self_attn.k_norm") if cfg["model_type"] == "qwen3" else None,
            ))
        return embedding, layers, layer_final(source), output


def layer_final(source):
    return source.get_tensor("model.norm.weight").to(dtype=torch.float16, device="cuda")


def rms_norm(x, weight, eps):
    z = x.float()
    return (z * torch.rsqrt(z.square().mean(dim=-1, keepdim=True) + eps)).half() * weight


def decoder(cfg, peer):
    nq, nk = cfg["num_attention_heads"], cfg["num_key_value_heads"]
    dh = cfg["head_dim"]
    eps = cfg["rms_norm_eps"]

    def rotate(x, cs, sn):
        a, b = x.chunk(2, dim=-1)
        return torch.cat((a * cs - b * sn, b * cs + a * sn), dim=-1)

    def block(x, cs, sn, pos, mask, keys, values, weights):
        ln, qkv, out, post, gu, down, qn, kn = weights
        n = x.shape[0]
        q, k, v = F.linear(rms_norm(x, ln, eps), qkv).split([nq * dh, nk * dh, nk * dh], dim=-1)
        q = q.view(n, nq, dh)
        k = k.view(n, nk, dh)
        if qn is not None:
            q, k = rms_norm(q, qn, eps), rms_norm(k, kn, eps)
        q = rotate(q, cs, sn).transpose(0, 1).unsqueeze(0)
        k = rotate(k, cs, sn).transpose(0, 1).unsqueeze(0)
        v = v.view(n, nk, dh).transpose(0, 1).unsqueeze(0)
        if n > 1:
            keys[:, :, :n].copy_(k)
            values[:, :, :n].copy_(v)
        else:
            keys.index_copy_(2, pos, k)
            values.index_copy_(2, pos, v)
            k, v = keys, values
        if peer == "gqa":
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=n > 1, enable_gqa=True)
        else:
            if n > 1:
                k = k.repeat_interleave(nq // nk, dim=1)
                v = v.repeat_interleave(nq // nk, dim=1)
            else:
                q = q.reshape(1, nk, nq // nk, dh)
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=n > 1)
            if n == 1:
                a = a.reshape(1, nq, 1, dh)
        h = x + F.linear(a.squeeze(0).transpose(0, 1).reshape(n, nq * dh), out)
        gate, up = F.linear(rms_norm(h, post, eps), gu).chunk(2, dim=-1)
        return h + F.linear(F.silu(gate) * up, down)

    def greedy(x, ln, head):
        return F.linear(rms_norm(x[-1:], ln, eps), head).argmax(dim=-1)

    return compile_fp16(block), compile_fp16(greedy)


def compile_fp16(fn):
    # Inductor can fuse away FP16 rounding between normalization and scaling.
    # Preserve the same cast boundaries for every shape and both attention paths.
    return torch.compile(fn, backend="inductor", dynamic=False, fullgraph=True,
                         options=FP16_OPTIONS)


def capture(fn, pool):
    for _ in range(3):
        fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, pool=pool):
        fn()
    return graph


@torch.inference_mode()
def prepare(model, cases, ctx, peer):
    from torch._dynamo.utils import counters
    cfg = json.loads((model / "config.json").read_bytes())
    if (cfg["model_type"] != "qwen3" or cfg["hidden_act"] != "silu" or peer not in ("sdpa", "gqa")
            or any(cfg.get(k) for k in ("attention_bias", "mlp_bias", "use_sliding_window", "rope_scaling"))):
        raise ValueError("Unsupported architecture or attention implementation.")
    emb, layers, ln, head = weights(model, cfg)
    tensors = [emb, ln] + ([] if head is emb else [head])
    tensors.extend(t for layer in layers for t in layer if t is not None)
    dh = cfg["head_dim"]
    caches = torch.zeros(len(layers), 2, 1, cfg["num_key_value_heads"], ctx, dh,
                         device="cuda", dtype=torch.float16)
    if not all(t.is_cuda and t.dtype == torch.float16 for t in [*tensors, caches]):
        raise ValueError("Torch placement or precision mismatch.")
    # Each input length specializes a prefill and a decode graph, with two
    # block variants for the residual stream and alignment of the final row.
    limits = {}
    for c in cases:
        n = len(c["ids"])
        limits[n] = max(limits.get(n, 0), n + len(c["expected"] or [0]))
    torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 6 * len(limits))
    block, greedy = decoder(cfg, peer)
    steps = torch.arange(ctx, device="cuda")
    inv = cfg["rope_theta"] ** (-torch.arange(0, dh, 2, device="cuda", dtype=torch.float32) / dh)
    angles = steps[:, None, None] * inv
    cos, sin = angles.cos().half(), angles.sin().half()
    pos = torch.zeros(1, device="cuda", dtype=torch.long)
    last = torch.zeros_like(pos)
    generated = torch.empty(ctx, device="cuda", dtype=torch.long)
    groups = {n: torch.zeros(n, device="cuda", dtype=torch.long) for n in sorted(limits, reverse=True)}
    ids = {c["id"]: torch.tensor(c["ids"], dtype=torch.long, pin_memory=True) for c in cases}
    print("loaded", torch.__version__, cfg["model_type"], torch.cuda.mem_get_info(), flush=True)

    def forward(tokens, prompt, limit):
        if prompt:
            n = tokens.shape[0]
            pos.fill_(n)
            cs, sn = cos[:n], sin[:n]
            mask = None
        else:
            cs, sn = cos.index_select(0, pos), sin.index_select(0, pos)
            mask = (steps[:limit] <= pos).view(1, 1, 1, -1)
        x = F.embedding(tokens, emb)
        for w, cache in zip(layers, caches):
            x = block(x, cs, sn, pos, mask, cache[0][:, :, :limit], cache[1][:, :, :limit], w)
        last.copy_(greedy(x, ln, head))
        if not prompt:
            generated.index_copy_(0, pos, last)
            pos.add_(1)

    start = perf_counter()
    # All cross-graph state is allocated outside the capture. Replays are
    # serialized on one stream, so scratch is safe to reuse across shapes.
    pool = torch.cuda.graph_pool_handle()
    prefill, decode = {}, {}
    for n, buf in groups.items():
        prefill[n] = capture(lambda: forward(buf, True, ctx), pool)
        if limits[n] == n + 1:
            continue
        pos.zero_()
        decode[n] = capture(lambda: forward(last, False, limits[n]), pool)
    torch.cuda.synchronize()
    stats = dict(counters["stats"])
    if stats.get("unique_graphs", 0) < 2 or counters["graph_break"]:
        raise RuntimeError(f"Invalid compile counters {stats!r} breaks {counters['graph_break']!r}")
    info = dict(torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
                backend="inductor", attention=peer, graphs=stats, fullgraph=True, cuda_graph_replay=True,
                compile_capture_s=perf_counter()-start, dtype="float16", device="cuda",
                weight_bytes=sum(t.nbytes for t in tensors), kv_bytes=caches.nbytes,
                context=ctx, decode_attended_limits=limits, **FP16_OPTIONS,
                peak_bytes=torch.cuda.max_memory_allocated())

    @torch.inference_mode()
    def request(case, tokens):
        # No full-cache memset between requests. All live keys and values are
        # overwritten in prefill, and the decode mask excludes future slots.
        host = ids[case["id"]]
        n = host.numel()
        start = perf_counter()
        groups[n].copy_(host, non_blocking=True)
        prefill[n].replay()
        first = last.item()
        elapsed = perf_counter() - start
        for _ in range(tokens - 1):
            decode[n].replay()
        output = [first] + generated[n:n + tokens - 1].tolist()
        return dict(prefill_ms=elapsed * 1000, token_ids=output,
                    prompt_tokens=n, prompt_digest=case["digest"])

    # Graphs store raw addresses. Hold the forward closure (including model
    # weights, rotary tables and KV tensors) for the entire replay lifetime.
    request.forward = forward
    for c in cases:
        result = request(c, 1)
        if groups[len(c["ids"])].tolist() != c["ids"]:
            raise ValueError("Incorrect device input after graph replay.")
        if c["expected"] and c["expected"][:1] != result["token_ids"]:
            raise ValueError("Compiled first token differs from the reference.")
    return info, request
