"""End-to-end streaming D2MoE (upfirst + packed int4 fill) runtime & OpenAI-compatible server.

Designed for consumer GPUs (e.g. RTX 4060 8 GB VRAM + 14 GiB RAM + PCIe 4.0 NVMe SSD):
  - Resident in GPU VRAM (~6.8 GB): all 52 INT8 attention layers, INT8 lm_head, KV cache (ctx=8000),
    all 52 rank-64 upfirst routers, and a single-layer FFN streaming workspace (no 532 MB fp32 copies!).
  - Resident in CPU RAM: INT8 embed_tokens (mmap), all 52 packed INT4 down_t.i4 fill matrices (~3.45 GB),
    pinned 4K-aligned double-buffers for O_DIRECT NVMe DMA, and optional hot FFN RAM cache (--ram-cache-gb).
  - Streamed from NVMe via O_DIRECT directly into pinned host buffers (~5.0 GB/s on PM9A1,
    zero page-cache thrashing, zero Python heap copies!), overlapped with GPU compute on a worker thread:
      * up.i8 (100%) -> Triton INT8 matvec -> rank-64 upfirst router
      * gate.i8 -> Triton indexed INT8 dot ONLY on top active+cascade rows
      * down_t.i8 -> Triton split-K indexed INT8 axpy ONLY on top active rows
      * skipped neurons -> RAM-resident packed INT4 fill via Triton split-K kernel on GPU

Serves OpenAI-compatible SSE endpoints (/health, /v1/models, /v1/chat/completions) on 127.0.0.1:8080.
"""
import argparse
import concurrent.futures
import ctypes
import json
import os
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoTokenizer

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except Exception:
    HAS_TRITON = False


_QUAD = ((-(3.0**0.5), 1.0 / 6.0), (0.0, 2.0 / 3.0), (3.0**0.5, 1.0 / 6.0))

_libc = ctypes.CDLL("libc.so.6", use_errno=True)
_libc.pread.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_longlong]
_libc.pread.restype = ctypes.c_longlong


def _open_odirect(path: Path) -> tuple[int, bool]:
    flags = os.O_RDONLY
    if hasattr(os, "O_DIRECT"):
        try:
            return os.open(path, flags | os.O_DIRECT), True
        except OSError:
            pass
    return os.open(path, flags), False


def _pread_into_ptr(fd: int, ptr: int, nbytes: int, offset: int = 0) -> None:
    done = 0
    while done < nbytes:
        r = _libc.pread(fd, ptr + done, nbytes - done, offset + done)
        if r <= 0:
            err = ctypes.get_errno()
            if r < 0 and err == 4:  # EINTR
                continue
            raise OSError(err, os.strerror(err), f"pread fd={fd} off={offset+done}")
        done += r


def _avail_ram_gb() -> float:
    try:
        with open("/proc/meminfo", "r") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / (1024.0 * 1024.0)
    except Exception:
        pass
    return 0.0


if HAS_TRITON:
    @triton.jit
    def _dense_int8_matvec_kernel(
        Wq_ptr, scale_ptr, x_ptr, out_ptr,
        K, n_rows, stride_wn,
        BLOCK_K: tl.constexpr,
    ):
        row_i = tl.program_id(0)
        if row_i >= n_rows:
            return
        w_row = Wq_ptr + row_i.to(tl.int64) * stride_wn
        sc = tl.load(scale_ptr + row_i)
        acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
        offs = tl.arange(0, BLOCK_K)
        for k0 in range(0, K, BLOCK_K):
            k = k0 + offs
            mask = k < K
            w = tl.load(w_row + k, mask=mask, other=0).to(tl.float32)
            x = tl.load(x_ptr + k, mask=mask, other=0.0).to(tl.float32)
            acc += w * x
        tl.store(out_ptr + row_i, tl.sum(acc, axis=0) * sc)

    @triton.jit
    def _indexed_dot_int8_kernel(
        Wq_ptr, scale_ptr, idx_ptr, x_ptr, out_ptr,
        K, n_rows, stride_wn,
        BLOCK_K: tl.constexpr,
    ):
        row_i = tl.program_id(0)
        if row_i >= n_rows:
            return
        r = tl.load(idx_ptr + row_i)
        w_row = Wq_ptr + r.to(tl.int64) * stride_wn
        sc = tl.load(scale_ptr + r)
        acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
        offs = tl.arange(0, BLOCK_K)
        for k0 in range(0, K, BLOCK_K):
            k = k0 + offs
            mask = k < K
            w = tl.load(w_row + k, mask=mask, other=0).to(tl.float32)
            x = tl.load(x_ptr + k, mask=mask, other=0.0).to(tl.float32)
            acc += w * x
        tl.store(out_ptr + row_i, tl.sum(acc, axis=0) * sc)

    @triton.jit
    def _sparse_down_int8_split_k_kernel(
        Dq_ptr, scale_ptr, idx_ptr, a_ptr, part_ptr,
        H_dim, n_rows, stride_dn, stride_ph,
        ROWS_PER_PROG: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        pid_h = tl.program_id(0)
        pid_k = tl.program_id(1)
        offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = offs < H_dim
        start = pid_k * ROWS_PER_PROG
        end = tl.minimum(start + ROWS_PER_PROG, n_rows)
        acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for i in range(start, end):
            r = tl.load(idx_ptr + i)
            a = tl.load(a_ptr + i).to(tl.float32) * tl.load(scale_ptr + r)
            d = tl.load(Dq_ptr + r.to(tl.int64) * stride_dn + offs, mask=mask, other=0).to(tl.float32)
            acc += a * d
        tl.store(part_ptr + pid_k * stride_ph + offs, acc, mask=mask)

    @triton.jit
    def _int4_fill_split_k_kernel(
        D4_ptr, scale_ptr, idx_ptr, a_ptr, part_ptr,
        P_dim, n_rows, stride_dn, stride_ph,
        ROWS_PER_PROG: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ):
        pid_p = tl.program_id(0)
        pid_k = tl.program_id(1)
        start = pid_k * ROWS_PER_PROG
        end = tl.minimum(start + ROWS_PER_PROG, n_rows)
        offs = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
        mask = offs < P_dim
        acc0 = tl.zeros((BLOCK_P,), dtype=tl.float32)
        acc1 = tl.zeros((BLOCK_P,), dtype=tl.float32)
        for i in range(start, end):
            r = tl.load(idx_ptr + i)
            a = tl.load(a_ptr + i).to(tl.float32) * tl.load(scale_ptr + r)
            b = tl.load(D4_ptr + r.to(tl.int64) * stride_dn + offs, mask=mask, other=0).to(tl.int32)
            acc0 += a * ((b & 15) - 8).to(tl.float32)
            acc1 += a * (((b >> 4) & 15) - 8).to(tl.float32)
        base = part_ptr + pid_k * stride_ph
        tl.store(base + offs * 2, acc0, mask=mask)
        tl.store(base + offs * 2 + 1, acc1, mask=mask)


def centered_rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """GGUF packs MuseGlimmerTextCenteredRMSNorm weights with (1.0 + w) already baked in,
    and output_norm as plain w -> all norms multiply directly by w (no extra +1.0!)."""
    xf = x.float()
    out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w.float()
    return out.to(x.dtype)


def rmsnorm_no_scale(x: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)


def apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    """Interleaved (classic Llama/GGUF) RoPE: pairs (2j, 2j+1).
    llama.cpp permutes Muse-Glimmer attn_q/attn_k into interleaved layout when writing GGUF.
    """
    def rot_interleaved(t):
        tp = t.view(*t.shape[:-1], -1, 2)
        return torch.stack((-tp[..., 1], tp[..., 0]), dim=-1).reshape_as(t)
    q_e = (q * cos) + (rot_interleaved(q) * sin)
    k_e = (k * cos) + (rot_interleaved(k) * sin)
    return q_e, k_e


def int8_linear_gpu(x: torch.Tensor, W_i8: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Memory-efficient per-row symmetric INT8 linear on GPU (Triton matvec for T=1, chunked gemm for T>1)."""
    rows, cols = W_i8.shape
    if x.numel() == cols:  # T == 1 decode
        xf = x.reshape(-1).float().contiguous()
        if HAS_TRITON:
            y = torch.empty((rows,), device=x.device, dtype=torch.float32)
            _dense_int8_matvec_kernel[(rows,)](
                W_i8, scale, xf, y, cols, rows, W_i8.stride(0), BLOCK_K=1024,
            )
        elif rows <= 32768:
            y = (W_i8.to(torch.float32) @ xf) * scale
        else:
            y = torch.empty(rows, device=x.device, dtype=torch.float32)
            chunk = 8192
            for r0 in range(0, rows, chunk):
                r1 = min(rows, r0 + chunk)
                y[r0:r1] = (W_i8[r0:r1].to(torch.float32) @ xf) * scale[r0:r1]
        return y.to(x.dtype).reshape(*x.shape[:-1], rows)
    # Chunked dequantize matmul for prefill to keep VRAM peak low
    out = torch.empty(*x.shape[:-1], rows, device=x.device, dtype=x.dtype)
    x2 = x.reshape(-1, cols)
    o2 = out.reshape(-1, rows)
    chunk = 4096 if rows > 32768 else rows
    for r0 in range(0, rows, chunk):
        r1 = min(rows, r0 + chunk)
        w = W_i8[r0:r1].to(x.dtype) * scale[r0:r1].to(x.dtype)[:, None]
        o2[:, r0:r1] = x2 @ w.T
    return out


def _max_nvme_temp_c() -> float:
    """Return max NVMe sensor temperature in Celsius (0.0 if unavailable)."""
    mx = 0.0
    for base in ("/sys/class/nvme/nvme0",):
        if not os.path.isdir(base):
            continue
        for entry in os.listdir(base):
            if not entry.startswith("hwmon"):
                continue
            hd = os.path.join(base, entry)
            for fn in os.listdir(hd):
                if fn.startswith("temp") and fn.endswith("_input"):
                    try:
                        val = int(Path(hd, fn).read_text().strip()) / 1000.0
                        if val > mx:
                            mx = val
                    except Exception:
                        pass
    return mx


class D2MoEStreamingEngine:
    def __init__(self, pack_dir: str, routers_path: str | None = None, active: float = 0.50,
                 cascade: float = 0.25, beta: float = 0.1, ctx_len: int = 8000,
                 device: str = "cuda", keep_fill4_ram: bool = True,
                 ram_cache_gb: float = 0.0, nvme_temp_limit: float = 78.0):
        t0 = time.time()
        self.pack_dir = Path(pack_dir)
        self.dev = torch.device(device)
        self.dtype = torch.bfloat16
        self.active = active
        self.cascade = cascade
        self.beta = beta
        self.ctx_len = ctx_len
        self.keep_fill4_ram = keep_fill4_ram
        self.nvme_temp_limit = float(nvme_temp_limit)
        self.io_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        self.copy_stream = torch.cuda.Stream(device=self.dev)
        self.lock = threading.Lock()

        self.index = json.loads((self.pack_dir / "pack_index.json").read_text())
        self.cfg_full = AutoConfig.from_pretrained(str(self.pack_dir))
        self.tc = getattr(self.cfg_full, "text_config", self.cfg_full)
        self.L = int(self.tc.num_hidden_layers)
        self.H = int(self.tc.hidden_size)
        self.N = int(self.tc.intermediate_size)
        self.n_q_heads = int(self.tc.num_attention_heads)
        self.n_kv_heads = int(self.tc.num_key_value_heads)
        self.head_dim = int(self.tc.head_dim)
        self.qk_scale = float(self.tc.qk_scale_factor)
        self.rms_eps = float(self.tc.rms_norm_eps)
        self.post_eps = float(self.tc.post_norm_eps)
        self.output_mult = float(self.tc.output_multiplier)
        self.softcap = float(self.tc.final_logit_softcapping)
        self.layer_types = list(self.tc.layer_types)
        self.sliding_window = int(self.tc.sliding_window)
        self.rope_thetas = list(self.tc.layer_rope_theta) if getattr(self.tc, "layer_rope_theta", None) else [500000.0] * self.L
        self.ffn_nbytes = self.N * self.H
        self.d4_nbytes = self.N * (self.H // 2)

        self.tok = AutoTokenizer.from_pretrained(str(self.pack_dir))
        self.tok.padding_side = "left"

        # Load non_ffn weights: embed_tokens mmap in RAM, attention + norms + lm_head on GPU VRAM
        nf = self.pack_dir / "non_ffn"
        emb_shape = tuple(self.index["non_ffn"]["embed_tokens"]["shape"])
        self.emb_i8 = np.memmap(nf / "embed_tokens.i8", dtype=np.int8, mode="r", shape=emb_shape)
        self.emb_scale = np.fromfile(nf / "embed_tokens.scale", dtype=np.float32)

        def _load_i8_gpu(tag):
            sh = tuple(self.index["non_ffn"][tag]["shape"])
            q = torch.from_numpy(np.fromfile(nf / f"{tag}.i8", dtype=np.int8).reshape(sh)).to(self.dev)
            sc = torch.from_numpy(np.fromfile(nf / f"{tag}.scale", dtype=np.float32)).to(self.dev)
            return q, sc

        def _load_vec_gpu(tag):
            return torch.from_numpy(np.fromfile(nf / f"{tag}.f32", dtype=np.float32)).to(self.dev, dtype=self.dtype)

        print(f"Loading non-FFN weights onto {self.dev}...", flush=True)
        self.lm_head_i8, self.lm_head_sc = _load_i8_gpu("lm_head")
        self.final_norm = _load_vec_gpu("norm")
        self.layers_nf = []
        for i in range(self.L):
            p = f"L{i:02d}"
            self.layers_nf.append(dict(
                q=_load_i8_gpu(f"{p}.self_attn.q_proj"),
                k=_load_i8_gpu(f"{p}.self_attn.k_proj"),
                v=_load_i8_gpu(f"{p}.self_attn.v_proj"),
                o=_load_i8_gpu(f"{p}.self_attn.o_proj"),
                ag=_load_i8_gpu(f"{p}.self_attn.gate_proj"),
                in_norm=_load_vec_gpu(f"{p}.input_layernorm"),
                pa_norm=_load_vec_gpu(f"{p}.post_attention_layernorm"),
                pf_norm=_load_vec_gpu(f"{p}.pre_feedforward_layernorm"),
                pof_norm=_load_vec_gpu(f"{p}.post_feedforward_layernorm"),
            ))

        # Precompute RoPE cos/sin tables up to ctx_len
        self._rope_cache = {}
        pos = torch.arange(self.ctx_len, device=self.dev, dtype=torch.float32)
        for th in set(self.rope_thetas):
            if th and th > 0:
                inv_freq = 1.0 / (th ** (torch.arange(0, self.head_dim, 2, device=self.dev, dtype=torch.float32) / self.head_dim))
                freqs = torch.outer(pos, inv_freq)
                emb = freqs.repeat_interleave(2, dim=-1)
                self._rope_cache[th] = (emb.cos().to(self.dtype), emb.sin().to(self.dtype))

        # Open FFN file descriptors with O_DIRECT for zero-copy 5 GB/s NVMe streaming
        self.ffn_fds = []
        self.fill4_ram = []
        for i in range(self.L):
            ld = self.pack_dir / "ffn" / f"L{i:02d}"
            up_fd, up_dir = _open_odirect(ld / "up.i8")
            gt_fd, gt_dir = _open_odirect(ld / "gate.i8")
            dn_fd, dn_dir = _open_odirect(ld / "down_t.i8")
            self.ffn_fds.append(dict(
                up=up_fd, up_direct=up_dir,
                gate=gt_fd, gate_direct=gt_dir,
                down=dn_fd, down_direct=dn_dir,
                up_sc=torch.from_numpy(np.fromfile(ld / "up.scale", dtype=np.float32)).to(self.dev),
                gate_sc=torch.from_numpy(np.fromfile(ld / "gate.scale", dtype=np.float32)).to(self.dev),
                down_sc=torch.from_numpy(np.fromfile(ld / "down_t.scale", dtype=np.float32)).to(self.dev),
                d4_sc=torch.from_numpy(np.fromfile(ld / "down_t.i4_scale", dtype=np.float32)).to(self.dev),
            ))
            if keep_fill4_ram:
                self.fill4_ram.append(torch.from_numpy(np.fromfile(ld / "down_t.i4", dtype=np.uint8).reshape(self.N, self.H // 2)))
            else:
                self.fill4_ram.append(torch.from_numpy(np.memmap(ld / "down_t.i4", dtype=np.uint8, mode="r", shape=(self.N, self.H // 2))))

        # Allocate 4K-aligned CUDA pinned host staging buffers (verified ptr % 4096 == 0!)
        # 4 buffers allow overlapping read(layer i+1 up) with compute(layer i) and gate/down!
        self._pbuf_up = [torch.empty((self.N, self.H), dtype=torch.int8, pin_memory=True) for _ in range(2)]
        self._pbuf_gate = torch.empty((self.N, self.H), dtype=torch.int8, pin_memory=True)
        self._pbuf_down = torch.empty((self.N, self.H), dtype=torch.int8, pin_memory=True)
        self._pbuf_d4 = torch.empty((self.N, self.H // 2), dtype=torch.uint8, pin_memory=True)
        assert all(b.data_ptr() % 4096 == 0 for b in self._pbuf_up + [self._pbuf_gate, self._pbuf_down])
        self._direct_ok = (self.ffn_nbytes % 4096 == 0)

        # Optional hot FFN RAM cache (only pins if safe RAM headroom >= 3.5 GB remains!)
        self.ram_cache = {}  # (layer_idx, kind) -> pinned/cpu Tensor
        if ram_cache_gb > 0:
            avail = _avail_ram_gb()
            budget_gb = min(ram_cache_gb, max(0.0, avail - 3.5))
            mat_gb = self.ffn_nbytes / 1e9
            max_mats = int(budget_gb / mat_gb)
            loaded = 0
            # Cache up.i8 first (always 100% read), then gate.i8, then down_t.i8
            for kind in ("up", "gate", "down"):
                for i in range(self.L):
                    if loaded >= max_mats:
                        break
                    t = torch.empty((self.N, self.H), dtype=torch.int8)
                    fd = self.ffn_fds[i][kind]
                    _pread_into_ptr(fd, t.data_ptr(), self.ffn_nbytes, 0)
                    self.ram_cache[(i, kind)] = t
                    loaded += 1
            if loaded:
                print(f"  RAM cache: {loaded} FFN matrices ({loaded*mat_gb:.2f} GB, free RAM left ~{_avail_ram_gb():.1f} GB)", flush=True)

        # Reusable GPU workspace buffers (single layer at a time!)
        self._g_up = torch.empty((self.N, self.H), dtype=torch.int8, device=self.dev)
        self._g_rows = torch.empty((self.N, self.H), dtype=torch.int8, device=self.dev)
        self._g_d4 = torch.empty((self.N, self.H // 2), dtype=torch.uint8, device=self.dev)
        self._g_u_out = torch.empty((self.N,), dtype=torch.float32, device=self.dev)
        self._g_cand_out = torch.empty((self.N,), dtype=torch.float32, device=self.dev)
        # Preallocate split-K scratch buffers
        self._rps_down = 512
        self._rps_d4 = 512
        n_sk_max = (self.N + 511) // 512
        self._g_part_down = torch.empty((n_sk_max, self.H), dtype=torch.float32, device=self.dev)
        self._g_part_d4 = torch.empty((n_sk_max, self.H), dtype=torch.float32, device=self.dev)

        # Load calibrated D2MoE upfirst rank-64 routers
        self.routers = None
        if routers_path and Path(routers_path).exists():
            print(f"Loading D2MoE upfirst routers from {routers_path}...", flush=True)
            art = torch.load(routers_path, map_location="cpu", weights_only=False)
            self.routers = []
            for r in art["routers"]:
                self.routers.append(dict(
                    P=r["P"].to(self.dev, dtype=torch.float32),
                    Q=r["Q"].to(self.dev, dtype=torch.float32),
                    vg=r["vg"].to(self.dev, dtype=torch.float32),
                    m=r["m"].to(self.dev, dtype=torch.float32),
                    dn=r["dn"].to(self.dev, dtype=torch.float32),
                ))
            self.rank = int(art["rank"])
            self.budgets = art.get("budgets", {})
            print(f"  Loaded {len(self.routers)} routers (rank={self.rank}, active={self.active}, cascade={self.cascade}, fill=int4)", flush=True)
        else:
            print("  No routers loaded -> running dense INT8 streaming mode", flush=True)

        # Allocate KV cache on GPU VRAM
        self.k_cache = []
        self.v_cache = []
        for i in range(self.L):
            cap = self.sliding_window if self.layer_types[i] == "sliding_attention" else self.ctx_len
            self.k_cache.append(torch.empty((1, self.n_kv_heads, cap, self.head_dim), dtype=self.dtype, device=self.dev))
            self.v_cache.append(torch.empty((1, self.n_kv_heads, cap, self.head_dim), dtype=self.dtype, device=self.dev))

        vram_gb = torch.cuda.memory_allocated() / 1e9
        direct_str = "O_DIRECT" if (self._direct_ok and all(x["up_direct"] for x in self.ffn_fds)) else "buffered"
        print(f"D2MoE Streaming Engine READY in {time.time()-t0:.1f}s | VRAM={vram_gb:.2f} GB | ctx={self.ctx_len} | io={direct_str} | triton={HAS_TRITON}", flush=True)

    def _read_mat_to_buf(self, i: int, kind: str, dst: torch.Tensor) -> torch.Tensor:
        """Read FFN matrix into dst (or return cached CPU tensor directly)."""
        cached = self.ram_cache.get((i, kind))
        if cached is not None:
            return cached
        fd = self.ffn_fds[i][kind]
        _pread_into_ptr(fd, dst.data_ptr(), self.ffn_nbytes, 0)
        return dst

    def _submit_read(self, i: int, kind: str, dst: torch.Tensor):
        if (i, kind) in self.ram_cache:
            return None
        return self.io_pool.submit(self._read_mat_to_buf, i, kind, dst)

    def _embed(self, ids: torch.Tensor) -> torch.Tensor:
        idx = ids.cpu().numpy().reshape(-1)
        rows = self.emb_i8[idx].astype(np.float32) * self.emb_scale[idx, None]
        x = torch.from_numpy(rows).to(self.dev, dtype=self.dtype).reshape(*ids.shape, self.H)
        return rmsnorm_no_scale(x, self.rms_eps)

    def _attention(self, i: int, x: torch.Tensor, start_pos: int) -> torch.Tensor:
        nf = self.layers_nf[i]
        B, T, _ = x.shape
        q = int8_linear_gpu(x, *nf["q"]).view(B, T, self.n_q_heads, self.head_dim).transpose(1, 2)
        k = int8_linear_gpu(x, *nf["k"]).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = int8_linear_gpu(x, *nf["v"]).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q = rmsnorm_no_scale(q, self.rms_eps) * self.qk_scale
        k = rmsnorm_no_scale(k, self.rms_eps)

        th = self.rope_thetas[i]
        if th and th > 0:
            cos, sin = self._rope_cache[th]
            c = cos[start_pos: start_pos + T][None, None, :, :]
            s = sin[start_pos: start_pos + T][None, None, :, :]
            q, k = apply_rope(q, k, c, s)

        kc, vc = self.k_cache[i], self.v_cache[i]
        cap = kc.shape[2]
        is_sliding = self.layer_types[i] == "sliding_attention"
        if is_sliding:
            if T >= cap:
                kc[:, :, :, :] = k[:, :, -cap:, :]
                vc[:, :, :, :] = v[:, :, -cap:, :]
                k_all, v_all = kc, vc
            else:
                pos_idx = torch.arange(start_pos, start_pos + T, device=self.dev) % cap
                kc[:, :, pos_idx, :] = k
                vc[:, :, pos_idx, :] = v
                total = min(start_pos + T, cap)
                if start_pos + T <= cap:
                    k_all, v_all = kc[:, :, :total, :], vc[:, :, :total, :]
                else:
                    head_p = (start_pos + T) % cap
                    k_all = torch.cat((kc[:, :, head_p:, :], kc[:, :, :head_p, :]), dim=2)
                    v_all = torch.cat((vc[:, :, head_p:, :], vc[:, :, :head_p, :]), dim=2)
        else:
            kc[:, :, start_pos: start_pos + T, :] = k
            vc[:, :, start_pos: start_pos + T, :] = v
            k_all = kc[:, :, : start_pos + T, :]
            v_all = vc[:, :, : start_pos + T, :]

        if T == 1:
            out = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=False, enable_gqa=True)
        elif start_pos == 0 and not (is_sliding and T > cap):
            out = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=True, enable_gqa=True)
        else:
            kv_len = k_all.shape[2]
            q_pos = torch.arange(kv_len - T, kv_len, device=self.dev)[:, None]
            k_pos = torch.arange(0, kv_len, device=self.dev)[None, :]
            mask = (k_pos <= q_pos)
            if is_sliding:
                mask = mask & (q_pos - k_pos < cap)
            out = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=mask, enable_gqa=True)
        out = out.transpose(1, 2).reshape(B, T, -1).contiguous()
        out = out * torch.sigmoid(int8_linear_gpu(x, *nf["ag"]))
        return int8_linear_gpu(out, *nf["o"])

    def _ffn_stream_full(self, i: int, x: torch.Tensor, up_fut=None, up_buf_idx: int = 0):
        """Dense INT8 streaming FFN with O_DIRECT overlapped reads (prefill T>1 or active=1.0)."""
        fd = self.ffn_fds[i]
        # 1) up (already prefetched if up_fut passed!)
        if up_fut is not None:
            up_src = up_fut.result()
        else:
            up_src = self._read_mat_to_buf(i, "up", self._pbuf_up[up_buf_idx])
        gate_fut = self._submit_read(i, "gate", self._pbuf_gate)
        self._g_up.copy_(up_src, non_blocking=False)
        u = int8_linear_gpu(x, self._g_up, fd["up_sc"])

        # 2) gate
        gate_src = gate_fut.result() if gate_fut is not None else self.ram_cache[(i, "gate")]
        down_fut = self._submit_read(i, "down", self._pbuf_down)
        self._g_rows.copy_(gate_src, non_blocking=False)
        g = int8_linear_gpu(x, self._g_rows, fd["gate_sc"])
        a = F.silu(g.float()) * u.float()

        # 3) down_t
        down_src = down_fut.result() if down_fut is not None else self.ram_cache[(i, "down")]
        next_up_fut = self._submit_read(i + 1, "up", self._pbuf_up[1 - up_buf_idx]) if i + 1 < self.L else None
        self._g_rows.copy_(down_src, non_blocking=False)
        a_sc = a * fd["down_sc"]
        if x.numel() == self.H:
            out = (a_sc.reshape(1, self.N) @ self._g_rows.float()).reshape(*x.shape)
        else:
            out = torch.zeros_like(x, dtype=self.dtype)
            a2 = a_sc.reshape(-1, self.N)
            o2 = out.reshape(-1, self.H)
            chunk = 4096
            for r0 in range(0, self.N, chunk):
                r1 = min(self.N, r0 + chunk)
                o2.addmm_(a2[:, r0:r1].to(self.dtype), self._g_rows[r0:r1].to(self.dtype))
        return out.to(x.dtype), next_up_fut

    def _ffn_upfirst_decode(self, i: int, x: torch.Tensor, up_fut=None, up_buf_idx: int = 0):
        """Fast overlapped D2MoE upfirst-50-int4 decode (O_DIRECT + Triton INT8 + zero-gather INT4 fill)."""
        fd = self.ffn_fds[i]
        rt = self.routers[i]
        xf = x.reshape(-1).float().contiguous()

        # 1) up.i8 (already prefetched!) -> start gate.i8 O_DIRECT read immediately in parallel
        up_src = up_fut.result() if up_fut is not None else self._read_mat_to_buf(i, "up", self._pbuf_up[up_buf_idx])
        gate_fut = self._submit_read(i, "gate", self._pbuf_gate)
        self._g_up.copy_(up_src, non_blocking=False)

        if HAS_TRITON:
            _dense_int8_matvec_kernel[(self.N,)](
                self._g_up, fd["up_sc"], xf, self._g_u_out,
                self.H, self.N, self._g_up.stride(0), BLOCK_K=1024,
            )
            u = self._g_u_out
        else:
            u = (self._g_up.float() @ xf) * fd["up_sc"]

        # 2) Rank-64 sketch router on GPU -> 3-point Gauss-Hermite quadrature score
        g_hat = rt["Q"] @ (rt["P"] @ xf)
        sd = rt["vg"].clamp_min(1e-12).sqrt()
        m1 = torch.zeros_like(u)
        m2 = torch.zeros_like(u)
        for node, wt in _QUAD:
            sg = F.silu(g_hat + sd * node)
            m1 += wt * sg
            m2 += wt * sg * sg
        ahat = m1 * u
        m = rt["m"]
        dn = rt["dn"]
        score = ((m2 - m1 * m1).clamp_min(0.0) * u * u + self.beta * (ahat - m).pow(2)) * dn * dn

        n_act = max(1, min(self.N, round(self.active * self.N)))
        n_cand = max(n_act, min(self.N, round((self.active + self.cascade) * self.N)))
        cand_idx = score.topk(n_cand).indices.sort().values

        # 3) gate.i8 ready -> kick off down_t.i8 O_DIRECT read immediately in parallel
        gate_src = gate_fut.result() if gate_fut is not None else self.ram_cache[(i, "gate")]
        down_fut = self._submit_read(i, "down", self._pbuf_down)
        self._g_rows.copy_(gate_src, non_blocking=False)

        if HAS_TRITON:
            cand_i32 = cand_idx.to(torch.int32)
            _indexed_dot_int8_kernel[(n_cand,)](
                self._g_rows, fd["gate_sc"], cand_i32, xf, self._g_cand_out,
                self.H, n_cand, self._g_rows.stride(0), BLOCK_K=1024,
            )
            g_exact = self._g_cand_out[:n_cand]
        else:
            g_exact = (self._g_rows[cand_idx].float() @ xf) * fd["gate_sc"][cand_idx]
        a_cand = F.silu(g_exact) * u[cand_idx]

        # 4) Re-score candidates with exact activation -> pick top active!
        e_cand = (a_cand - m[cand_idx]).pow(2) * dn[cand_idx].pow(2)
        top_local = e_cand.topk(n_act).indices
        act_idx = cand_idx[top_local]
        act_order = act_idx.argsort()
        act_idx = act_idx[act_order]
        a_act = a_cand[top_local[act_order]]

        # 5) down_t.i8 ready -> kick off NEXT layer's up.i8 O_DIRECT read immediately in parallel!
        down_src = down_fut.result() if down_fut is not None else self.ram_cache[(i, "down")]
        next_up_fut = self._submit_read(i + 1, "up", self._pbuf_up[1 - up_buf_idx]) if i + 1 < self.L else None
        self._g_rows.copy_(down_src, non_blocking=False)

        # Overlap INT4 fill H2D copy on copy_stream while GPU runs sparse down INT8 kernel!
        n_skip = self.N - n_act
        if n_skip > 0:
            self._pbuf_d4.copy_(self.fill4_ram[i], non_blocking=False)
            with torch.cuda.stream(self.copy_stream):
                self._g_d4.copy_(self._pbuf_d4, non_blocking=True)

        if HAS_TRITON:
            RPS = self._rps_down
            n_sk = (n_act + RPS - 1) // RPS
            BP = 128
            act_i32 = act_idx.to(torch.int32)
            _sparse_down_int8_split_k_kernel[((self.H + BP - 1) // BP, n_sk)](
                self._g_rows, fd["down_sc"], act_i32, a_act, self._g_part_down,
                self.H, n_act, self._g_rows.stride(0), self._g_part_down.stride(0),
                ROWS_PER_PROG=RPS, BLOCK_H=BP,
            )
            out = self._g_part_down[:n_sk].sum(0)
        else:
            out = (a_act * fd["down_sc"][act_idx]) @ self._g_rows[act_idx].float()

        # 6) Skipped neurons via RAM-resident packed INT4 fill (already DMA'd on copy_stream!)
        if n_skip > 0:
            torch.cuda.current_stream(self.dev).wait_stream(self.copy_stream)
            keep_mask = torch.zeros(self.N, dtype=torch.bool, device=self.dev)
            keep_mask[act_idx] = True
            skip_idx = (~keep_mask).nonzero(as_tuple=False).squeeze(1)
            vec_skip = ahat[skip_idx]
            if HAS_TRITON:
                RPS2, BP = self._rps_d4, 128
                n_sk2 = (n_skip + RPS2 - 1) // RPS2
                skip_i32 = skip_idx.to(torch.int32)
                _int4_fill_split_k_kernel[((self.H // 2 + BP - 1) // BP, n_sk2)](
                    self._g_d4, fd["d4_sc"], skip_i32, vec_skip, self._g_part_d4,
                    self.H // 2, n_skip, self._g_d4.stride(0), self._g_part_d4.stride(0),
                    ROWS_PER_PROG=RPS2, BLOCK_P=BP,
                )
                out = out + self._g_part_d4[:n_sk2].sum(0)
            else:
                b = self._g_d4[skip_idx].to(torch.int32)
                w0 = ((b & 15) - 8).float()
                w1 = (((b >> 4) & 15) - 8).float()
                w = torch.stack((w0, w1), dim=-1).reshape(n_skip, self.H)
                out = out + (vec_skip * fd["d4_sc"][skip_idx]) @ w

        return out.to(x.dtype).reshape(*x.shape), next_up_fut

    @torch.no_grad()
    def forward_step(self, input_ids: torch.Tensor, start_pos: int) -> torch.Tensor:
        x = self._embed(input_ids)
        is_decode = (input_ids.shape[1] == 1)
        # Kick off layer 0 up.i8 prefetch immediately while embedding/attention(0) runs!
        up_buf_idx = 0
        up_fut = self._submit_read(0, "up", self._pbuf_up[up_buf_idx])
        for i in range(self.L):
            nf = self.layers_nf[i]
            res = x
            h = centered_rmsnorm(x, nf["in_norm"], self.rms_eps)
            h = self._attention(i, h, start_pos)
            h = centered_rmsnorm(h, nf["pa_norm"], self.post_eps)
            x = res + h

            res = x
            h = centered_rmsnorm(x, nf["pf_norm"], self.rms_eps)
            if is_decode and self.routers is not None and self.active < 1.0:
                h, up_fut = self._ffn_upfirst_decode(i, h, up_fut=up_fut, up_buf_idx=up_buf_idx)
            else:
                h, up_fut = self._ffn_stream_full(i, h, up_fut=up_fut, up_buf_idx=up_buf_idx)
            up_buf_idx = 1 - up_buf_idx
            h = centered_rmsnorm(h, nf["pof_norm"], self.post_eps)
            x = res + h

        h_last = centered_rmsnorm(x[:, -1:, :], self.final_norm, self.rms_eps)
        logits = int8_linear_gpu(h_last, self.lm_head_i8, self.lm_head_sc).float()
        logits = self.softcap * torch.tanh(logits * self.output_mult / self.softcap)
        return logits[0, 0]

    @torch.no_grad()
    def generate_stream(self, messages, max_new_tokens=512, temperature=0.6, top_p=0.95, reasoning_effort="low"):
        kw = dict(add_generation_prompt=True, tokenize=False)
        try:
            prompt_txt = self.tok.apply_chat_template(messages, reasoning_effort=reasoning_effort, **kw)
        except TypeError:
            prompt_txt = self.tok.apply_chat_template(messages, **kw)
        ids = self.tok(prompt_txt, add_special_tokens=False, return_tensors="pt").input_ids
        if ids.shape[1] > self.ctx_len - 16:
            ids = ids[:, -(self.ctx_len - 16):]
        seq_len = ids.shape[1]
        eos_ids = {200001, 200008}
        if self.tok.eos_token_id is not None:
            eos_ids.add(int(self.tok.eos_token_id))

        t_req = time.perf_counter()
        print(f"[req] prompt_tok={seq_len} max_new={max_new_tokens} temp={temperature} effort={reasoning_effort}", flush=True)

        with self.lock:
            yield "status", f"prefill ({seq_len} tok)..."
            logits = self.forward_step(ids, 0)
            t_pf = time.perf_counter()
            print(f"[prefill] {seq_len} tok in {t_pf - t_req:.2f}s", flush=True)
            pos = seq_len
            mode = "header"  # header -> self | commentary | user
            buf = ""
            n_gen = 0
            t_gen0 = time.perf_counter()
            for _ in range(max_new_tokens):
                if pos >= self.ctx_len:
                    break
                if temperature and temperature > 0:
                    probs = F.softmax(logits / temperature, dim=-1)
                    if 0 < top_p < 1.0:
                        sp, si = probs.sort(descending=True)
                        cs = sp.cumsum(-1)
                        sp[cs - sp > top_p] = 0.0
                        sp /= sp.sum()
                        nxt = int(si[torch.multinomial(sp, 1)].item())
                    else:
                        nxt = int(torch.multinomial(probs, 1).item())
                else:
                    nxt = int(logits.argmax().item())
                if nxt in eos_ids:
                    print(f"[stop] EOS id={nxt} after {n_gen} tok", flush=True)
                    break
                n_gen += 1
                piece = self.tok.decode([nxt], skip_special_tokens=False)
                buf += piece

                # Parse Muse-Glimmer channel headers immediately without swallowing tokens!
                done_eom = False
                while True:
                    if mode == "header":
                        matched = False
                        for tag, new_mode in (
                            ("to=user<|message|>", "user"),
                            ("to=commentary<|message|>", "user"),
                            ("to=self<|message|>", "self"),
                            ("to=user:", "user"),
                            ("to=commentary:", "user"),
                            ("to=self:", "self"),
                        ):
                            if tag in buf:
                                buf = buf.split(tag, 1)[1]
                                if tag.endswith(":"):
                                    buf = buf.lstrip(" ")
                                mode = new_mode
                                matched = True
                                break
                        if matched:
                            continue
                        # Handle malformed short self headers like `to=self30<|eom|>`
                        if "<|eom|>" in buf and "to=self" in buf:
                            buf = buf.split("<|eom|>", 1)[1]
                            continue
                        # Strip `<|start|>assistant` prefix if emitted mid-turn
                        if "<|start|>assistant" in buf:
                            buf = buf.split("<|start|>assistant", 1)[1]
                            continue
                        # Wait only briefly while header prefix is building
                        if len(buf) > 40 and "<|" not in buf and "to=" not in buf:
                            yield "content", buf
                            buf = ""
                            mode = "user"
                        break
                    elif mode == "self":
                        if "<|eom|>" in buf:
                            txt, rest = buf.split("<|eom|>", 1)
                            if txt:
                                yield "reasoning", txt
                            buf = rest
                            mode = "header"
                            continue
                        # Flush immediately unless tail could be start of `<|eom|>`
                        lt = buf.rfind("<")
                        if lt == -1:
                            if buf:
                                yield "reasoning", buf
                                buf = ""
                        elif lt > 0:
                            yield "reasoning", buf[:lt]
                            buf = buf[lt:]
                        break
                    elif mode == "user":
                        if "<|eot|>" in buf or "<|end_of_text|>" in buf or "<|eom|>" in buf:
                            txt = buf.split("<|eot|>", 1)[0].split("<|end_of_text|>", 1)[0].split("<|eom|>", 1)[0]
                            if txt:
                                yield "content", txt
                            buf = ""
                            done_eom = True
                            break
                        lt = buf.rfind("<")
                        if lt == -1:
                            if buf:
                                yield "content", buf
                                buf = ""
                        elif lt > 0:
                            yield "content", buf[:lt]
                            buf = buf[lt:]
                        break
                if done_eom:
                    print(f"[stop] EOM/EOT after {n_gen} tok", flush=True)
                    break

                if n_gen <= 5 or n_gen % 10 == 0:
                    dt_g = time.perf_counter() - t_gen0
                    print(f"[gen] tok={n_gen} id={nxt} {piece!r} ({dt_g/n_gen:.2f}s/tok)", flush=True)

                if n_gen >= max_new_tokens:
                    break
                if self.nvme_temp_limit > 0:
                    temp_c = _max_nvme_temp_c()
                    if temp_c > self.nvme_temp_limit:
                        print(f"[thermal] NVMe {temp_c:.1f}C > {self.nvme_temp_limit:.1f}C -> cooling 5s", flush=True)
                        yield "status", f"cooling NVMe ({temp_c:.0f}C)..."
                        time.sleep(5.0)
                logits = self.forward_step(torch.tensor([[nxt]], dtype=torch.long), pos)
                pos += 1

            if buf:
                clean = buf.replace("<|eot|>", "").replace("<|end_of_text|>", "").replace("<|eom|>", "")
                if clean:
                    yield ("reasoning" if mode == "self" else "content"), clean
            dt_tot = time.perf_counter() - t_req
            dt_gen = time.perf_counter() - t_gen0
            tps = n_gen / max(dt_gen, 1e-3)
            print(f"[done] {n_gen} tok | {tps:.2f} tok/s ({dt_gen/max(n_gen,1):.2f}s/tok) | total {dt_tot:.1f}s", flush=True)


def serve(engine: D2MoEStreamingEngine, host: str = "127.0.0.1", port: int = 8080,
          model_id: str = "muse-glimmer-1.5-30b-uncensored-d2moe"):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _json(self, code, obj):
            data = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/health":
                self._json(200, {"status": "ok", "model": model_id, "ctx": engine.ctx_len, "active": engine.active})
            elif self.path.startswith("/v1/models"):
                self._json(200, {"object": "list", "data": [{"id": model_id, "object": "model"}]})
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self):
            if not self.path.startswith("/v1/chat/completions"):
                return self._json(404, {"error": "not found"})
            ln = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(ln) or b"{}")
            msgs = req.get("messages", [])
            max_new = int(req.get("max_tokens", 512))
            temp = float(req.get("temperature", 0.6))
            top_p = float(req.get("top_p", 0.95))
            stream = bool(req.get("stream", False))
            effort = req.get("reasoning_effort", "low")

            if not stream:
                try:
                    rc, txt = [], []
                    for kind, piece in engine.generate_stream(msgs, max_new, temp, top_p, effort):
                        if kind == "reasoning":
                            rc.append(piece)
                        elif kind == "content":
                            txt.append(piece)
                    self._json(200, {
                        "id": "d2moe-1", "object": "chat.completion", "model": model_id,
                        "choices": [{"index": 0, "finish_reason": "stop", "message": {
                            "role": "assistant", "content": "".join(txt), "reasoning_content": "".join(rc),
                        }}],
                    })
                except Exception as e:
                    traceback.print_exc()
                    self._json(500, {"error": {"message": str(e)}})
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            try:
                for kind, piece in engine.generate_stream(msgs, max_new, temp, top_p, effort):
                    if kind == "status":
                        self.wfile.write(f": {piece}\n\n".encode("utf-8"))
                        self.wfile.flush()
                        continue
                    key = "reasoning_content" if kind == "reasoning" else "content"
                    chunk = {"id": "d2moe-1", "object": "chat.completion.chunk", "model": model_id,
                             "choices": [{"index": 0, "delta": {key: piece}, "finish_reason": None}]}
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                print("[warn] client disconnected", flush=True)
            except Exception as e:
                traceback.print_exc()
                err_chunk = {"error": {"message": str(e)}}
                try:
                    self.wfile.write(f"data: {json.dumps(err_chunk)}\n\n".encode("utf-8"))
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except Exception:
                    pass

    srv = ThreadingHTTPServer((host, port), Handler)
    print(f"Serving {model_id} at http://{host}:{port} (ctx={engine.ctx_len}, active={engine.active})", flush=True)
    srv.serve_forever()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pack_dir")
    ap.add_argument("--routers", default=None)
    ap.add_argument("--active", type=float, default=0.50)
    ap.add_argument("--cascade", type=float, default=0.25)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--ctx", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--ram-cache-gb", type=float, default=3.0)
    ap.add_argument("--nvme-temp-limit", type=float, default=78.0)
    ap.add_argument("--no-fill4-ram", action="store_true")
    args = ap.parse_args()

    routers = args.routers or str(Path(args.pack_dir) / "routers_r64.pt")
    engine = D2MoEStreamingEngine(
        args.pack_dir, routers_path=routers, active=args.active, cascade=args.cascade,
        beta=args.beta, ctx_len=args.ctx, keep_fill4_ram=not args.no_fill4_ram,
        ram_cache_gb=args.ram_cache_gb, nvme_temp_limit=args.nvme_temp_limit,
    )
    serve(engine, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
