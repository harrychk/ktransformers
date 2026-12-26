#!/usr/bin/env python3
"""Convert DeepSeek-V4.1-Flash routed experts to kt-kernel CPU weights.

Companion of ``convert_cpu_weights_ds4.py`` for the V4.1 checkpoint layout, with
three deliberate differences:

1. **DSpark draft experts are converted too.**  They live under
   ``mtp.{stage}.ffn.experts.{e}.w{1,3,2}`` (3 stages x 128 experts, same
   MXFP4 2304x5120 geometry) and are written as
   ``mtp.{stage}.ffn_{gate,up,down}_exps.{e}.numa.{u}.{weight,scale}`` so that
   SGLang's ``layer_key="mtp.{stage}"`` path finds them
   (``python/utils/amx.py`` -> ``AMXMoEWrapper(layer_key=...)``).
2. **Only routed MoE weights are written.**  Attention / norms / embeddings /
   shared experts / ``mtp`` non-expert tensors / ``vision.*`` / ``aligner.*`` /
   ``image_*`` / ``layers.{1,14}.engram.*`` are never read or copied: the output
   dir holds nothing but ``ffn_{gate,up,down}_exps`` shards (plus a tiny
   ``CONVERSION_INFO.json`` / index for bookkeeping).
3. **Both AMXINT4 and AMXINT8 in one pass**, per prediction geometry, with the
   INT4 TP/padding rules spelled out (see below).

Checkpoint facts used here (``/home/jhyt/Documents/models/DeepSeek-V4.1-Flash-1017``):

  ``config.json`` text_config: hidden_size=5120, moe_intermediate_size=2304,
  n_routed_experts=384, num_experts_per_tok=6, num_hidden_layers=40,
  num_nextn_predict_layers=3, dspark_num_experts_per_tok=3.
  ``quantization_config.expert_dtype = "fp4"``: routed-expert ``w1/w3/w2`` are
  MXFP4 ``I8`` nibbles ``[N, K/2]`` + ``F8_E8M0`` group-32 scales
  ``[N, K/32]``; every other tensor is FP8-block / BF16 and is copied as-is.

Geometry (per TP part, ``moe-tp.hpp`` divides ``intermediate_size`` by
``subpool_count``):

    gate/up : N = inter/tp, K = hidden
    down    : N = hidden,   K = inter/tp

  AMXINT4 needs ``N % 32 == 0`` and ``K % 64 == 0``   (``K_STEP = 64``); the
  packed B tile pitch is still padded to ``B_K_STEP = 128`` so a K that is not
  a multiple of 128 (the 576 tail here) keeps its last 64-wide half tile as
  zero padding that the kernels skip (no extra compute, +11% B storage on down)
  AMXINT8 needs ``N % 32 == 0`` and ``K % 64 == 0``   (``K_STEP = 64``)

With ``inter=2304, hidden=5120`` and ``--threadpool-count 4`` the AMXINT4 down
projection gets ``K = 576``; the tail support makes that legal at tp=4 (the
default ``--int4-tp auto`` now keeps tp=4).  Two explicit overrides remain:

  * ``--int4-tp N`` -> force a TP count (geometry must still be valid);
  * ``--int4-pad auto`` -> zero-pad inter up to ``tp * 128`` when the per-part K
    is not even 64-aligned (gate/up rows + down columns), so an artifact can be
    produced for TP counts that K-tail support cannot cover.  Such an artifact
    must be loaded with ``moe_intermediate_size=<padded>``, which the stock
    SGLang KT path does not expose, so it is probe-only.  It is a no-op for the
    2304/tp=4 geometry (576 is 64-aligned).

Usage
-----
    source tests_tools/env.sh        # kt07 env + built kt_kernel_ext
    cd ktransformers-origin/kt-kernel

    # plan only: targets, geometry, size estimate, disk check
    $KT_PYTHON scripts/convert_cpu_weights_ds41.py \
        --input-path /home/jhyt/Documents/models/DeepSeek-V4.1-Flash-1017 \
        --output /backup_huolan1/models/DeepSeek-V4.1-Flash-1017-KT \
        --dry-run

    # full run, both methods, 4 NUMA pools for INT8, INT4 auto-tp=2
    # (output holds only routed-expert shards)
    $KT_PYTHON scripts/convert_cpu_weights_ds41.py \
        --input-path /home/jhyt/Documents/models/DeepSeek-V4.1-Flash-1017 \
        --output /backup_huolan1/models/DeepSeek-V4.1-Flash-1017-KT \
        --methods AMXINT4,AMXINT8 --threadpool-count 4 --cpuinfer-threads 64

    # DSpark-only, first 4 experts, INT4 probe with padded tp=4 (smoke test)
    $KT_PYTHON scripts/convert_cpu_weights_ds41.py ... --targets dspark \
        --stages 0 --max-experts 4 --int4-pad auto

Sizes (main 40x384 + DSpark 3x128 routed experts, nothing else):
    AMXINT4 ~270 GiB   (270.53 GiB at tp=4; the down projection's 576-wide K is
                        stored at the 128 pitch -> 640, i.e. +11% for that part)
    AMXINT8 ~520 GiB
Runtime (64 threads, GPU fp4 dequant): roughly 2-4 h per method on this host.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import shutil
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def _kt_moe_wrapper():
    """Lazy import so --dry-run works without a built kt_kernel_ext."""
    from kt_kernel import KTMoEWrapper
    return KTMoEWrapper

# ---------------------------------------------------------------------------
# constants
# ---------------------------------------------------------------------------

E2M1_VALUES = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)

METHODS = {"AMXINT4": "INT4", "AMXINT8": "INT8"}
PROJ_FILE = {"gate": "w1", "up": "w3", "down": "w2"}
PROJ_TENSOR = {"w1": "gate", "w3": "up", "w2": "down"}

MAIN_KEY_RE = re.compile(
    r"^layers\.(?P<layer>\d+)\.ffn\.experts\.(?P<e>\d+)\.(?P<proj>w1|w3|w2)\.(?P<kind>weight|scale)$")
MTP_KEY_RE = re.compile(
    r"^mtp\.(?P<stage>\d+)\.ffn\.experts\.(?P<e>\d+)\.(?P<proj>w1|w3|w2)\.(?P<kind>weight|scale)$")
KT_FILE_RE = re.compile(r"^(?P<proj>gate|up|down)_(?P<e>\d+)_(?P<qbytes>\d+)Byte_quant_\.kt$")
KT_SCALE_RE = re.compile(r"^(?P<proj>gate|up|down)_(?P<e>\d+)_(?P<sbytes>\d+)Byte_scale_\.kt$")

GIB = 1024 ** 3


def _free_space(path: str) -> int:
    """Free bytes on the filesystem that will hold ``path`` (it may not exist yet)."""
    probe = os.path.abspath(path)
    while not os.path.exists(probe):
        parent = os.path.dirname(probe)
        if parent == probe:
            break
        probe = parent
    return shutil.disk_usage(probe).free


def log(msg: str) -> None:
    print(msg, flush=True)


_PIN_PATCHED = False


def _patch_kt_pin_memory() -> None:
    """Make kt-kernel's AMXMoEWrapper usable on a CUDA-less conversion host.

    ``BaseMoEWrapper.__init__`` creates the expert mask with
    ``torch.zeros(..., pin_memory=True)`` unconditionally, which raises before any
    weight is touched when no GPU is visible.  Pinning is a no-op on such a host,
    so drop the flag for this process only; with CUDA present nothing changes.
    """
    global _PIN_PATCHED
    if _PIN_PATCHED or torch.cuda.is_available():
        return
    _PIN_PATCHED = True
    original = torch.zeros

    def zeros_no_pin(*args, **kwargs):
        if kwargs.get("pin_memory"):
            kwargs["pin_memory"] = False
        return original(*args, **kwargs)

    torch.zeros = zeros_no_pin
    log("NOTE: CUDA not available; kt-kernel's pinned expert mask disabled "
        "(weights are still quantized on the CPU exactly the same way)")


# ---------------------------------------------------------------------------
# targets
# ---------------------------------------------------------------------------

@dataclass
class Target:
    kind: str                 # "main" | "dspark"
    idx: int                  # layer index or draft stage
    ns: str                   # merged-safetensors namespace: blk.6 / mtp.0
    num_experts: int
    topk: int
    hidden: int
    inter: int                # config moe_intermediate_size (unpadded)
    experts: List[int] = field(default_factory=list)

    @property
    def scratch_idx(self) -> int:
        # main layers 0..39, DSpark stages 1000+ so the tmp .kt tree never collides
        return self.idx if self.kind == "main" else 1000 + self.idx

    @property
    def label(self) -> str:
        return f"{self.ns} ({self.num_experts} experts, topk={self.topk})"

    def expert_key(self, e: int, proj: str) -> str:
        base = ("layers" if self.kind == "main" else "mtp") + f".{self.idx}.ffn.experts.{e}"
        return f"{base}.{PROJ_FILE[proj]}"

    def out_prefix(self) -> str:
        return self.ns


def load_config(input_path: str) -> dict:
    with open(os.path.join(input_path, "config.json"), "r", encoding="utf-8") as f:
        return json.load(f)


def text_config(cfg: dict) -> dict:
    return cfg.get("text_config", cfg)


def detect_input_type(cfg: dict, override: Optional[str]) -> str:
    if override and override != "auto":
        return override
    q = cfg.get("quantization_config") or {}
    expert_dtype = q.get("expert_dtype") or text_config(cfg).get("expert_dtype")
    if expert_dtype == "fp4":
        return "fp4"
    if q.get("quant_method") == "fp8":
        return "fp8"
    return "bf16"


def load_weight_map(input_path: str) -> Tuple[Dict[str, str], Optional[dict]]:
    idx_path = os.path.join(input_path, "model.safetensors.index.json")
    if os.path.exists(idx_path):
        with open(idx_path, "r", encoding="utf-8") as f:
            idx = json.load(f)
        return dict(idx["weight_map"]), idx
    # fallback: build from shard headers (no tensor data is paged in)
    wm: Dict[str, str] = {}
    for name in sorted(os.listdir(input_path)):
        if not name.endswith(".safetensors"):
            continue
        with safe_open(os.path.join(input_path, name), framework="pt") as f:
            for key in f.keys():
                wm[key] = name
    return wm, None


def discover_targets(wm: Dict[str, str], cfg: dict, args) -> List[Target]:
    tc = text_config(cfg)
    hidden = int(tc["hidden_size"])
    inter = int(tc.get("moe_intermediate_size", tc.get("intermediate_size")))
    main_topk = int(tc.get("num_experts_per_tok", 2))
    dspark_topk = int(tc.get("dspark_num_experts_per_tok", main_topk))

    main_experts: Dict[int, set] = defaultdict(set)
    mtp_experts: Dict[int, set] = defaultdict(set)
    for key in wm:
        m = MAIN_KEY_RE.match(key)
        if m and m["kind"] == "weight" and m["proj"] == "w1":
            main_experts[int(m["layer"])].add(int(m["e"]))
            continue
        m = MTP_KEY_RE.match(key)
        if m and m["kind"] == "weight" and m["proj"] == "w1":
            mtp_experts[int(m["stage"])].add(int(m["e"]))

    def keep_main(i: int) -> bool:
        return args.layers is None or i in args.layers

    def keep_stage(i: int) -> bool:
        return args.stages is None or i in args.stages

    targets: List[Target] = []
    if args.targets in ("all", "main"):
        for layer in sorted(main_experts):
            if not keep_main(layer):
                continue
            experts = sorted(main_experts[layer])
            targets.append(Target("main", layer, f"blk.{layer}", len(experts), main_topk,
                                  hidden, inter, experts))
    if args.targets in ("all", "dspark"):
        for stage in sorted(mtp_experts):
            if not keep_stage(stage):
                continue
            experts = sorted(mtp_experts[stage])
            targets.append(Target("dspark", stage, f"mtp.{stage}", len(experts), dspark_topk,
                                  hidden, inter, experts))

    n_expected = int(tc.get("num_nextn_predict_layers", 0) or 0)
    found = len(mtp_experts)
    if args.targets in ("all", "dspark") and n_expected and found != n_expected:
        log(f"WARNING: config num_nextn_predict_layers={n_expected} but "
            f"{found} mtp expert stages were found in the index")

    # integrity: every expert must expose all six w1/w3/w2 x weight/scale tensors
    missing: List[str] = []
    for t in targets:
        for proj in ("w1", "w3", "w2"):
            for kind in ("weight", "scale"):
                for e in t.experts:
                    key = f"{t.expert_key(e, PROJ_TENSOR[proj])}.{kind}"
                    if key not in wm:
                        missing.append(key)
    if missing:
        preview = "\n  ".join(missing[:10])
        raise KeyError(f"{len(missing)} expert tensors missing, e.g.:\n  {preview}")

    # contiguity: the .kt layer directory stores expert ids 0..E-1
    for t in targets:
        if t.experts != list(range(len(t.experts))):
            raise ValueError(f"{t.ns}: expert ids are not contiguous from 0: {t.experts[:8]}...")

    if args.max_experts:
        for t in targets:
            t.experts = t.experts[: args.max_experts]
            t.num_experts = len(t.experts)
            t.topk = min(t.topk, t.num_experts)
    return targets


# ---------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------

def geometry(method: str, tp: int, inter: int, hidden: int) -> Dict[str, Tuple[int, int]]:
    """(N, K) of gate/up/down for one TP part, after layout checks."""
    if inter % tp:
        raise ValueError(f"intermediate_size={inter} is not divisible by tp={tp}")
    i = inter // tp
    dims = {"gate": (i, hidden), "up": (i, hidden), "down": (hidden, i)}
    for name, (n, k) in dims.items():
        if n % 32:
            raise ValueError(f"{method} tp={tp} {name}: N={n} is not a multiple of N_STEP=32")
        # K_STEP is 64 for both methods.  AMXINT4 stores the packed tiles at a
        # B_K_STEP=128 pitch and treats the last 64-wide half tile as zero
        # padding, so K only has to be 64-aligned (int4_k_tail).
        step = 64
        if k % step:
            raise ValueError(
                f"{method} tp={tp} {name}: K={k} is not a multiple of K_STEP={step}")
    return dims


def pick_int4_tp(requested: int, inter: int, hidden: int) -> int:
    """Largest tp <= requested that divides *requested* and satisfies the INT4 layout.

    4 -> 2 -> 1 keeps the NUMA pool count a clean divisor of the machine layout
    (3 pools on a 4-node box is legal but never what you want here).
    """
    candidates = [t for t in (requested, requested // 2, requested // 4,
                              requested // 8, 1) if t >= 1 and requested % t == 0]
    for tp in dict.fromkeys(candidates):
        if inter % tp:
            continue
        try:
            geometry("AMXINT4", tp, inter, hidden)
            return tp
        except ValueError:
            continue
    raise ValueError("no valid AMXINT4 TP count for this model geometry")


def pad_inter_for(method: str, tp: int, inter: int, hidden: int) -> int:
    step = 128 if method == "AMXINT4" else 32
    need = tp * step
    padded = (inter + need - 1) // need * need
    geometry(method, tp, padded, hidden)  # raises if hidden itself is incompatible
    return padded


def expected_sizes(method: str, dims: Dict[str, Tuple[int, int]], n_experts: int) -> int:
    total = 0
    for n, k in dims.values():
        if method == "AMXINT4":
            # Packed B tiles are laid out at a B_K_STEP=128 K pitch; a 64-aligned
            # K (the per-NUMA 576 tail) is zero-padded up to that pitch.
            payload = n * ((k + 127) // 128) * 128 // 2
        else:
            payload = n * k
        total += (payload + 4 * n) * n_experts
    return total


# ---------------------------------------------------------------------------
# converter
# ---------------------------------------------------------------------------

class Converter:
    def __init__(self, args):
        self.args = args
        self.input_path = os.path.abspath(args.input_path)
        self.output_root = os.path.abspath(args.output)
        self.cfg = load_config(self.input_path)
        self.tc = text_config(self.cfg)
        self.hidden = int(self.tc["hidden_size"])
        self.inter = int(self.tc.get("moe_intermediate_size", self.tc.get("intermediate_size")))
        self.input_type = detect_input_type(self.cfg, args.input_type)
        self.fp4_group = int(self.args.fp4_group_size)
        qcfg = self.cfg.get("quantization_config") or {}
        wb = qcfg.get("weight_block_size") or [32, 32]
        self.fp8_block = (int(wb[0]), int(wb[1]))

        self._handles: Dict[str, object] = {}
        self._phys_map: Dict[int, torch.Tensor] = {}
        self.wm, self.src_index = load_weight_map(self.input_path)
        self.targets = discover_targets(self.wm, self.cfg, args)
        self.refine_target_shapes()
        self._method_dirs: Dict[str, str] = {}
        self._weight_map: Dict[str, Dict[str, str]] = {}
        self._total_bytes: Dict[str, int] = {}
        self._plans: Dict[str, dict] = {}
        self.scratch = args.scratch or os.path.join("/dev/shm", f"kt_convert_v41_{os.getpid()}")

    # -- io ----------------------------------------------------------------
    def load_tensor(self, key: str) -> torch.Tensor:
        shard = self.wm[key]
        handle = self._handles.get(shard)
        if handle is None:
            handle = safe_open(os.path.join(self.input_path, shard), framework="pt")
            self._handles[shard] = handle
        return handle.get_tensor(key)

    def physical_map(self, n: int) -> torch.Tensor:
        if n not in self._phys_map:
            self._phys_map[n] = torch.arange(n, dtype=torch.int64)
        return self._phys_map[n]

    def shape_of(self, key: str) -> Tuple[int, ...]:
        shard = self.wm[key]
        handle = self._handles.get(shard)
        if handle is None:
            handle = safe_open(os.path.join(self.input_path, shard), framework="pt")
            self._handles[shard] = handle
        return tuple(int(x) for x in handle.get_slice(key).get_shape())

    def refine_target_shapes(self) -> None:
        """Read (N, K) from the tensor headers; the converter never trusts config alone."""
        for t in self.targets:
            base = ("layers" if t.kind == "main" else "mtp") + \
                   f".{t.idx}.ffn.experts.{t.experts[0]}"
            w1 = self.shape_of(f"{base}.w1.weight")
            w2 = self.shape_of(f"{base}.w2.weight")
            if self.input_type == "fp4":
                inter, hidden = w1[0], w1[1] * 2
                if w2 != (hidden, inter // 2):
                    raise ValueError(f"{t.ns}: w2 shape {w2} does not match fp4 w1 {w1}")
            else:
                inter, hidden = w1[0], w1[1]
                if w2 != (hidden, inter):
                    raise ValueError(f"{t.ns}: w2 shape {w2} does not match w1 {w1}")
            t.inter, t.hidden = int(inter), int(hidden)
            if t.topk > t.num_experts:
                t.topk = t.num_experts
        shapes = {(t.inter, t.hidden) for t in self.targets}
        if len(shapes) > 1:
            raise NotImplementedError(f"targets use mixed (inter, hidden) geometries: {shapes}")
        if shapes:
            (self.inter, self.hidden) = next(iter(shapes))
            log(f"geometry from tensors: inter={self.inter} hidden={self.hidden}")

    # -- fp4/fp8/bf16 experts ---------------------------------------------
    def _ue8m0_to_bf16(self, scale: torch.Tensor) -> torch.Tensor:
        if scale.dtype != torch.uint8:
            scale = scale.view(torch.uint8)
        return (scale.to(torch.int32) << 7).to(torch.int16).view(torch.bfloat16)

    def _fp4_chunk(self, weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        """[C,N,K/2] I8 + [C,N,K/32] E8M0 -> [C,N,K] bf16 (CPU memory in, device out)."""
        if weight.dtype != torch.uint8:
            weight = weight.view(torch.uint8)
        C, N, Kp = weight.shape
        K = Kp * 2
        lo = (weight & 0x0F).to(torch.long)
        hi = ((weight >> 4) & 0x0F).to(torch.long)
        nib = torch.stack([lo, hi], dim=-1).view(C, N, K)
        dec = E2M1_VALUES.to(nib.device)[nib]
        sbf = self._ue8m0_to_bf16(scale)
        sfull = sbf.to(torch.float32).repeat_interleave(self.fp4_group, dim=-1)
        return (dec * sfull).to(torch.bfloat16)

    def _fp8_chunk(self, weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        N, K = weight.shape
        bh, bw = self.fp8_block
        nb, kb = scale.shape
        assert nb * bh >= N and kb * bw >= K, (weight.shape, scale.shape, self.fp8_block)
        w = weight.to(torch.float32).reshape(nb, bh, kb, bw)
        s = self._ue8m0_to_bf16(scale).to(torch.float32)[:, None, :, None]
        out = (w * s).reshape(nb * bh, kb * bw)[:N, :K]
        return out.to(torch.bfloat16)

    def load_experts(self, target: Target) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return gate/up [E, inter, hidden], down [E, hidden, inter] bf16 on CPU."""
        device = torch.device("cpu")
        if self.args.dequant_device == "cuda" or (
                self.args.dequant_device == "auto" and torch.cuda.is_available()):
            device = torch.device("cuda")
        chunk = self.args.dequant_chunk if device.type == "cpu" else max(self.args.dequant_chunk, 32)
        log(f"  loading {target.label} on {device} (chunk={chunk})")

        out = {}
        for proj in ("gate", "up", "down"):
            e_weights: List[torch.Tensor] = []
            for i in range(0, len(target.experts), chunk):
                ids = target.experts[i:i + chunk]
                w_list, s_list = [], []
                for e in ids:
                    base = target.expert_key(e, proj)
                    w = self.load_tensor(f"{base}.weight")
                    if self.input_type == "fp4":
                        w = w.view(torch.uint8) if w.dtype != torch.uint8 else w
                        s_list.append(self.load_tensor(f"{base}.scale"))
                    elif self.input_type == "fp8":
                        s_list.append(self.load_tensor(f"{base}.scale_inv"
                                                       if f"{base}.scale_inv" in self.wm else f"{base}.scale"))
                    w_list.append(w)
                w = torch.stack(w_list, dim=0)
                if self.input_type == "fp4":
                    s = torch.stack(s_list, dim=0)
                    bf = self._fp4_chunk(w.to(device), s.to(device))
                elif self.input_type == "fp8":
                    s = torch.stack(s_list, dim=0)
                    bf = torch.stack([self._fp8_chunk(w[j], s[j]) for j in range(len(ids))], dim=0)
                else:
                    bf = w.to(torch.bfloat16)
                e_weights.append(bf.to("cpu") if bf.device.type != "cpu" else bf)
                del w_list, s_list, w
            out[proj] = torch.cat(e_weights, dim=0).contiguous()
            del e_weights
            gc.collect()
            log(f"    {proj}: {tuple(out[proj].shape)} {out[proj].dtype}")
        return out["gate"], out["up"], out["down"]

    # -- quantization ------------------------------------------------------
    def quantize(self, target: Target, method: str, inter_used: int, tp: int,
                 gate: torch.Tensor, up: torch.Tensor, down: torch.Tensor) -> None:
        pad = inter_used - target.inter
        if method == "AMXINT4" and pad > 0:
            import torch.nn.functional as F
            gate = F.pad(gate, (0, 0, 0, pad)).contiguous()
            up = F.pad(up, (0, 0, 0, pad)).contiguous()
            down = F.pad(down, (0, pad, 0, 0)).contiguous()
            log(f"  [pad] {target.ns} inter {target.inter} -> {inter_used} for {method}")

        log(f"  quantize {target.ns} -> {method} (tp={tp}, inter={inter_used})")
        t0 = time.time()
        _patch_kt_pin_memory()
        KTMoEWrapper = _kt_moe_wrapper()
        wrapper = KTMoEWrapper(
            layer_idx=target.scratch_idx,
            num_experts=target.num_experts,
            num_experts_per_tok=target.topk,
            hidden_size=target.hidden,
            moe_intermediate_size=inter_used,
            gpu_experts_mask=None,
            cpuinfer_threads=self.args.cpuinfer_threads,
            threadpool_count=tp,
            weight_path=self.scratch,
            chunked_prefill_size=512,
            cpu_save=True,
            method=method,
            numa_nodes=list(range(tp)),
        )
        try:
            wrapper.load_weights_from_tensors(gate, up, down, self.physical_map(target.num_experts))
        finally:
            del wrapper
            gc.collect()
        log(f"    quantized+saved in {time.time() - t0:.1f}s")

    def collect(self, target: Target, method: str, dims: Dict[str, Tuple[int, int]],
                tp: int) -> Dict[str, torch.Tensor]:
        prefix = METHODS[method]
        expert_set = set(target.experts)
        layer_dir = os.path.join(self.scratch, f"_layer_{target.scratch_idx}")
        tensors: Dict[str, torch.Tensor] = {}
        for u in range(tp):
            numa_dir = os.path.join(layer_dir, f"_numa_{u}")
            if not os.path.isdir(numa_dir):
                raise FileNotFoundError(f"missing {numa_dir}; quantizer did not save?")
            for name in sorted(os.listdir(numa_dir)):
                body = name[len(prefix) + 1:] if name.startswith(prefix + "_") else None
                if body is None:
                    continue
                mq, ms = KT_FILE_RE.match(body), KT_SCALE_RE.match(body)
                mm = mq or ms
                if mm is None:
                    raise ValueError(f"unexpected .kt file {name}")
                proj, e = mm["proj"], int(mm["e"])
                if e not in expert_set:
                    continue  # stale .kt from an earlier --max-experts run
                n, k = dims[proj]
                if method == "AMXINT4":
                    # B_K_STEP=128 tile pitch; K-tail padding included.
                    qbytes = n * ((k + 127) // 128) * 128 // 2
                else:
                    qbytes = n * k
                sbytes = 4 * n
                if mq and int(mq["qbytes"]) != qbytes:
                    raise ValueError(f"{name}: quant bytes {mq['qbytes']} != expected {qbytes}")
                if ms and int(ms["sbytes"]) != sbytes:
                    raise ValueError(f"{name}: scale bytes {ms['sbytes']} != expected {sbytes}")
                arr = np.fromfile(os.path.join(numa_dir, name),
                                  dtype=np.int8 if mq else np.float32)
                if arr.size != (qbytes if mq else n):
                    raise ValueError(f"{name}: content size {arr.size} mismatched")
                key = (f"{target.out_prefix()}.ffn_{proj}_exps.{e}.numa.{u}."
                       f"{'weight' if mq else 'scale'}")
                tensors[key] = torch.from_numpy(arr.copy())
        log(f"    collected {len(tensors)} tensors ({method}, tp={tp})")
        return tensors

    # -- output ------------------------------------------------------------
    def method_dir(self, method: str) -> str:
        if method not in self._method_dirs:
            d = self.output_root if self.args.flat and len(self.args.methods) == 1 \
                else os.path.join(self.output_root, method)
            os.makedirs(d, exist_ok=True)
            self._method_dirs[method] = d
            self._weight_map.setdefault(method, {})
            self._total_bytes.setdefault(method, 0)
        return self._method_dirs[method]

    def shard_path(self, method: str, seq: int) -> str:
        total = self._plans[method]["n_shards"]
        return os.path.join(self.method_dir(method), f"model-{seq + 1:05d}-of-{total:05d}.safetensors")

    def write_shard(self, method: str, seq: int, tensors: Dict[str, torch.Tensor]) -> None:
        path = self.shard_path(method, seq)
        tmp = path + ".tmp"
        t0 = time.time()
        save_file({k: v.contiguous() for k, v in tensors.items()}, tmp)
        os.replace(tmp, path)
        nbytes = sum(v.numel() * v.element_size() for v in tensors.values())
        self._register_shard(method, seq, nbytes=nbytes)
        log(f"    wrote {os.path.basename(path)} ({nbytes / GIB:.2f} GiB) "
            f"in {time.time() - t0:.1f}s")

    def _register_shard(self, method: str, seq: int, nbytes: Optional[int] = None) -> None:
        """Add one shard's keys (and byte count) to the index bookkeeping."""
        path = self.shard_path(method, seq)
        name = os.path.basename(path)
        with safe_open(path, framework="pt") as f:
            keys = list(f.keys())
        for key in keys:
            self._weight_map[method][key] = name
        self._total_bytes[method] += os.path.getsize(path) if nbytes is None else nbytes

    # -- planning ----------------------------------------------------------
    def plan(self) -> Dict[str, dict]:
        plans = {method: self._plan_method(method) for method in self.args.methods}
        self._plans = plans
        return plans

    def _plan_method(self, method: str) -> dict:
        tp_req = self.args.threadpool_count
        inter_used = self.inter
        padded = False
        if method == "AMXINT4":
            if self.args.int4_tp is not None:
                tp = int(self.args.int4_tp)
            elif self.args.int4_pad == "auto":
                tp = tp_req
            else:
                tp = pick_int4_tp(tp_req, self.inter, self.hidden)
            try:
                dims = geometry(method, tp, inter_used, self.hidden)
            except ValueError:
                if self.args.int4_pad != "auto":
                    raise
                inter_used = pad_inter_for(method, tp, self.inter, self.hidden)
                padded = True
                dims = geometry(method, tp, inter_used, self.hidden)
                log(f"WARNING: AMXINT4 zero-pads inter {self.inter} -> {inter_used} "
                    f"to satisfy tp={tp}; load it with moe_intermediate_size={inter_used} "
                    f"(stock SGLang KT path does not expose that knob)")
        else:
            tp = tp_req
            dims = geometry(method, tp, inter_used, self.hidden)
        if tp != tp_req:
            log(f"NOTE: {method} uses tp={tp} (requested {tp_req}) because "
                f"inter={self.inter} hidden={self.hidden} cannot satisfy the "
                f"K_STEP=64 layout at tp={tp_req}")

        n_shards = len(self.targets)
        # expected_sizes() describes ONE tp part, so scale by the part count
        experts = tp * sum(expected_sizes(method, dims, t.num_experts) for t in self.targets)
        return {"tp": tp, "inter_used": inter_used, "padded": padded,
                "dims": dims, "n_shards": n_shards, "expert_bytes": experts,
                "total_bytes": experts}

    # -- main per-target flow ---------------------------------------------
    def convert_target(self, target: Target, seq: int) -> None:
        pending = []
        for method in self.args.methods:
            if self.args.resume and os.path.exists(self.shard_path(method, seq)):
                self._register_shard(method, seq)
                log(f"  {target.ns} {method}: shard exists, registered (resume)")
                continue
            pending.append(method)
        if not pending:
            shutil.rmtree(os.path.join(self.scratch, f"_layer_{target.scratch_idx}"),
                          ignore_errors=True)
            return

        log(f"== {target.ns} ==")
        gate, up, down = self.load_experts(target)
        try:
            for method in pending:
                p = self._plans[method]
                self.quantize(target, method, p["inter_used"], p["tp"], gate, up, down)
                tensors = self.collect(target, method, p["dims"], p["tp"])
                self.write_shard(method, seq, tensors)
                del tensors
                gc.collect()
        finally:
            del gate, up, down
            gc.collect()
            shutil.rmtree(os.path.join(self.scratch, f"_layer_{target.scratch_idx}"),
                          ignore_errors=True)

    # -- metadata ----------------------------------------------------------
    def write_metadata(self) -> None:
        for method in self.args.methods:
            p = self._plans[method]
            d = self.method_dir(method)
            index = {"metadata": {"total_size": self._total_bytes[method]},
                     "weight_map": self._weight_map[method]}
            with open(os.path.join(d, "model.safetensors.index.json"), "w",
                      encoding="utf-8") as f:
                json.dump(index, f, indent=2)
            info = {
                "format": "kt-kernel amx experts",
                "kt_method": method,
                "source_model": self.input_path,
                "input_type": self.input_type,
                "threadpool_count": p["tp"],
                "numa_nodes": list(range(p["tp"])),
                "moe_intermediate_size": p["inter_used"],
                "padded": p["padded"],
                "int4_k_tail": method == "AMXINT4",
                "hidden_size": self.hidden,
                "targets": {t.ns: {"experts": t.num_experts, "topk": t.topk} for t in self.targets},
                "dspark_included": any(t.kind == "dspark" for t in self.targets),
                "excluded": ["all non-routed-expert tensors (attention, norms, "
                             "embeddings, head, shared experts, mtp non-expert, "
                             "vision.*, aligner.*, image_*, layers.{1,14}.engram.*)"],
                "output": "routed MoE experts only (blk.* and mtp.* ffn_*_exps)",
                "partial": bool(self.args.max_experts),
                "launch": (f"--kt-method {method} --kt-weight-path {d} "
                           f"--kt-threadpool-count {p['tp']}"
                           + (f" (moe_intermediate_size={p['inter_used']})" if p["padded"] else "")),
            }
            with open(os.path.join(d, "CONVERSION_INFO.json"), "w", encoding="utf-8") as f:
                json.dump(info, f, indent=2)
            log(f"[{method}] index: {len(self._weight_map[method])} tensors, "
                f"{self._total_bytes[method] / GIB:.2f} GiB -> {d}")

    # -- run ---------------------------------------------------------------
    def _print_plan(self, plans: Dict[str, dict]) -> None:
        log(f"input : {self.input_path}")
        log(f"output: {self.output_root}")
        log(f"input_type={self.input_type} methods={self.args.methods} "
            f"targets={len(self.targets)}")
        for t in self.targets:
            log(f"  {t.ns}: {t.num_experts} experts, topk={t.topk}, "
                f"inter={t.inter}, hidden={t.hidden}")
        for method, p in plans.items():
            log(f"  {method}: tp={p['tp']} inter_used={p['inter_used']} "
                f"padded={p['padded']} experts={p['expert_bytes'] / GIB:.2f} GiB "
                f"total~{p['total_bytes'] / GIB:.2f} GiB")

    def _check_space(self, plans: Dict[str, dict]) -> bool:
        needed = sum(p["total_bytes"] for p in plans.values())
        free = _free_space(self.output_root)
        log(f"estimated output {needed / GIB:.1f} GiB, free {free / GIB:.1f} GiB")
        if needed > free:
            log("ERROR: not enough free space; choose another --output or convert "
                "one method at a time (--methods AMXINT4)")
            return False
        return True

    def _resume_matches(self, plans: Dict[str, dict]) -> bool:
        """Refuse to mix shards from a different --targets/--max-experts/tp layout."""
        want = {t.ns: {"experts": t.num_experts, "topk": t.topk} for t in self.targets}
        for method, plan in plans.items():
            path = os.path.join(self.method_dir(method), "CONVERSION_INFO.json")
            if not os.path.exists(path):
                continue
            with open(path, "r", encoding="utf-8") as f:
                prev = json.load(f)
            if prev.get("threadpool_count") != plan["tp"]:
                log(f"  resume mismatch {method}: tp {prev.get('threadpool_count')} != {plan['tp']}")
                return False
            if prev.get("targets") != want:
                log(f"  resume mismatch {method}: target set differs")
                return False
        return True

    def _child_command(self, method: str, plan: dict) -> List[str]:
        cmd = [
            sys.executable, os.path.abspath(__file__),
            "--input-path", self.input_path,
            "--output", self.output_root,
            "--methods", method,
            "--threadpool-count", str(plan["tp"]),
            "--cpuinfer-threads", str(self.args.cpuinfer_threads),
            "--input-type", self.args.input_type,
            "--fp4-group-size", str(self.args.fp4_group_size),
            "--dequant-device", self.args.dequant_device,
            "--dequant-chunk", str(self.args.dequant_chunk),
            "--targets", self.args.targets,
            "--scratch", os.path.join(self.scratch, method),
            "--child",
        ]
        if self.args.layers_raw:
            cmd += ["--layers", self.args.layers_raw]
        if self.args.stages_raw:
            cmd += ["--stages", self.args.stages_raw]
        if self.args.max_experts:
            cmd += ["--max-experts", str(self.args.max_experts)]
        if not self.args.resume:
            cmd += ["--no-resume"]
        if self.args.keep_scratch:
            cmd += ["--keep-scratch"]
        if self.args.flat:
            cmd += ["--flat"]
        if method == "AMXINT4":
            cmd += ["--int4-tp", str(plan["tp"]), "--int4-pad",
                    "auto" if plan["padded"] else "none"]
        elif plan["padded"]:
            raise AssertionError("only AMXINT4 may pad")
        return cmd

    def run_driver(self, plans: Dict[str, dict]) -> int:
        """One child process per method: CPUInfer's subpool count is a process-wide
        singleton, so INT4 (tp=2 here) and INT8 (tp=4) cannot share a process."""
        import subprocess
        for method, plan in plans.items():
            cmd = self._child_command(method, plan)
            log(f"[driver] {method}: tp={plan['tp']} inter={plan['inter_used']} "
                f"padded={plan['padded']}")
            log("[driver] " + " ".join(cmd))
            if self.args.print_commands:
                continue
            rc = subprocess.run(cmd).returncode
            if rc != 0:
                log(f"[driver] {method} failed with exit code {rc}; stopping")
                return rc
        log("[driver] all methods done")
        return 0

    def run(self) -> int:
        if len(self.args.methods) > 1 and self.args.flat:
            log("ERROR: --flat only supports a single --methods entry")
            return 2
        plans = self.plan()
        self._print_plan(plans)
        try:
            nodes = len([n for n in os.listdir("/sys/devices/system/node")
                         if n.startswith("node") and n[4:].isdigit()])
            for method, p in plans.items():
                if p["tp"] > nodes:
                    log(f"WARNING: {method} tp={p['tp']} exceeds visible NUMA nodes={nodes}")
        except OSError:
            pass
        if not self._check_space(plans):
            return 1 if not self.args.dry_run else 0
        if self.args.dry_run:
            return 0
        if self.args.resume and not self._resume_matches(plans):
            log("ERROR: existing output was produced with a different target set / tp; "
                "rerun with --no-resume or another --output")
            return 2
        if (not self.args.child and len(self.args.methods) > 1
                and not self.args.single_process):
            return self.run_driver(plans)

        # ---- in-process conversion ----
        # CPUInfer's subpool_count is a process-wide singleton, so every method
        # converted in this process must use the same tp.
        tps = {p["tp"] for p in plans.values()}
        if len(tps) > 1:
            log(f"ERROR: --single-process needs one tp for all methods, got "
                f"{ {m: p['tp'] for m, p in plans.items()} }; drop --single-process")
            return 2
        os.makedirs(self.scratch, exist_ok=True)
        for method in self.args.methods:
            self.method_dir(method)
        t0 = time.time()
        try:
            for i, target in enumerate(self.targets):
                log(f"--- target {i + 1}/{len(self.targets)}: {target.ns} ---")
                self.convert_target(target, i)
            self.write_metadata()
        finally:
            if self.args.keep_scratch:
                log(f"keeping scratch: {self.scratch}")
            else:
                shutil.rmtree(self.scratch, ignore_errors=True)
        log(f"done in {(time.time() - t0) / 3600:.2f} h")
        for method, p in plans.items():
            log(f"  {method}: {self.method_dir(method)}  (tp={p['tp']}"
                + (f", padded inter={p['inter_used']}" if p["padded"] else "") + ")")
        return 0


# ---------------------------------------------------------------------------
# cli
# ---------------------------------------------------------------------------

def parse_int_set(text: Optional[str]) -> Optional[List[int]]:
    if text is None:
        return None
    out: List[int] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


def parse_methods(text: str) -> List[str]:
    methods = [m.strip().upper() for m in text.split(",") if m.strip()]
    for m in methods:
        if m not in METHODS:
            raise argparse.ArgumentTypeError(f"unknown method {m}; choose from {list(METHODS)}")
    return methods


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input-path", "-i", required=True,
                    help="HF checkpoint dir (config.json + shards/index)")
    ap.add_argument("--output", "-o", required=True,
                    help="output root; one subdir per method unless --flat")
    ap.add_argument("--methods", type=parse_methods, default=["AMXINT4", "AMXINT8"],
                    help="comma separated (default: AMXINT4,AMXINT8)")
    ap.add_argument("--threadpool-count", type=int, default=4,
                    help="TP/NUMA subpools (default: 4)")
    ap.add_argument("--cpuinfer-threads", type=int, default=64,
                    help="CPUInfer worker threads (default: 64)")
    ap.add_argument("--input-type", choices=["auto", "fp4", "fp8", "bf16", "fp16"],
                    default="auto", help="source expert dtype (default: auto from config)")
    ap.add_argument("--fp4-group-size", type=int, default=32)
    ap.add_argument("--targets", choices=["all", "main", "dspark"], default="all",
                    help="which expert families to convert (default: all)")
    ap.add_argument("--layers", default=None,
                    help="main layer filter, e.g. 0-5,20 (default: all)")
    ap.add_argument("--stages", default=None,
                    help="DSpark stage filter, e.g. 0-2 (default: all found)")
    ap.add_argument("--max-experts", type=int, default=None,
                    help="DEBUG: convert only the first N experts of each target")
    ap.add_argument("--int4-tp", type=int, default=None,
                    help="force INT4 threadpool count (default: auto-pick <= --threadpool-count)")
    ap.add_argument("--int4-pad", choices=["auto", "none"], default="none",
                    help="none: auto-pick a valid INT4 tp (server-loadable); "
                         "auto: keep --threadpool-count and zero-pad inter (probe-only)")

    ap.add_argument("--dequant-device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--dequant-chunk", type=int, default=8,
                    help="experts per fp4 dequant chunk (default: 8; >=32 on cuda)")
    ap.add_argument("--scratch", default=None,
                    help="tmp .kt tree (default: /dev/shm/kt_convert_v41_PID)")
    ap.add_argument("--keep-scratch", action="store_true")
    ap.add_argument("--resume", dest="resume", action="store_true", default=True,
                    help="skip targets whose shard already exists (default)")
    ap.add_argument("--no-resume", dest="resume", action="store_false")
    ap.add_argument("--flat", action="store_true",
                    help="with a single method, write directly into --output")
    ap.add_argument("--dry-run", action="store_true",
                    help="print targets/geometry/size estimate and exit")
    ap.add_argument("--print-commands", action="store_true",
                    help="driver mode: print the per-method child commands and exit")
    ap.add_argument("--single-process", action="store_true",
                    help="convert all methods in one process (only when their tp match; "
                         "saves one fp4 dequant pass)")
    ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    args.layers_raw = args.layers
    args.stages_raw = args.stages
    args.layers = parse_int_set(args.layers)
    args.stages = parse_int_set(args.stages)
    converter = Converter(args)
    return converter.run()


if __name__ == "__main__":
    raise SystemExit(main())
