"""
Weight loaders for different formats.

This module provides loaders for:
- SafeTensor format (for AMX quantized weights)
- GGUF format (for Llamafile quantized weights)
"""

from __future__ import annotations

import json
import os
import struct
import numpy as np
import torch
from enum import IntEnum
from threading import Lock
from weakref import WeakValueDictionary
from safetensors import safe_open
from gguf.gguf_reader import GGUFReader


class GGMLQuantizationType(IntEnum):
    """GGML quantization type enumeration"""

    F32 = 0
    F16 = 1
    Q4_0 = 2
    Q4_1 = 3
    Q5_0 = 6
    Q5_1 = 7
    Q8_0 = 8
    Q8_1 = 9
    Q2_K = 10
    Q3_K = 11
    Q4_K = 12
    Q5_K = 13
    Q6_K = 14
    Q8_K = 15
    IQ2_XXS = 16
    IQ2_XS = 17
    IQ3_XXS = 18
    IQ1_S = 19
    IQ4_NL = 20
    IQ3_S = 21
    IQ2_S = 22
    IQ4_XS = 23
    I8 = 24
    I16 = 25
    I32 = 26
    I64 = 27
    F64 = 28
    IQ1_M = 29
    BF16 = 30
    MXFP4 = 39  # OCP microscaling FP4 (E2M1 + ue8m0), id aligned with upstream ggml


# (block_size, type_size) per GGML quant type — bytes per `block_size` elements.
GGML_QUANT_SIZES = {
    GGMLQuantizationType.F32: (1, 4),
    GGMLQuantizationType.F16: (1, 2),
    GGMLQuantizationType.BF16: (1, 2),
    GGMLQuantizationType.Q4_0: (32, 2 + 16),
    GGMLQuantizationType.Q4_1: (32, 2 + 2 + 16),
    GGMLQuantizationType.Q5_0: (32, 2 + 4 + 16),
    GGMLQuantizationType.Q5_1: (32, 2 + 2 + 4 + 16),
    GGMLQuantizationType.Q8_0: (32, 2 + 32),
    GGMLQuantizationType.Q8_1: (32, 4 + 4 + 32),
    GGMLQuantizationType.Q2_K: (256, 2 + 2 + 256 // 16 + 256 // 4),
    GGMLQuantizationType.Q3_K: (256, 2 + 256 // 4 + 256 // 8 + 12),
    GGMLQuantizationType.Q4_K: (256, 2 + 2 + 256 // 2 + 12),
    GGMLQuantizationType.Q5_K: (256, 2 + 2 + 256 // 2 + 256 // 8 + 12),
    GGMLQuantizationType.Q6_K: (256, 2 + 256 // 2 + 256 // 4 + 256 // 16),
    GGMLQuantizationType.Q8_K: (256, 4 + 256 + 256 // 8),
    GGMLQuantizationType.IQ2_XXS: (256, 2 + 256 // 4),
    GGMLQuantizationType.IQ2_XS: (256, 2 + 256 // 4 + 256 // 32),
    GGMLQuantizationType.IQ3_XXS: (256, 2 + 256 // 4 + 256 // 8),
    GGMLQuantizationType.IQ1_S: (256, 2 + 256 // 8 + 256 // 16),
    GGMLQuantizationType.IQ4_NL: (32, 2 + 16),
    GGMLQuantizationType.IQ3_S: (256, 2 + 256 // 4 + 256 // 8 + 256 // 32 + 4),
    GGMLQuantizationType.IQ2_S: (256, 2 + 256 // 4 + 256 // 16),
    GGMLQuantizationType.IQ4_XS: (256, 2 + 2 + 256 // 2 + 256 // 64),
    GGMLQuantizationType.I8: (1, 1),
    GGMLQuantizationType.I16: (1, 2),
    GGMLQuantizationType.I32: (1, 4),
    GGMLQuantizationType.I64: (1, 8),
    GGMLQuantizationType.F64: (1, 8),
    GGMLQuantizationType.IQ1_M: (256, 256 // 8 + 256 // 16 + 256 // 32),
    GGMLQuantizationType.MXFP4: (32, 1 + 16),  # 1B e8m0 scale + 16B nibble-packed E2M1
}


def translate_name_to_gguf(name):
    """
    Translate PyTorch tensor name to GGUF format
    """
    name = name.replace("lm_head.", "output.")
    name = name.replace("model.embed_tokens.", "token_embd.")
    name = name.replace("model.norm.", "output_norm.")
    name = name.replace("model.layers.", "blk.")
    name = name.replace(".input_layernorm", ".attn_norm")
    name = name.replace(".mlp.down_proj", ".ffn_down")
    name = name.replace(".mlp.gate_proj", ".ffn_gate")
    name = name.replace(".mlp.up_proj", ".ffn_up")
    name = name.replace(".post_attention_layernorm", ".ffn_norm")
    name = name.replace(".self_attn.q_proj", ".attn_q")
    name = name.replace(".self_attn.k_proj", ".attn_k")
    name = name.replace(".self_attn.v_proj", ".attn_v")
    name = name.replace(".self_attn.o_proj", ".attn_output")
    name = name.replace(".self_attn.qkv_proj", ".attn_qkv")
    name = name.replace(".self_attn.kv_a_proj_with_mqa", ".attn_kv_a_mqa")
    name = name.replace(".self_attn.kv_a_layernorm", ".attn_kv_a_norm")
    name = name.replace(".self_attn.kv_b_proj", ".attn_kv_b")
    name = name.replace(".self_attn.q_a_proj", ".attn_q_a")
    name = name.replace(".self_attn.q_a_layernorm", ".attn_q_a_norm")
    name = name.replace(".self_attn.q_b_proj", ".attn_q_b")
    name = name.replace(".self_attn.q_norm", ".attn_q_norm")
    name = name.replace(".self_attn.k_norm", ".attn_k_norm")
    name = name.replace(".shared_expert.", ".shared_experts.")
    name = name.replace(".shared_expert_", ".shared_experts_")
    name = name.replace(".gate_up_proj.", ".up_proj")
    name = name.replace(".mlp.shared_experts.down_proj", ".ffn_down_shexp")
    name = name.replace(".mlp.gate.e_score_correction_bias", ".exp_probs_b.bias")
    name = name.replace(".mlp.gate", ".ffn_gate_inp")
    name = name.replace(".mlp.shared_experts.gate_proj", ".ffn_gate_shexp")
    name = name.replace(".mlp.shared_experts.up_proj", ".ffn_up_shexp")
    name = name.replace(".mlp.shared_experts_gate", ".ffn_gate_inp_shexp")
    name = name.replace(".mlp.experts", "")
    name = name.replace(".mlp.experts.ffn_down_exps", ".ffn_down_exps")
    name = name.replace(".mlp.experts.ffn_gate_exps", ".ffn_gate_exps")
    name = name.replace(".mlp.experts.ffn_up_exps", ".ffn_up_exps")
    name = name.replace(".block_sparse_moe.gate.", ".ffn_gate_inp.")
    name = name.replace(".block_sparse_moe.experts", "")
    name = name.replace(".feed_forward.experts", "")
    name = name.replace(".feed_forward.router", ".ffn_gate_inp")
    name = name.replace(".feed_forward.shared_experts.down_proj", ".ffn_down_shexp")
    name = name.replace(".feed_forward.shared_experts.gate_proj", ".ffn_gate_shexp")
    name = name.replace(".feed_forward.shared_experts.up_proj", ".ffn_up_shexp")
    return name


class SafeTensorLoader:
    """
    SafeTensor format loader for AMX quantized weights.

    Supports loading tensors from .safetensors files with NUMA-sharded expert weights.
    """

    tensor_file_map: dict
    tensor_type_map: dict
    file_handle_map: dict
    tensor_device_map: dict
    _shared_loaders = WeakValueDictionary()
    _shared_loaders_lock = Lock()

    def __init__(self, file_path: str):
        self.__load_tensor_file_map(file_path)

    @classmethod
    def for_checkpoint(cls, file_path: str) -> SafeTensorLoader:
        """Share a checkpoint index while a wrapper still owns it."""
        resolved = os.path.realpath(file_path)
        key = (cls, resolved)
        with cls._shared_loaders_lock:
            loader = cls._shared_loaders.get(key)
            if loader is None:
                loader = cls(resolved)
                cls._shared_loaders[key] = loader
            return loader

    def __load_tensor_file_map(self, file_path: str):
        file_path = os.path.abspath(file_path)
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Path not found: {file_path}")
        if os.path.isfile(file_path):
            folder_path = os.path.dirname(file_path)
        else:
            folder_path = file_path
        self.file_handle_map = {}
        self.tensor_file_map = {}
        self.tensor_type_map = {}
        self.tensor_device_map = {}

        found_safetensor = False
        for root, _, files in os.walk(folder_path):
            files = sorted(files)
            for file in files:
                if file.endswith(".safetensors"):
                    found_safetensor = True
                    file_path = os.path.join(root, file)
                    if file_path not in self.file_handle_map:
                        try:
                            handle = safe_open(file_path, framework="pt")
                            self.file_handle_map[file_path] = handle
                        except Exception as e:
                            print(f"Error opening Safetensor file {file_path}: {e}")
                            continue

                    f = self.file_handle_map.get(file_path)
                    if f is None:
                        continue
                    try:
                        for key in f.keys():
                            self.tensor_file_map[key] = file_path
                    except Exception as e:
                        print(f"Error reading Safetensor file {file_path}: {e}")

        if not found_safetensor:
            raise FileNotFoundError(f"No Safetensor files found in {folder_path}")

    def load_tensor(self, key: str, device: str = "cpu"):
        if key not in self.tensor_file_map:
            raise KeyError(f"Key {key} not found in Safetensor files")
        file_path = self.tensor_file_map[key]
        f = self.file_handle_map.get(file_path)
        if f is None:
            f = safe_open(file_path, framework="pt")
            self.file_handle_map[file_path] = f
        tensor = f.get_tensor(key)
        if device == "cpu":
            return tensor
        return tensor.to(device)

    def close_all_handles(self):
        """Release open shard handles while retaining the tensor index.

        Tensor views keep their mapped storage alive until the last view is released.
        Subsequent loads reopen the required shards on demand.
        """
        self.file_handle_map.clear()

    def _single_layer_shard(self, base_key: str):
        """Return the one shard dedicated to *all* keys of ``base_key``.

        The converted AMXINT4/AMXINT8 artifact is written one layer per shard
        (9216 keys = 384 experts x 4 NUMA x 3 projections x 2 weight/scale),
        so the whole shard can be read sequentially.  Returns None when the
        shard is shared with other layers (generic checkpoint layout).
        """
        cache = getattr(self, "_layer_shard_cache", None)
        if cache is None:
            cache = self._layer_shard_cache = {}
        if base_key in cache:
            return cache[base_key]
        prefix = base_key + "."
        files = {path for key, path in self.tensor_file_map.items() if key.startswith(prefix)}
        result = None
        if len(files) == 1:
            path = next(iter(files))
            handle = self.file_handle_map.get(path)
            keys = handle.keys() if handle is not None else [
                k for k, p in self.tensor_file_map.items() if p == path
            ]
            if all(k.startswith(prefix) for k in keys):
                result = path
        cache[base_key] = result
        return result

    def load_experts_sequential(self, base_key: str, device: str = "cpu"):
        """Load one layer by reading its dedicated shard start-to-finish.

        The old key-based path calls ``safe_open.get_tensor(key)`` in
        (numa, expert, projection) order; on NFS that becomes scattered
        ~1.4 MB reads (~8 MB/s).  This path reads the whole 6.6 GB shard
        sequentially and dispatches tensors by their safetensors
        ``data_offsets``, which is what the one-shard-per-layer converted
        artifact is designed for.  It returns exactly the same dict as
        ``load_experts``.
        """
        if device != "cpu":
            raise ValueError("load_experts_sequential only supports device='cpu'")
        path = self._single_layer_shard(base_key)
        if path is None:
            raise ValueError(f"{base_key} is not stored as one dedicated shard")

        np_dtypes = {
            "I8": np.int8, "U8": np.uint8, "I16": np.int16, "I32": np.int32,
            "I64": np.int64, "F16": np.float16, "F32": np.float32, "F64": np.float64,
        }
        prefix = base_key + "."
        with open(path, "rb") as fh:
            header_len = struct.unpack("<Q", fh.read(8))[0]
            header = json.loads(fh.read(header_len))
            data_start = 8 + header_len
            entries = []
            for name, meta in header.items():
                if name == "__metadata__" or not name.startswith(prefix):
                    continue
                s, e = meta["data_offsets"]
                entries.append((s, e, name, meta["dtype"], meta["shape"]))
            if not entries:
                raise ValueError(f"no tensors for {base_key} in {path}")
            entries.sort(key=lambda item: item[0])
            lo, hi = entries[0][0], entries[-1][1]
            buf = bytearray(hi - lo)
            fh.seek(data_start + lo)
            nread = fh.readinto(buf)
            if nread != len(buf):
                raise IOError(f"short read on {path}: {nread} != {len(buf)}")

        tensors = {}
        for s, e, name, dtype, shape in entries:
            np_dtype = np_dtypes.get(dtype)
            if np_dtype is None:
                raise TypeError(f"unsupported safetensors dtype {dtype} for {name}")
            count = (e - s) // np.dtype(np_dtype).itemsize
            tensors[name] = np.frombuffer(buf, dtype=np_dtype, count=count, offset=s - lo).reshape(shape)

        proj_map = {
            "ffn_up_exps": "up", "ffn_gate_exps": "gate", "ffn_down_exps": "down",
            "ffn_up_bwd_exps": "up_bwd", "ffn_gate_bwd_exps": "gate_bwd",
            "ffn_down_bwd_exps": "down_bwd",
        }
        parsed = {}
        max_numa = -1
        max_expert = -1
        for name, arr in tensors.items():
            parts = name.split(".")
            pidx = next((i for i, token in enumerate(parts) if token in proj_map), None)
            if pidx is None or pidx + 4 >= len(parts):
                continue
            proj = proj_map[parts[pidx]]
            expert = int(parts[pidx + 1])
            numa = int(parts[pidx + 3])
            kind = parts[pidx + 4]
            if kind not in ("weight", "scale"):
                continue
            parsed[(proj, kind, numa, expert)] = arr
            max_numa = max(max_numa, numa)
            max_expert = max(max_expert, expert)
        if max_numa < 0 or max_expert < 0:
            raise ValueError(f"no expert tensors parsed for {base_key}")

        pairs = [("up", "weight"), ("gate", "weight"), ("down", "weight"),
                 ("up", "scale"), ("gate", "scale"), ("down", "scale")]
        has_bwd = any(proj.endswith("_bwd") for proj, _, _, _ in parsed)
        if has_bwd:
            pairs += [("up_bwd", "weight"), ("gate_bwd", "weight"), ("down_bwd", "weight"),
                      ("up_bwd", "scale"), ("gate_bwd", "scale"), ("down_bwd", "scale")]
        result = {}
        for proj, kind in pairs:
            lists = [[None] * (max_expert + 1) for _ in range(max_numa + 1)]
            for (p, k, u, e), arr in parsed.items():
                if p == proj and k == kind:
                    lists[u][e] = arr
            result[proj if kind == "weight" else f"{proj}_scale"] = lists
        for name, lists in result.items():
            for u, row in enumerate(lists):
                for e, value in enumerate(row):
                    if value is None:
                        raise ValueError(f"missing {name} numa={u} expert={e} for {base_key}")
        return result

    def load_experts(self, base_key: str, device: str = "cpu"):
        """
        Load expert weights from SafeTensor files.

        Expected format:
        - blk.{layer_index}.ffn_[up, down, gate]_exps.{expert_id}.numa.{numa_id}.weight
        - blk.{layer_index}.ffn_[up, down, gate]_exps.{expert_id}.numa.{numa_id}.scale

        Args:
            base_key: Base key like "blk.{layer_index}"
            device: Target device for tensors

        Returns:
            Dictionary with keys: up, gate, down, up_scale, gate_scale, down_scale
            Each value is a list of lists: [numa_id][expert_id] -> numpy array
        """
        if device == "cpu" and os.environ.get("KT_SAFETENSOR_SEQUENTIAL", "1") != "0":
            if self._single_layer_shard(base_key) is not None:
                return self.load_experts_sequential(base_key, device)
        up_base_key = f"{base_key}.ffn_up_exps"
        gate_base_key = f"{base_key}.ffn_gate_exps"
        down_base_key = f"{base_key}.ffn_down_exps"
        max_numa_id = -1
        max_experts_count = -1
        while self.has_tensor(f"{up_base_key}.{max_experts_count+1}.numa.{0}.weight"):
            max_experts_count += 1
        # After the loop max_experts_count is the highest expert index found, i.e.
        # (expert count - 1). It stays -1 only when no experts exist for this key.
        # (Checking == 0 was an off-by-one: it falsely rejected single-expert layers
        # and silently accepted the zero-expert case, returning empty lists.)
        if max_experts_count == -1:
            raise ValueError(f"No experts found for key {base_key}")
        while self.has_tensor(f"{up_base_key}.{0}.numa.{max_numa_id+1}.weight"):
            max_numa_id += 1
        # Initialize empty lists to store tensors for each projection type
        up_weights = [[] for _ in range(max_numa_id + 1)]
        gate_weights = [[] for _ in range(max_numa_id + 1)]
        down_weights = [[] for _ in range(max_numa_id + 1)]
        up_scales = [[] for _ in range(max_numa_id + 1)]
        gate_scales = [[] for _ in range(max_numa_id + 1)]
        down_scales = [[] for _ in range(max_numa_id + 1)]
        # Check if backward weights exist
        up_bwd_base_key = f"{base_key}.ffn_up_bwd_exps"
        gate_bwd_base_key = f"{base_key}.ffn_gate_bwd_exps"
        down_bwd_base_key = f"{base_key}.ffn_down_bwd_exps"
        has_bwd = self.has_tensor(f"{gate_bwd_base_key}.{0}.numa.{0}.weight")

        if has_bwd:
            up_bwd_weights = [[] for _ in range(max_numa_id + 1)]
            gate_bwd_weights = [[] for _ in range(max_numa_id + 1)]
            down_bwd_weights = [[] for _ in range(max_numa_id + 1)]
            up_bwd_scales = [[] for _ in range(max_numa_id + 1)]
            gate_bwd_scales = [[] for _ in range(max_numa_id + 1)]
            down_bwd_scales = [[] for _ in range(max_numa_id + 1)]

        for numa_id in range(max_numa_id + 1):
            for expert_id in range(max_experts_count + 1):
                up_key = f"{up_base_key}.{expert_id}.numa.{numa_id}.weight"
                gate_key = f"{gate_base_key}.{expert_id}.numa.{numa_id}.weight"
                down_key = f"{down_base_key}.{expert_id}.numa.{numa_id}.weight"
                up_scale_key = f"{up_base_key}.{expert_id}.numa.{numa_id}.scale"
                gate_scale_key = f"{gate_base_key}.{expert_id}.numa.{numa_id}.scale"
                down_scale_key = f"{down_base_key}.{expert_id}.numa.{numa_id}.scale"
                # make sure contiguous
                up_tensor = self.load_tensor(up_key, device).numpy()
                gate_tensor = self.load_tensor(gate_key, device).numpy()
                down_tensor = self.load_tensor(down_key, device).numpy()
                up_scale_tensor = self.load_tensor(up_scale_key, device).numpy()
                gate_scale_tensor = self.load_tensor(gate_scale_key, device).numpy()
                down_scale_tensor = self.load_tensor(down_scale_key, device).numpy()

                up_weights[numa_id].append(up_tensor)
                gate_weights[numa_id].append(gate_tensor)
                down_weights[numa_id].append(down_tensor)
                up_scales[numa_id].append(up_scale_tensor)
                gate_scales[numa_id].append(gate_scale_tensor)
                down_scales[numa_id].append(down_scale_tensor)

                # Load backward weights if available
                if has_bwd:
                    gate_bwd_weights[numa_id].append(
                        self.load_tensor(f"{gate_bwd_base_key}.{expert_id}.numa.{numa_id}.weight", device).numpy()
                    )
                    up_bwd_weights[numa_id].append(
                        self.load_tensor(f"{up_bwd_base_key}.{expert_id}.numa.{numa_id}.weight", device).numpy()
                    )
                    down_bwd_weights[numa_id].append(
                        self.load_tensor(f"{down_bwd_base_key}.{expert_id}.numa.{numa_id}.weight", device).numpy()
                    )
                    gate_bwd_scales[numa_id].append(
                        self.load_tensor(f"{gate_bwd_base_key}.{expert_id}.numa.{numa_id}.scale", device).numpy()
                    )
                    up_bwd_scales[numa_id].append(
                        self.load_tensor(f"{up_bwd_base_key}.{expert_id}.numa.{numa_id}.scale", device).numpy()
                    )
                    down_bwd_scales[numa_id].append(
                        self.load_tensor(f"{down_bwd_base_key}.{expert_id}.numa.{numa_id}.scale", device).numpy()
                    )

        result = {
            "up": up_weights,
            "gate": gate_weights,
            "down": down_weights,
            "up_scale": up_scales,
            "gate_scale": gate_scales,
            "down_scale": down_scales,
        }
        if has_bwd:
            result["gate_bwd"] = gate_bwd_weights
            result["up_bwd"] = up_bwd_weights
            result["down_bwd"] = down_bwd_weights
            result["gate_bwd_scale"] = gate_bwd_scales
            result["up_bwd_scale"] = up_bwd_scales
            result["down_bwd_scale"] = down_bwd_scales
        return result

    def has_tensor(self, name: str):
        return name in self.tensor_file_map


class FP8SafeTensorLoader(SafeTensorLoader):
    """Loader for FP8 expert weights with auto-detection of naming formats.

    Supported formats:
    - DeepSeek style: {base}.mlp.experts.{id}.{gate,up,down}_proj.weight
    - Mixtral/MiniMax style: {base}.block_sparse_moe.experts.{id}.{w1,w3,w2}.weight
    - Mistral style: {base}.experts.{id}.{w1,w3,w2}.weight

    Supported scale formats (auto-detected):
    - Block-wise: weight_scale_inv (DeepSeek FP8)
    - Per-channel: weight_scale (GLM-4.7-FP8)

    The format is auto-detected during initialization.
    """

    # Known MoE naming formats: (experts_path_template, gate_name, up_name, down_name)
    MOE_FORMATS = {
        "deepseek": ("{base}.mlp.experts", "gate_proj", "up_proj", "down_proj"),
        "mixtral": ("{base}.block_sparse_moe.experts", "w1", "w3", "w2"),
        "mistral": ("{base}.experts", "w1", "w3", "w2"),
    }

    def __init__(self, file_path: str, scale_suffix: str = None):
        """Initialize FP8 loader with optional scale suffix override.

        Args:
            file_path: Path to safetensor files
            scale_suffix: Optional scale key suffix. If None, auto-detect between
                         'weight_scale_inv' (block-wise) and 'weight_scale' (per-channel).
        """
        super().__init__(file_path)
        self._detected_format = None
        self._scale_suffix = scale_suffix  # None means auto-detect
        # Set per_channel based on explicit scale_suffix if provided
        if scale_suffix == "weight_scale":
            self._is_per_channel = True
        elif scale_suffix == "weight_scale_inv":
            self._is_per_channel = False
        else:
            self._is_per_channel = False  # Will be updated in _detect_format if auto-detect
        self._is_vl_model = False
        self._detect_format()

    def _detect_format(self):
        """Auto-detect the MoE naming format and scale format by checking tensor keys."""
        # Sample some tensor names to detect format
        sample_keys = list(self.tensor_file_map.keys())[:1000]

        for fmt_name, (path_tpl, gate, up, down) in self.MOE_FORMATS.items():
            # Check if any key matches this format pattern
            # Look for pattern like: model.layers.0.{experts_path}.0.{gate_name}.weight
            for key in sample_keys:
                if ".experts." in key and f".{gate}.weight" in key:
                    # Verify the path template matches
                    if "block_sparse_moe.experts" in key and fmt_name == "mixtral":
                        self._detected_format = fmt_name
                        print(f"[FP8SafeTensorLoader] Detected format: {fmt_name}")
                        break
                    elif "mlp.experts" in key and "block_sparse_moe" not in key and fmt_name == "deepseek":
                        self._detected_format = fmt_name
                        print(f"[FP8SafeTensorLoader] Detected format: {fmt_name}")
                        break
                    elif fmt_name == "mistral" and ".mlp.experts" not in key and ".block_sparse_moe.experts" not in key:
                        self._detected_format = fmt_name
                        print(f"[FP8SafeTensorLoader] Detected format: {fmt_name}")
                        break
            if self._detected_format:
                break

        # Default to deepseek if no format detected
        if not self._detected_format:
            self._detected_format = "deepseek"
            print("[FP8SafeTensorLoader] No MoE format detected, defaulting to: deepseek")

        # Auto-detect scale suffix if not specified
        if self._scale_suffix is None:
            _, gate, _, _ = self.MOE_FORMATS[self._detected_format]
            # Check for per-channel scale (weight_scale) vs block-wise (weight_scale_inv)
            for key in sample_keys:
                if f".{gate}.weight_scale_inv" in key:
                    self._scale_suffix = "weight_scale_inv"
                    self._is_per_channel = False
                    print("[FP8SafeTensorLoader] Detected scale format: block-wise (weight_scale_inv)")
                    if key.startswith("model.language_model.") and self._detected_format == "deepseek":
                        # VL models(Qwen3.5): model.layers.{N} -> model.language_model.layers.{N}
                        self._is_vl_model = True
                        print("[FP8SafeTensorLoader] Detected VL model")
                    return
                elif f".{gate}.weight_scale" in key and "weight_scale_inv" not in key:
                    self._scale_suffix = "weight_scale"
                    # Some models (e.g., Mistral) use block-wise FP8 scales but keep
                    # the key suffix as `weight_scale` (without `_inv`). Infer format
                    # from scale tensor shape instead of suffix alone:
                    # - per-channel: [N] or [N, 1]
                    # - block-wise: [N_block, K_block] (both dims > 1)
                    scale_tensor = self.load_tensor(key, device="cpu")
                    if scale_tensor.dim() == 1:
                        self._is_per_channel = True
                    elif scale_tensor.dim() == 2 and scale_tensor.shape[1] == 1:
                        self._is_per_channel = True
                    else:
                        self._is_per_channel = False

                    scale_kind = "per-channel" if self._is_per_channel else "block-wise"
                    print(f"[FP8SafeTensorLoader] Detected scale format: {scale_kind} (weight_scale)")
                    return
            # Default to weight_scale_inv
            self._scale_suffix = "weight_scale_inv"
            self._is_per_channel = False
            print("[FP8SafeTensorLoader] No scale format detected, defaulting to: weight_scale_inv")
        else:
            # Scale suffix was explicitly provided
            scale_type = "per-channel" if self._is_per_channel else "block-wise"
            print(f"[FP8SafeTensorLoader] Using explicit scale format: {scale_type} ({self._scale_suffix})")

    def _get_experts_prefix_candidates(self, base_key: str) -> list[str]:
        """Get candidate experts prefixes based on detected format and base key variants."""
        path_tpl, _, _, _ = self.MOE_FORMATS[self._detected_format]
        candidates = []
        if self._is_vl_model:
            base_key = base_key.replace("model.layers", "model.language_model.layers")
        candidates.append(path_tpl.format(base=base_key))

        # Some model weights (e.g., Mistral native format) do not have "model." prefix.
        if base_key.startswith("model."):
            candidates.append(path_tpl.format(base=base_key[len("model.") :]))

        # Deduplicate while preserving order.
        return list(dict.fromkeys(candidates))

    def _get_proj_names(self):
        """Get projection names (gate, up, down) based on detected format."""
        _, gate, up, down = self.MOE_FORMATS[self._detected_format]
        return gate, up, down

    def load_experts(self, base_key: str, device: str = "cpu"):
        """Load FP8 expert weights and their scale tensors.

        Supports both block-wise (weight_scale_inv) and per-channel (weight_scale) formats.
        Per-channel scales are squeezed from [N, 1] to [N] if needed.
        """
        experts_prefix_candidates = self._get_experts_prefix_candidates(base_key)
        gate_name, up_name, down_name = self._get_proj_names()

        expert_count = 0
        experts_prefix = None
        for prefix in experts_prefix_candidates:
            expert_count = 0
            while self.has_tensor(f"{prefix}.{expert_count}.{gate_name}.weight"):
                expert_count += 1
            if expert_count > 0:
                experts_prefix = prefix
                break

        if expert_count == 0 or experts_prefix is None:
            raise ValueError(f"No experts found for keys: {experts_prefix_candidates}")

        gate_weights = [None] * expert_count
        up_weights = [None] * expert_count
        down_weights = [None] * expert_count
        gate_scales = [None] * expert_count
        up_scales = [None] * expert_count
        down_scales = [None] * expert_count

        for exp_id in range(expert_count):
            gate_w_key = f"{experts_prefix}.{exp_id}.{gate_name}.weight"
            up_w_key = f"{experts_prefix}.{exp_id}.{up_name}.weight"
            down_w_key = f"{experts_prefix}.{exp_id}.{down_name}.weight"
            gate_s_key = f"{experts_prefix}.{exp_id}.{gate_name}.{self._scale_suffix}"
            up_s_key = f"{experts_prefix}.{exp_id}.{up_name}.{self._scale_suffix}"
            down_s_key = f"{experts_prefix}.{exp_id}.{down_name}.{self._scale_suffix}"

            gate_weights[exp_id] = self.load_tensor(gate_w_key, device).contiguous()
            up_weights[exp_id] = self.load_tensor(up_w_key, device).contiguous()
            down_weights[exp_id] = self.load_tensor(down_w_key, device).contiguous()

            gate_scale = self.load_tensor(gate_s_key, device)
            up_scale = self.load_tensor(up_s_key, device)
            down_scale = self.load_tensor(down_s_key, device)

            # For per-channel scales, squeeze [N, 1] -> [N] if needed
            if self._is_per_channel:
                if gate_scale.dim() == 2 and gate_scale.shape[1] == 1:
                    gate_scale = gate_scale.squeeze(1)
                if up_scale.dim() == 2 and up_scale.shape[1] == 1:
                    up_scale = up_scale.squeeze(1)
                if down_scale.dim() == 2 and down_scale.shape[1] == 1:
                    down_scale = down_scale.squeeze(1)

            gate_scales[exp_id] = gate_scale.contiguous()
            up_scales[exp_id] = up_scale.contiguous()
            down_scales[exp_id] = down_scale.contiguous()

        return {
            "gate": gate_weights,
            "up": up_weights,
            "down": down_weights,
            "gate_scale": gate_scales,
            "up_scale": up_scales,
            "down_scale": down_scales,
        }

    def is_per_channel(self) -> bool:
        """Return True if using per-channel quantization, False for block-wise."""
        return self._is_per_channel


class BF16SafeTensorLoader(SafeTensorLoader):
    """Loader for native BF16 expert weights (no quantization, no scales).

    Supported formats:
    - DeepSeek style: {base}.mlp.experts.{id}.{gate,up,down}_proj.weight
    - Mixtral/MiniMax style: {base}.block_sparse_moe.experts.{id}.{w1,w3,w2}.weight
    - Mistral style: {base}.experts.{id}.{w1,w3,w2}.weight

    The format is auto-detected during initialization.
    """

    MOE_FORMATS = {
        "deepseek": ("{base}.mlp.experts", "gate_proj", "up_proj", "down_proj"),
        "mixtral": ("{base}.block_sparse_moe.experts", "w1", "w3", "w2"),
        "mistral": ("{base}.experts", "w1", "w3", "w2"),
    }

    def __init__(self, file_path: str):
        super().__init__(file_path)
        self._detected_format = None
        self._detect_format()

    def _detect_format(self):
        """Auto-detect the MoE naming format by checking tensor keys."""
        sample_keys = list(self.tensor_file_map.keys())[:1000]

        # Check for packed format first (Qwen3.5 MoE style: all experts in one 3D tensor)
        for key in sample_keys:
            if key.endswith(".mlp.experts.gate_up_proj"):
                self._detected_format = "packed"
                print("[BF16SafeTensorLoader] Detected format: packed (Qwen3.5 MoE style)")
                return

        for fmt_name, (path_tpl, gate, up, down) in self.MOE_FORMATS.items():
            for key in sample_keys:
                if ".experts." in key and f".{gate}.weight" in key:
                    if "block_sparse_moe.experts" in key and fmt_name == "mixtral":
                        self._detected_format = fmt_name
                        print(f"[BF16SafeTensorLoader] Detected format: {fmt_name}")
                        return
                    elif "mlp.experts" in key and "block_sparse_moe" not in key and fmt_name == "deepseek":
                        self._detected_format = fmt_name
                        print(f"[BF16SafeTensorLoader] Detected format: {fmt_name}")
                        return
                    elif fmt_name == "mistral" and ".mlp.experts" not in key and ".block_sparse_moe.experts" not in key:
                        self._detected_format = fmt_name
                        print(f"[BF16SafeTensorLoader] Detected format: {fmt_name}")
                        return

        self._detected_format = "deepseek"
        print("[BF16SafeTensorLoader] No MoE format detected, defaulting to: deepseek")

    def _get_experts_prefix_candidates(self, base_key: str) -> list[str]:
        """Get candidate experts prefixes based on detected format and base key variants."""
        path_tpl, _, _, _ = self.MOE_FORMATS[self._detected_format]
        candidates = [path_tpl.format(base=base_key)]

        # Some model weights (e.g., Mistral native format) do not have "model." prefix.
        if base_key.startswith("model."):
            candidates.append(path_tpl.format(base=base_key[len("model.") :]))

        return list(dict.fromkeys(candidates))

    def _get_proj_names(self):
        """Get projection names (gate, up, down) based on detected format."""
        _, gate, up, down = self.MOE_FORMATS[self._detected_format]
        return gate, up, down

    def load_experts(self, base_key: str, device: str = "cpu"):
        """Load BF16 expert weights (no scales needed)."""
        if self._detected_format == "packed":
            return self._load_experts_packed(base_key, device)

        experts_prefix_candidates = self._get_experts_prefix_candidates(base_key)
        gate_name, up_name, down_name = self._get_proj_names()

        expert_count = 0
        experts_prefix = None
        for prefix in experts_prefix_candidates:
            expert_count = 0
            while self.has_tensor(f"{prefix}.{expert_count}.{gate_name}.weight"):
                expert_count += 1
            if expert_count > 0:
                experts_prefix = prefix
                break

        if expert_count == 0 or experts_prefix is None:
            raise ValueError(f"No experts found for keys: {experts_prefix_candidates}")

        gate_weights = [None] * expert_count
        up_weights = [None] * expert_count
        down_weights = [None] * expert_count

        for exp_id in range(expert_count):
            gate_w_key = f"{experts_prefix}.{exp_id}.{gate_name}.weight"
            up_w_key = f"{experts_prefix}.{exp_id}.{up_name}.weight"
            down_w_key = f"{experts_prefix}.{exp_id}.{down_name}.weight"

            gate_weights[exp_id] = self.load_tensor(gate_w_key, device).contiguous()
            up_weights[exp_id] = self.load_tensor(up_w_key, device).contiguous()
            down_weights[exp_id] = self.load_tensor(down_w_key, device).contiguous()

        return {
            "gate": gate_weights,
            "up": up_weights,
            "down": down_weights,
        }

    def _resolve_packed_experts_prefix(self, base_key: str) -> str:
        """Resolve the experts prefix for packed format, trying fallbacks."""
        # Direct: model.layers.{N}.mlp.experts
        experts_prefix = f"{base_key}.mlp.experts"
        if self.has_tensor(f"{experts_prefix}.gate_up_proj"):
            return experts_prefix

        # VL models: model.layers.{N} -> model.language_model.layers.{N}
        parts = base_key.split(".", 1)
        if len(parts) == 2:
            alt_base = f"{parts[0]}.language_model.{parts[1]}"
            experts_prefix = f"{alt_base}.mlp.experts"
            if self.has_tensor(f"{experts_prefix}.gate_up_proj"):
                return experts_prefix

        raise ValueError(f"No packed experts found for base_key '{base_key}'.")

    def _load_experts_packed(self, base_key: str, device: str = "cpu"):
        """Load packed expert weights (Qwen3.5 MoE style).

        Packed format stores all experts in stacked 3D tensors:
        - gate_up_proj: [num_experts, 2 * intermediate_size, hidden_size]
        - down_proj:    [num_experts, hidden_size, intermediate_size]
        """
        experts_prefix = self._resolve_packed_experts_prefix(base_key)

        gate_up_key = f"{experts_prefix}.gate_up_proj"
        down_key = f"{experts_prefix}.down_proj"

        gate_up = self.load_tensor(gate_up_key, device)  # [E, 2*I, H]
        down = self.load_tensor(down_key, device)  # [E, H, I]

        mid = gate_up.shape[1] // 2
        gate_list = [gate_up[i, :mid, :].contiguous() for i in range(gate_up.shape[0])]
        up_list = [gate_up[i, mid:, :].contiguous() for i in range(gate_up.shape[0])]
        down_list = [down[i].contiguous() for i in range(down.shape[0])]

        return {
            "gate": gate_list,
            "up": up_list,
            "down": down_list,
        }


class CompressedSafeTensorLoader(SafeTensorLoader):
    """Loader for compressed SafeTensor layouts (RAWINT4 weights)."""

    @staticmethod
    def _normalize_rawint4_weight(weight_tensor, scale_tensor, shape_tensor=None, key: str = "weight_packed"):
        """Return byte-packed uint8 RAWINT4 weights expected by kt_kernel_ext."""
        if weight_tensor.dtype == torch.int32:
            # compressed-tensors pack-quantized stores 8 int4 values per int32.
            # The RAWINT4 kernels consume the same bytes as uint8, two int4 values per byte.
            rows, int32_cols = weight_tensor.shape
            weight_tensor = weight_tensor.contiguous().view(torch.uint8).view(rows, int32_cols * 4).contiguous()
        elif weight_tensor.dtype == torch.uint8:
            weight_tensor = weight_tensor.contiguous()
        else:
            raise TypeError(f"{key} must be torch.uint8 or torch.int32, got {weight_tensor.dtype}")

        if shape_tensor is None:
            return weight_tensor

        shape_values = shape_tensor.detach().cpu().tolist()
        if len(shape_values) != 2:
            raise ValueError(f"{key}.weight_shape must contain [out_features, in_features], got {shape_values}")

        out_features, in_features = (int(shape_values[0]), int(shape_values[1]))
        if out_features <= 0 or in_features <= 0:
            return weight_tensor

        if in_features % 2 != 0:
            return weight_tensor

        expected_weight_shape = (out_features, in_features // 2)
        if tuple(weight_tensor.shape) != expected_weight_shape:
            return weight_tensor

        if scale_tensor.dim() != 2 or scale_tensor.shape[0] != out_features or scale_tensor.shape[1] <= 0:
            raise ValueError(
                f"{key} scale shape {tuple(scale_tensor.shape)} is incompatible with weight_shape={shape_values}"
            )

        if in_features % int(scale_tensor.shape[1]) != 0:
            raise ValueError(
                f"{key} in_features={in_features} is not divisible by scale columns={scale_tensor.shape[1]}"
            )

        return weight_tensor

    def load_experts(self, base_key: str, device: str = "cpu"):
        """Load raw expert weights stored in compressed safetensor format."""

        experts_prefix = f"{base_key}.mlp.experts"

        expert_idx = 0
        while self.has_tensor(f"{experts_prefix}.{expert_idx}.up_proj.weight_packed"):
            expert_idx += 1

        if expert_idx == 0:
            experts_prefix = f"language_model.{base_key}.mlp.experts"
            expert_idx = 0
            while self.has_tensor(f"{experts_prefix}.{expert_idx}.up_proj.weight_packed"):
                expert_idx += 1
            if expert_idx == 0:
                raise ValueError(f"No experts found for key {experts_prefix}")

        def load_projection(proj_name: str):
            weight_entries = []
            scale_entries = []

            for exp_id in range(expert_idx):
                weight_key = f"{experts_prefix}.{exp_id}.{proj_name}_proj.weight_packed"
                scale_key = f"{experts_prefix}.{exp_id}.{proj_name}_proj.weight_scale"
                shape_key = f"{experts_prefix}.{exp_id}.{proj_name}_proj.weight_shape"

                if not self.has_tensor(weight_key):
                    raise KeyError(f"Missing tensor: {weight_key}")
                if not self.has_tensor(scale_key):
                    raise KeyError(f"Missing tensor: {scale_key}")

                weight_tensor = self.load_tensor(weight_key, device).contiguous()
                scale_tensor = self.load_tensor(scale_key, device).contiguous()
                shape_tensor = self.load_tensor(shape_key, "cpu") if self.has_tensor(shape_key) else None
                weight_tensor = self._normalize_rawint4_weight(weight_tensor, scale_tensor, shape_tensor, weight_key)

                weight_entries.append(weight_tensor)
                scale_entries.append(scale_tensor)

            return weight_entries, scale_entries

        gate_weights, gate_scales = load_projection("gate")
        up_weights, up_scales = load_projection("up")
        down_weights, down_scales = load_projection("down")

        return {
            "gate": gate_weights,
            "up": up_weights,
            "down": down_weights,
            "gate_scale": gate_scales,
            "up_scale": up_scales,
            "down_scale": down_scales,
        }


class GGUFLoader:
    """
    GGUF format loader using the official gguf library (gguf.gguf_reader.GGUFReader)

    This is a cleaner implementation compared to manual binary parsing.
    """

    def __init__(self, gguf_path: str):
        """
        Initialize GGUF loader from a file or directory

        Args:
            gguf_path: Path to a single GGUF file or a directory containing GGUF files
        """
        if not os.path.exists(gguf_path):
            raise FileNotFoundError(f"GGUF path not found: {gguf_path}")

        self.tensor_info = {}
        self.metadata = {}
        self.tensor_file_map = {}
        self.file_data_map = {}

        if os.path.isfile(gguf_path) and gguf_path.endswith(".gguf"):
            print(f"\n[GGUFLoader] Loading single GGUF file : {os.path.basename(gguf_path)}")
            self._load_single_file(gguf_path)
        elif os.path.isdir(gguf_path):
            print(f"\n[GGUFLoader] Loading GGUF files from directory: {gguf_path}")
            self._load_directory(gguf_path)
        else:
            raise ValueError(f"Path must be a .gguf file or a directory: {gguf_path}")

        print(f"[GGUFLoader] Summary:")
        print(f"  Files loaded: {len(self.file_data_map)}")
        print(f"  Total tensors: {len(self.tensor_info)}")
        print(f"  Metadata keys: {len(self.metadata)}")
        tensors = ["blk.0.ffn_up_exps.weight", "blk.0.ffn_gate_exps.weight", "blk.0.ffn_down_exps.weight"]
        for key in tensors:
            if key in self.tensor_info:
                info = self.tensor_info[key]
                print(f" {'.'.join(key.split('.')[2:-1])}, Dtype: {info['dtype'].name}")

    def _load_single_file(self, file_path: str):
        """Load a single GGUF file"""
        reader = GGUFReader(file_path)

        for key, field in reader.fields.items():
            value = field.parts[field.data[0]]
            if isinstance(value, bytes):
                value = value.decode("utf-8")
            elif isinstance(value, np.ndarray) and value.dtype == np.uint8:
                try:
                    value = bytes(value).decode("utf-8")
                except:
                    pass
            self.metadata[key] = value

        for tensor in reader.tensors:
            self.tensor_info[tensor.name] = {
                "shape": list(reversed(tensor.shape)),  # Reverse to match PyTorch order
                "dtype": tensor.tensor_type,
                "offset": tensor.data_offset,
                "n_elements": tensor.n_elements,
            }
            self.tensor_file_map[tensor.name] = file_path

        self.file_data_map[file_path] = np.memmap(file_path, mode="r")

    def _load_directory(self, dir_path: str):
        """Load all GGUF files from a directory (non-recursive)"""
        found_gguf = False

        for file in sorted(os.listdir(dir_path)):
            if file.endswith(".gguf"):
                found_gguf = True
                file_path = os.path.join(dir_path, file)
                print(f"  Loading: {file}")

                reader = GGUFReader(file_path)

                for key, field in reader.fields.items():
                    value = field.parts[field.data[0]]
                    if isinstance(value, bytes):
                        value = value.decode("utf-8")
                    elif isinstance(value, np.ndarray) and value.dtype == np.uint8:
                        try:
                            value = bytes(value).decode("utf-8")
                        except:
                            pass
                    self.metadata[key] = value

                for tensor in reader.tensors:
                    self.tensor_info[tensor.name] = {
                        "shape": list(reversed(tensor.shape)),
                        "dtype": tensor.tensor_type,
                        "offset": tensor.data_offset,
                        "n_elements": tensor.n_elements,
                    }
                    self.tensor_file_map[tensor.name] = file_path

                self.file_data_map[file_path] = np.memmap(file_path, mode="r")

        if not found_gguf:
            raise FileNotFoundError(f"No .gguf files found in directory: {dir_path}")

    def get_model_config(self, layer_idx: int = 0):
        """
        Extract model configuration from GGUF metadata and tensor shapes.

        Args:
            layer_idx: Layer index to inspect (default: 0)

        Returns:
            dict with keys: num_experts, num_experts_per_tok, hidden_size, moe_intermediate_size
        """
        config = {}

        arch = self.metadata.get("general.architecture", "unknown")

        num_experts = None
        for key_suffix in [
            "expert_count",
            "expert.count",
            "moe.expert_count",
            "expert_feed_forward_length",
        ]:
            key = f"{arch}.{key_suffix}"
            if key in self.metadata:
                val = self.metadata[key]
                num_experts = int(val[0]) if isinstance(val, (list, np.ndarray)) else int(val)
                break

        num_experts_per_tok = None
        for key_suffix in [
            "expert_used_count",
            "expert.used_count",
            "moe.num_experts_per_tok",
        ]:
            key = f"{arch}.{key_suffix}"
            if key in self.metadata:
                val = self.metadata[key]
                num_experts_per_tok = int(val[0]) if isinstance(val, (list, np.ndarray)) else int(val)
                break

        hidden_size = None
        for key_suffix in [
            "embedding_length",
            "embed_length",
            "hidden_size",
        ]:
            key = f"{arch}.{key_suffix}"
            if key in self.metadata:
                val = self.metadata[key]
                hidden_size = int(val[0]) if isinstance(val, (list, np.ndarray)) else int(val)
                break

        moe_intermediate_size = None
        for key_suffix in [
            "expert_feed_forward_length",
            "feed_forward_length",
            "ffn_length",
            "intermediate_size",
        ]:
            key = f"{arch}.{key_suffix}"
            if key in self.metadata:
                val = self.metadata[key]
                moe_intermediate_size = int(val[0]) if isinstance(val, (list, np.ndarray)) else int(val)
                break

        if any(v is None for v in [num_experts, hidden_size, moe_intermediate_size]):

            base_key = f"blk.{layer_idx}.ffn_gate_exps.weight"
            if base_key in self.tensor_info:
                gate_shape = self.tensor_info[base_key]["shape"]
                print(f"  Found tensor '{base_key}' with shape: {gate_shape}")

                if len(gate_shape) >= 3:
                    if num_experts is None:
                        num_experts = int(gate_shape[0])
                    if moe_intermediate_size is None:
                        moe_intermediate_size = int(gate_shape[1])
                    if hidden_size is None:
                        hidden_size = int(gate_shape[2])

        config = {
            "num_experts": num_experts,
            "num_experts_per_tok": num_experts_per_tok,
            "hidden_size": hidden_size,
            "moe_intermediate_size": moe_intermediate_size,
        }

        return config

    def print_metadata(self, filter_keywords=None):
        """
        Print GGUF file metadata for debugging.

        Args:
            filter_keywords: Optional list of keywords to filter metadata keys
        """
        print(f"\n[GGUFLoader] GGUF Metadata:")
        print(f"  Total metadata entries: {len(self.metadata)}")

        if filter_keywords:
            filtered = {
                k: v for k, v in self.metadata.items() if any(kw.lower() in k.lower() for kw in filter_keywords)
            }
            for k, v in sorted(filtered.items()):
                print(f"  {k}: {v}")
        else:
            for k, v in sorted(self.metadata.items()):
                print(f"  {k}: {v}")

    def has_tensor(self, name: str):
        """Check if tensor exists"""
        name = translate_name_to_gguf(name)
        return name in self.tensor_info

    def get_ggml_type(self, name: str):
        """Get GGML type of a tensor"""
        name = translate_name_to_gguf(name)
        if name not in self.tensor_info:
            raise KeyError(f"Tensor '{name}' not found in GGUF files")
        return self.tensor_info[name]["dtype"]

    def get_undequanted_tensor_and_ggml_type(self, name: str):
        """
        Get tensor data and its GGML type without dequantizing

        Args:
            name: Tensor name (in PyTorch format, will be translated to GGUF format)

        Returns:
            (data, ggml_type): Tuple of tensor data and GGML quantization type
        """
        name = translate_name_to_gguf(name)

        if name not in self.tensor_info:
            raise KeyError(f"Tensor '{name}' not found in GGUF files")

        info = self.tensor_info[name]
        file_path = self.tensor_file_map[name]
        mmap_data = self.file_data_map[file_path]

        offset = info["offset"]
        n_elements = info["n_elements"]
        ggml_type = info["dtype"]

        block_size, type_size = GGML_QUANT_SIZES[ggml_type]
        n_bytes = n_elements * type_size // block_size

        data_bytes = mmap_data[offset : offset + n_bytes]
        # Zero-copy: the returned tensor is only ever consumed as a *read-only source* by the
        # C++ MoE load_weights reshuffle (llamafile/moe.hpp memcpy SOURCE), which makes the
        # single necessary copy into its NUMA-local buffers. So view the mmap directly instead
        # of copying every layer's ~6.85GB single-threaded into anonymous RAM. The mmap stays
        # alive in GGUFLoader.file_data_map; the wrapper pins the tensors in
        # self.weights_to_keep until cpu_infer.sync() returns.
        # (np.frombuffer over the memmap slice = read-only view, no copy; torch.from_numpy
        # shares that buffer so data.data_ptr() points into the mmap. Use from_numpy, NOT
        # torch.frombuffer — the latter is redirected to NPU by torch_npu's transfer_to_npu.)
        data = torch.from_numpy(np.frombuffer(data_bytes, dtype=np.uint8))

        return data, ggml_type


class GGUFExpertLoader:
    """Zero-copy routed-expert loader for the ``AMXGGUF`` (AMX-IQ MoE) method.

    This is a thin layer on top of :class:`GGUFLoader` for the P2 AMX-IQ MoE
    (``AMX_IQ_MOE_TP``) path.  For a DeepSeek-V4.1-Flash ``UD-Q2_K_XL`` GGUF
    directory each routed-expert tensor is a 3-D tensor

        ``blk.{L}.ffn_{gate,up,down}_exps.weight``

    stored as ``(384 experts, N rows, K/block_values*block_bytes)`` bytes.  The
    C++ packer addresses every expert directly (no copy, no dequantization in
    Python), so this loader only hands back, per layer:

    * the 384 per-expert base pointers of each projection
      (``data.data_ptr() + e * expert_stride``),
    * the three GGML type ids (16/17/18/21/22/39),
    * the per-expert and per-row byte pitches,

    plus the ``torch.uint8`` view itself, which pins the GGUF mmap for as long
    as the caller keeps it (the C++ ``load_weights`` only reads the mmap once,
    during the task, so ``GGUFLoader`` may be closed after every layer that
    uses it has been loaded).

    One ``GGUFExpertLoader`` -- and therefore one ``GGUFLoader``/mmap set -- is
    cached per directory: constructing one per layer would re-scan the six
    shards (~10 s) and map another 186 GiB of address space.  ``close()`` /
    ``close_all_handles()`` releases the mapping (model reload / test sweep).
    """

    # GGML type ids of the six routed-expert formats P1/P2a support.
    IQ2_XXS = 16
    IQ2_XS = 17
    IQ3_XXS = 18
    IQ3_S = 21
    IQ2_S = 22
    MXFP4 = 39
    AMXGGUF_GGML_TYPES = frozenset({IQ2_XXS, IQ2_XS, IQ3_XXS, IQ3_S, IQ2_S, MXFP4})
    GGML_TYPE_NAMES = {
        IQ2_XXS: "IQ2_XXS",
        IQ2_XS: "IQ2_XS",
        IQ3_XXS: "IQ3_XXS",
        IQ3_S: "IQ3_S",
        IQ2_S: "IQ2_S",
        MXFP4: "MXFP4",
    }
    _PROJECTIONS = (
        ("gate", "ffn_gate_exps"),
        ("up", "ffn_up_exps"),
        ("down", "ffn_down_exps"),
    )

    # One shared loader per GGUF directory (the mmap must outlive every layer's
    # load_weights; the wrappers keep a strong reference for the whole run).
    _instances: dict = {}

    def __init__(self, gguf_path: str):
        self.gguf_path = os.path.abspath(gguf_path)
        self.loader = GGUFLoader(self.gguf_path)
        # Keep the per-layer uint8 views alive next to the mmap: their
        # ``data_ptr()`` values are what the C++ packer reads.
        self._tensor_refs: list = []
        self.closed = False

    # -- lifecycle ---------------------------------------------------------
    @classmethod
    def get(cls, gguf_path: str) -> "GGUFExpertLoader":
        """Return the process-wide loader for ``gguf_path`` (created on first use)."""
        key = os.path.abspath(gguf_path)
        inst = cls._instances.get(key)
        if inst is None:
            inst = cls(gguf_path)
            cls._instances[key] = inst
        return inst

    def close(self) -> None:
        """Close the cached GGUF loader and drop the per-layer tensor views.

        The C++ MoE reads the mmap only while ``load_weights`` runs, so this is
        only safe once every layer that should load from this file has been
        loaded (SGLang keeps the loader for the whole server lifetime).
        """
        loader = self.loader
        self.loader = None
        self._tensor_refs.clear()
        GGUFExpertLoader._instances.pop(self.gguf_path, None)
        if loader is None:
            return
        for mm in loader.file_data_map.values():
            raw = getattr(mm, "_mmap", None)
            if raw is not None:
                try:
                    raw.close()
                except (OSError, ValueError):
                    pass
        loader.file_data_map.clear()

    # The generic NativeMoEWrapper teardown calls ``close_all_handles`` on any
    # cached loader; keep the same name so ``force_release_loader`` works.
    def close_all_handles(self) -> None:
        self.close()

    # -- layer access ------------------------------------------------------
    def has_layer(self, layer_idx: int) -> bool:
        return all(
            f"blk.{layer_idx}.{key}.weight" in self.loader.tensor_info
            for _, key in self._PROJECTIONS
        )

    def load_layer(
        self,
        layer_idx: int,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
    ) -> dict:
        """Build the per-expert pointer table of one routed-expert MoE layer.

        Returns::

            {
              "layer_idx": L, "num_experts": 384,
              "gate_type": ..., "up_type": ..., "down_type": ...,
              "gate": {"ptrs": [...384 ints...], "expert_stride": ...,
                        "row_bytes": ..., "rows": N, "cols": K,
                        "ggml_type": ..., "data": uint8 view},
              "up": {...}, "down": {...},
            }

        No tensor data is copied: ``ptrs[e]`` points into the GGUF mmap and the
        ``data`` views keep those pages mapped.
        """
        if self.loader is None:
            raise RuntimeError(
                f"GGUFExpertLoader for {self.gguf_path!r} was closed; create a new one"
            )
        if num_experts <= 0:
            raise ValueError(f"num_experts must be positive, got {num_experts}")

        result: dict = {
            "layer_idx": int(layer_idx),
            "num_experts": int(num_experts),
        }
        types: dict = {}
        for proj, gguf_suffix in self._PROJECTIONS:
            name = f"blk.{layer_idx}.{gguf_suffix}.weight"
            info = self.loader.tensor_info.get(name)
            if info is None:
                raise KeyError(
                    f"GGUF layer {layer_idx}: routed-expert tensor {name!r} is "
                    f"missing from {self.gguf_path!r}"
                )
            # GGUFLoader stores the GGUF-shaped tensor reversed into torch
            # order: [num_experts, N (out rows), K (in features)].
            shape = [int(v) for v in info["shape"]]
            if len(shape) != 3:
                raise ValueError(
                    f"GGUF layer {layer_idx} {name}: expected a 3-D "
                    f"[experts, rows, k] tensor, got shape {shape}"
                )
            if proj == "down":
                rows, cols = hidden_size, intermediate_size
            else:
                rows, cols = intermediate_size, hidden_size
            if shape[0] != num_experts or shape[1] != rows or shape[2] != cols:
                raise ValueError(
                    f"GGUF layer {layer_idx} {name}: tensor shape {shape} does "
                    f"not match the model ({num_experts} experts, {rows} rows, "
                    f"{cols} k)"
                )

            data, ggml_type = self.loader.get_undequanted_tensor_and_ggml_type(name)
            type_id = int(ggml_type)
            if type_id not in self.AMXGGUF_GGML_TYPES:
                raise ValueError(
                    f"GGUF layer {layer_idx} {name}: GGML type {type_id} "
                    f"({getattr(ggml_type, 'name', ggml_type)}) is not supported "
                    f"by the AMXGGUF MoE; supported: "
                    f"{sorted(self.GGML_TYPE_NAMES.items())}"
                )
            block_values, block_bytes = GGML_QUANT_SIZES[ggml_type]
            if cols % block_values:
                raise ValueError(
                    f"GGUF layer {layer_idx} {name}: k={cols} is not a multiple "
                    f"of the GGML block size {block_values}"
                )
            row_bytes = (cols // block_values) * block_bytes
            per_expert = rows * row_bytes
            if data.numel() != num_experts * per_expert:
                raise ValueError(
                    f"GGUF layer {layer_idx} {name}: {data.numel()} bytes do not "
                    f"match {num_experts} experts x {rows} rows x {row_bytes} B"
                )
            base = data.data_ptr()
            expert_stride = data.numel() // num_experts
            ptrs = [base + e * expert_stride for e in range(num_experts)]
            result[proj] = {
                "data": data,
                "ggml_type": type_id,
                "ptrs": ptrs,
                "expert_stride": int(expert_stride),
                "row_bytes": int(row_bytes),
                "rows": int(rows),
                "cols": int(cols),
                # One on-disk GGUF block; needed to turn an intermediate
                # column offset into a byte offset inside each ``down`` row
                # (cross-process CPU-expert TP, see shard_layer_intermediate).
                "block_values": int(block_values),
                "block_bytes": int(block_bytes),
            }
            types[proj] = type_id
            self._tensor_refs.append(data)

        if types["gate"] != types["up"]:
            raise ValueError(
                f"GGUF layer {layer_idx}: gate type {types['gate']} != up type "
                f"{types['up']}; the AMX-IQ MoE bindings require gate == up"
            )
        result["gate_type"] = types["gate"]
        result["up_type"] = types["up"]
        result["down_type"] = types["down"]
        return result

    def shard_layer_intermediate(self, layer: dict, inter_off: int, inter_size: int) -> dict:
        """Restrict a ``load_layer`` pointer table to one intermediate slice.

        Cross-process CPU-expert TP (``--kt-cpu-expert-tp shard``) keeps all
        routed experts on every rank but only ``[inter_off, inter_off +
        inter_size)`` of their intermediate dimension.  The GGUF tensors are
        zero-copy, so this only rewrites the 384 per-expert base pointers:

          * gate/up are ``[experts, inter, hidden]`` row-major, so a row offset
            is ``inter_off * row_bytes`` (row pitch = one hidden row, unchanged);
          * down is ``[experts, hidden, inter]`` row-major, so a k offset is an
            *in-row byte* offset ``inter_off / block_values * block_bytes``.
            The source row pitch stays the full intermediate size; the C++
            packer receives it separately through
            ``MOEConfig.source_intermediate_size`` (a sliced pointer table
            cannot encode both the offset and the pitch).

        The returned table is a shallow copy of ``layer`` whose ``ptrs`` are
        offset; ``data``/``expert_stride``/``row_bytes`` still describe the full
        source tensor.  ``inter_off``/``inter_size`` are recorded at the top
        level for logging and for the C++ config.
        """
        if self.loader is None:
            raise RuntimeError(
                f"GGUFExpertLoader for {self.gguf_path!r} was closed; create a new one"
            )
        inter_off = int(inter_off)
        inter_size = int(inter_size)
        if inter_off < 0 or inter_size <= 0:
            raise ValueError(
                f"invalid intermediate slice [{inter_off}, {inter_off + inter_size})"
            )

        sharded = dict(layer)
        for proj in ("gate", "up"):
            meta = layer[proj]
            block_values = meta["block_values"]
            if inter_off % block_values or inter_size % block_values:
                raise ValueError(
                    f"GGUF layer {layer.get('layer_idx')} {proj}: intermediate "
                    f"slice [{inter_off}, {inter_off + inter_size}) is not a "
                    f"whole number of {block_values}-value GGUF blocks"
                )
            if inter_off + inter_size > meta["rows"]:
                raise ValueError(
                    f"GGUF layer {layer.get('layer_idx')} {proj}: slice "
                    f"[{inter_off}, {inter_off + inter_size}) exceeds the "
                    f"tensor's intermediate size {meta['rows']}"
                )
            row_bytes = meta["row_bytes"]
            sharded[proj] = {
                **meta,
                "ptrs": [p + inter_off * row_bytes for p in meta["ptrs"]],
            }

        meta = layer["down"]
        block_values = meta["block_values"]
        block_bytes = meta["block_bytes"]
        if inter_off % block_values or inter_size % block_values:
            raise ValueError(
                f"GGUF layer {layer.get('layer_idx')} down: intermediate slice "
                f"[{inter_off}, {inter_off + inter_size}) is not a whole number "
                f"of {block_values}-value GGUF blocks"
            )
        if inter_off + inter_size > meta["cols"]:
            raise ValueError(
                f"GGUF layer {layer.get('layer_idx')} down: slice "
                f"[{inter_off}, {inter_off + inter_size}) exceeds the tensor's "
                f"intermediate size {meta['cols']}"
            )
        k_byte_off = inter_off // block_values * block_bytes
        sharded["down"] = {
            **meta,
            "ptrs": [p + k_byte_off for p in meta["ptrs"]],
        }
        sharded["inter_off"] = inter_off
        sharded["inter_size"] = inter_size
        return sharded


class GPTQSafeTensorLoader(FP8SafeTensorLoader):
    """Loader for symmetric GPTQ-Int4 expert weights (qweight + scales, no qzeros).

    Only supports sym=true, desc_act=false GPTQ models.

    Tensor keys:
    - qweight: {prefix}.{id}.{proj}.qweight  (int32, packed 8x4-bit along K)
    - scales:  {prefix}.{id}.{proj}.scales    (fp16 -> converted to fp32)
    """

    def __init__(self, file_path: str):
        # Call FP8SafeTensorLoader init (which calls SafeTensorLoader init + format detection)
        super().__init__(file_path, scale_suffix="scales")
        # Verify GPTQ config
        self._verify_gptq_config(file_path)

    def _detect_format(self):
        """Override FP8 format detection to look for .qweight instead of .weight."""
        sample_keys = list(self.tensor_file_map.keys())[:2000]

        for fmt_name, (path_tpl, gate, up, down) in self.MOE_FORMATS.items():
            for key in sample_keys:
                if ".experts." in key and f".{gate}.qweight" in key:
                    if "block_sparse_moe.experts" in key and fmt_name == "mixtral":
                        self._detected_format = fmt_name
                        break
                    elif "mlp.experts" in key and "block_sparse_moe" not in key and fmt_name == "deepseek":
                        self._detected_format = fmt_name
                        # Check for VL model (language_model prefix)
                        if "language_model." in key:
                            self._is_vl_model = True
                        break
                    elif fmt_name == "mistral" and "block_sparse_moe" not in key and "mlp" not in key:
                        self._detected_format = fmt_name
                        break
            if self._detected_format is not None:
                break

        if self._detected_format is None:
            self._detected_format = "deepseek"

        vl_str = " (VL model)" if self._is_vl_model else ""
        print(f"[GPTQSafeTensorLoader] Detected format: {self._detected_format}{vl_str}")

    def _verify_gptq_config(self, file_path):
        """Check that the model uses sym=true, desc_act=false."""
        import json
        import os

        config_path = os.path.join(os.path.dirname(file_path), "config.json")
        if not os.path.exists(config_path):
            # Try parent directory
            config_path = os.path.join(file_path, "config.json")
        if os.path.exists(config_path):
            with open(config_path) as f:
                config = json.load(f)
            qc = config.get("quantization_config", {})
            if qc.get("quant_method") == "gptq":
                if qc.get("desc_act", False):
                    raise NotImplementedError(
                        "GPTQ desc_act=true is not supported. Only desc_act=false models are supported."
                    )
                if not qc.get("sym", True):
                    raise NotImplementedError(
                        "GPTQ sym=false (asymmetric) is not supported. Only sym=true models are supported."
                    )
                print(
                    f"[GPTQSafeTensorLoader] Verified: sym={qc.get('sym')}, desc_act={qc.get('desc_act')}, "
                    f"bits={qc.get('bits')}, group_size={qc.get('group_size')}"
                )

    def load_experts(self, base_key: str, device: str = "cpu"):
        """Load GPTQ expert qweight and scales.

        Returns dict with keys: gate, up, down (qweight int32), gate_scale, up_scale, down_scale (fp32).
        """
        experts_prefix_candidates = self._get_experts_prefix_candidates(base_key)
        gate_name, up_name, down_name = self._get_proj_names()

        expert_count = 0
        experts_prefix = None
        for prefix in experts_prefix_candidates:
            expert_count = 0
            while self.has_tensor(f"{prefix}.{expert_count}.{gate_name}.qweight"):
                expert_count += 1
            if expert_count > 0:
                experts_prefix = prefix
                break

        if expert_count == 0 or experts_prefix is None:
            raise ValueError(f"No GPTQ experts found for keys: {experts_prefix_candidates}")

        gate_weights = [None] * expert_count
        up_weights = [None] * expert_count
        down_weights = [None] * expert_count
        gate_scales = [None] * expert_count
        up_scales = [None] * expert_count
        down_scales = [None] * expert_count

        for exp_id in range(expert_count):
            gate_weights[exp_id] = self.load_tensor(
                f"{experts_prefix}.{exp_id}.{gate_name}.qweight", device
            ).contiguous()
            up_weights[exp_id] = self.load_tensor(f"{experts_prefix}.{exp_id}.{up_name}.qweight", device).contiguous()
            down_weights[exp_id] = self.load_tensor(
                f"{experts_prefix}.{exp_id}.{down_name}.qweight", device
            ).contiguous()

            gate_scales[exp_id] = (
                self.load_tensor(f"{experts_prefix}.{exp_id}.{gate_name}.scales", device).float().contiguous()
            )
            up_scales[exp_id] = (
                self.load_tensor(f"{experts_prefix}.{exp_id}.{up_name}.scales", device).float().contiguous()
            )
            down_scales[exp_id] = (
                self.load_tensor(f"{experts_prefix}.{exp_id}.{down_name}.scales", device).float().contiguous()
            )

        print(f"[GPTQSafeTensorLoader] Loaded {expert_count} experts from {experts_prefix}")
        return {
            "gate": gate_weights,
            "up": up_weights,
            "down": down_weights,
            "gate_scale": gate_scales,
            "up_scale": up_scales,
            "down_scale": down_scales,
        }


class MXFP4SafeTensorLoader(SafeTensorLoader):
    """Loader for native MXFP4 expert weights (DeepSeek-V4-Flash format).

    Per expert layout:
      {base}.ffn.experts.{i}.w1.weight  I8       [N, K/2]   nibble-packed E2M1 (gate)
      {base}.ffn.experts.{i}.w1.scale   F8_E8M0  [N, K/32]  ue8m0 group scale
      {base}.ffn.experts.{i}.w3.{weight,scale}              up
      {base}.ffn.experts.{i}.w2.{weight,scale}              down

    V4 ckpt keys are not prefixed with ``model.``; we also probe the stripped form so
    callers can keep passing ``base_key="model.layers.{L}"``. ue8m0 → bf16 is a lossless
    bit shift (both have an 8-bit exponent and zero mantissa for ue8m0), and the AMX
    FP4 backend already consumes bf16 scales.
    """

    EXPERTS_PATH_TPL = "{base}.ffn.experts"
    PROJ_NAMES = ("w1", "w3", "w2")  # (gate, up, down)

    def _experts_prefix_candidates(self, base_key: str) -> list[str]:
        candidates = [self.EXPERTS_PATH_TPL.format(base=base_key)]
        if base_key.startswith("model."):
            candidates.append(self.EXPERTS_PATH_TPL.format(base=base_key[len("model.") :]))
        return list(dict.fromkeys(candidates))

    @staticmethod
    def _ue8m0_to_bf16(scale_t: torch.Tensor, *, reject_non_finite: bool = False) -> torch.Tensor:
        if reject_non_finite:
            valid_dtypes = {torch.uint8}
            native_ue8m0 = getattr(torch, "float8_e8m0fnu", None)
            if native_ue8m0 is not None:
                valid_dtypes.add(native_ue8m0)
            if scale_t.dtype not in valid_dtypes:
                raise TypeError("MXFP4 SFT requires raw uint8/float8_e8m0fnu scales, " f"got {scale_t.dtype}")
        if scale_t.dtype != torch.uint8:
            scale_t = scale_t.view(torch.uint8)
        if reject_non_finite and torch.any(scale_t == 0xFF).item():
            raise ValueError(
                "MXFP4 SFT rejects reserved UE8M0 scale 0xff because it " "would decode to a non-finite BF16 value"
            )
        # BF16 normal exponent bits reproduce UE8M0 codes 1..254 exactly.
        # UE8M0 code 0 is 2^-127, represented by BF16 subnormal bits 0x0040.
        # Build through int32 because torch CPU has no lshift kernel for uint16.
        scale_i32 = scale_t.to(torch.int32)
        bf16_bits = scale_i32 << 7
        bf16_bits = torch.where(scale_i32 == 0, 0x0040, bf16_bits)
        return bf16_bits.to(torch.int16).view(torch.bfloat16).contiguous()

    def load_experts(
        self,
        base_key: str,
        device: str = "cpu",
        *,
        reject_non_finite_scales: bool = False,
    ):
        gate_name, up_name, down_name = self.PROJ_NAMES
        prefix = None
        expert_count = 0
        for cand in self._experts_prefix_candidates(base_key):
            expert_count = 0
            while self.has_tensor(f"{cand}.{expert_count}.{gate_name}.weight"):
                expert_count += 1
            if expert_count > 0:
                prefix = cand
                break
        if prefix is None:
            raise ValueError(f"No MXFP4 experts found under any of: {self._experts_prefix_candidates(base_key)}")

        gate_weights = [None] * expert_count
        up_weights = [None] * expert_count
        down_weights = [None] * expert_count
        gate_scales = [None] * expert_count
        up_scales = [None] * expert_count
        down_scales = [None] * expert_count

        for exp_id in range(expert_count):
            for proj, dst in (
                (gate_name, gate_weights),
                (up_name, up_weights),
                (down_name, down_weights),
            ):
                w = self.load_tensor(f"{prefix}.{exp_id}.{proj}.weight", device).contiguous()
                if w.dtype != torch.uint8:
                    w = w.view(torch.uint8)
                dst[exp_id] = w

            for proj, dst in (
                (gate_name, gate_scales),
                (up_name, up_scales),
                (down_name, down_scales),
            ):
                s = self.load_tensor(f"{prefix}.{exp_id}.{proj}.scale", device)
                dst[exp_id] = self._ue8m0_to_bf16(s, reject_non_finite=reject_non_finite_scales)

        print(f"[MXFP4SafeTensorLoader] Loaded {expert_count} experts from {prefix}")
        return {
            "gate": gate_weights,
            "up": up_weights,
            "down": down_weights,
            "gate_scale": gate_scales,
            "up_scale": up_scales,
            "down_scale": down_scales,
        }


class NVFP4SafeTensorLoader(SafeTensorLoader):
    """Loader for ModelOpt NVFP4 expert weights (W4A16_NVFP4, group_size 16).

    Per expert layout (compressed-tensors / ModelOpt naming):
      {base}.mlp.experts.{i}.gate_proj.weight          U8        [N, K/2]   nibble-packed E2M1
      {base}.mlp.experts.{i}.gate_proj.weight_scale    F8_E4M3   [N, K/16]  per-block scale
      {base}.mlp.experts.{i}.gate_proj.weight_scale_2  F32       scalar     per-tensor global
      {base}.mlp.experts.{i}.{up_proj,down_proj}.{weight,weight_scale,weight_scale_2}

    NVFP4 shares MXFP4's E2M1 codepoints and low-nibble-first packing, so the
    weight bytes go to the FP4 kernel untouched; only the scale encoding differs.
    The kernel consumes one FP32-valued scale per k-group, so both levels are
    folded here into a single bf16 tensor:

        scale[n, g] = float(e4m3(weight_scale[n, g])) * weight_scale_2

    bf16 is lossy for E4M3 products (8 mantissa bits down to 7), which is what
    the kernel's own group-32 MXFP4 path already accepts; measured against a
    float64 dequant of the same bytes the end-to-end error is bf16-rounding
    only (cosine 0.999993 on Ornith-1.5-35B-A3B-NVFP4).
    """

    EXPERTS_PATH_TPL = "{base}.mlp.experts"
    PROJ_NAMES = ("gate_proj", "up_proj", "down_proj")

    def _experts_prefix_candidates(self, base_key: str) -> list[str]:
        candidates = [self.EXPERTS_PATH_TPL.format(base=base_key)]
        for strip in ("model.language_model.", "language_model.model.", "language_model.", "model."):
            if base_key.startswith(strip):
                candidates.append(self.EXPERTS_PATH_TPL.format(base=base_key[len(strip) :]))
        # ModelOpt checkpoints for multimodal Qwen3.5-MoE nest under
        # model.language_model.layers.{L}; callers may pass either form.
        if not base_key.startswith("model.language_model."):
            for pre in ("model.language_model.", "language_model.model."):
                if base_key.startswith("model."):
                    candidates.append(self.EXPERTS_PATH_TPL.format(base=pre + base_key[len("model.") :]))
        return list(dict.fromkeys(candidates))

    @staticmethod
    def _fold_scales_to_bf16(block_scale: torch.Tensor, global_scale: torch.Tensor) -> torch.Tensor:
        """e4m3 block scale x per-tensor f32 global -> bf16 [N, K/16]."""
        s = block_scale.to(torch.float32) * global_scale.to(torch.float32).reshape(())
        return s.to(torch.bfloat16).contiguous()

    def load_experts(self, base_key: str, device: str = "cpu"):
        gate_name, up_name, down_name = self.PROJ_NAMES
        prefix = None
        expert_count = 0
        for cand in self._experts_prefix_candidates(base_key):
            expert_count = 0
            while self.has_tensor(f"{cand}.{expert_count}.{gate_name}.weight"):
                expert_count += 1
            if expert_count > 0:
                prefix = cand
                break
        if prefix is None:
            raise ValueError(f"No NVFP4 experts found under any of: {self._experts_prefix_candidates(base_key)}")

        gate_weights = [None] * expert_count
        up_weights = [None] * expert_count
        down_weights = [None] * expert_count
        gate_scales = [None] * expert_count
        up_scales = [None] * expert_count
        down_scales = [None] * expert_count

        for exp_id in range(expert_count):
            for proj, wdst, sdst in (
                (gate_name, gate_weights, gate_scales),
                (up_name, up_weights, up_scales),
                (down_name, down_weights, down_scales),
            ):
                w = self.load_tensor(f"{prefix}.{exp_id}.{proj}.weight", device).contiguous()
                if w.dtype != torch.uint8:
                    w = w.view(torch.uint8)
                wdst[exp_id] = w

                bs = self.load_tensor(f"{prefix}.{exp_id}.{proj}.weight_scale", device)
                gs = self.load_tensor(f"{prefix}.{exp_id}.{proj}.weight_scale_2", device)
                sdst[exp_id] = self._fold_scales_to_bf16(bs, gs)

        print(f"[NVFP4SafeTensorLoader] Loaded {expert_count} experts from {prefix}")
        return {
            "gate": gate_weights,
            "up": up_weights,
            "down": down_weights,
            "gate_scale": gate_scales,
            "up_scale": up_scales,
            "down_scale": down_scales,
        }


class MXFP8SafeTensorLoader(SafeTensorLoader):
    """Loader for native MXFP8 expert weights (MiniMax M3 Preview format).

    Per expert layout:
      {base}.block_sparse_moe.experts.{i}.w1.weight            F8_E4M3  [N, K]     gate
      {base}.block_sparse_moe.experts.{i}.w1.weight_scale_inv  U8       [N, K/32]  ue8m0
      {base}.block_sparse_moe.experts.{i}.w3.{weight,weight_scale_inv}             up
      {base}.block_sparse_moe.experts.{i}.w2.{weight,weight_scale_inv}             down

    M3 keys are prefixed with ``language_model.model.layers.{L}``; we also probe
    the stripped form. Scales stay as uint8 — the C++ kernel converts ue8m0→FP32
    via bit-shift during load_weights.
    """

    EXPERTS_PATH_TPL = "{base}.block_sparse_moe.experts"
    PROJ_NAMES = ("w1", "w3", "w2")  # (gate, up, down)

    def _experts_prefix_candidates(self, base_key: str) -> list[str]:
        candidates = [self.EXPERTS_PATH_TPL.format(base=base_key)]
        for strip in ("language_model.model.", "language_model.", "model."):
            if base_key.startswith(strip):
                candidates.append(self.EXPERTS_PATH_TPL.format(base=base_key[len(strip) :]))
        return list(dict.fromkeys(candidates))

    def load_experts(self, base_key: str, device: str = "cpu"):
        gate_name, up_name, down_name = self.PROJ_NAMES
        prefix = None
        expert_count = 0
        for cand in self._experts_prefix_candidates(base_key):
            expert_count = 0
            while self.has_tensor(f"{cand}.{expert_count}.{gate_name}.weight"):
                expert_count += 1
            if expert_count > 0:
                prefix = cand
                break
        if prefix is None:
            raise ValueError(f"No MXFP8 experts found under any of: {self._experts_prefix_candidates(base_key)}")

        gate_weights = [None] * expert_count
        up_weights = [None] * expert_count
        down_weights = [None] * expert_count
        gate_scales = [None] * expert_count
        up_scales = [None] * expert_count
        down_scales = [None] * expert_count

        for exp_id in range(expert_count):
            for proj, dst in (
                (gate_name, gate_weights),
                (up_name, up_weights),
                (down_name, down_weights),
            ):
                w = self.load_tensor(f"{prefix}.{exp_id}.{proj}.weight", device).contiguous()
                if w.dtype != torch.uint8:
                    w = w.view(torch.uint8)
                dst[exp_id] = w

            for proj, dst in (
                (gate_name, gate_scales),
                (up_name, up_scales),
                (down_name, down_scales),
            ):
                s = self.load_tensor(f"{prefix}.{exp_id}.{proj}.weight_scale_inv", device).contiguous()
                if s.dtype != torch.uint8:
                    s = s.view(torch.uint8)
                dst[exp_id] = s

        print(f"[MXFP8SafeTensorLoader] Loaded {expert_count} experts from {prefix}")
        return {
            "gate": gate_weights,
            "up": up_weights,
            "down": down_weights,
            "gate_scale": gate_scales,
            "up_scale": up_scales,
            "down_scale": down_scales,
        }
