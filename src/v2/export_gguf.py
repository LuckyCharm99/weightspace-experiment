#!/usr/bin/env python3
"""Export base model + expert bundles to GGUF format for plug-and-play distribution.

Writes:
  outputs/base_model.gguf        — frozen base (MiniFlashNextLM, F32)
  outputs/expert_<domain>.gguf   — each expert bundle (MiniFlashNextExpert, F32)

GGUF v3 container; custom architecture metadata; loadable with the provided loader.
"""
import struct, os, json
import numpy as np
import torch

GGUF_MAGIC = b'GGUF'
GGUF_VERSION = 3
GGML_F32 = 0
GGML_F16 = 1
ALIGN = 32

# Metadata value type IDs (GGUF spec)
META_TYPE = {
    'uint8': 0, 'int8': 1, 'uint16': 2, 'int16': 3, 'uint32': 4, 'int32': 5,
    'float32': 6, 'bool': 7, 'string': 8, 'uint64': 10, 'int64': 11, 'float64': 12
}

def _pack_value(f, value):
    """Write a metadata value with its type tag."""
    if isinstance(value, str):
        f.write(struct.pack('<I', META_TYPE['string']))
        vb = value.encode('utf-8')
        f.write(struct.pack('<Q', len(vb)))
        f.write(vb)
    elif isinstance(value, bool):
        f.write(struct.pack('<I', META_TYPE['bool']))
        f.write(struct.pack('<?', value))
    elif isinstance(value, int):
        if -(2**31) <= value < 2**31:
            f.write(struct.pack('<I', META_TYPE['int32']))
            f.write(struct.pack('<i', value))
        else:
            f.write(struct.pack('<I', META_TYPE['int64']))
            f.write(struct.pack('<q', value))
    elif isinstance(value, float):
        f.write(struct.pack('<I', META_TYPE['float32']))
        f.write(struct.pack('<f', value))
    else:
        raise ValueError(f"Unsupported metadata type: {type(value)}")

def write_gguf(path, tensors_dict, metadata_dict, dtype='f32'):
    """Write tensors + metadata to a GGUF v3 file. Returns file size."""
    ggml_type = GGML_F32 if dtype == 'f32' else GGML_F16
    np_dtype = np.float32 if dtype == 'f32' else np.float16

    # Convert tensors
    tensors = {}
    for name, tensor in tensors_dict.items():
        if isinstance(tensor, torch.Tensor):
            arr = tensor.detach().cpu().contiguous().numpy()
        else:
            arr = np.ascontiguousarray(tensor)
        tensors[name] = arr.astype(np_dtype)

    # Compute tensor data layout (aligned)
    offset = 0
    tensor_infos = []
    tensor_data = bytearray()
    for name, arr in tensors.items():
        if offset % ALIGN != 0:
            pad = ALIGN - (offset % ALIGN)
            tensor_data.extend(b'\x00' * pad)
            offset += pad
        tensor_infos.append({'name': name, 'dims': list(arr.shape),
                             'type': ggml_type, 'offset': offset})
        data_bytes = arr.tobytes()
        tensor_data.extend(data_bytes)
        offset += len(data_bytes)

    with open(path, 'wb') as f:
        # Header
        f.write(GGUF_MAGIC)
        f.write(struct.pack('<I', GGUF_VERSION))
        f.write(struct.pack('<Q', len(tensor_infos)))
        f.write(struct.pack('<Q', len(metadata_dict)))
        # Metadata
        for key, value in metadata_dict.items():
            kb = key.encode('utf-8')
            f.write(struct.pack('<Q', len(kb)))
            f.write(kb)
            _pack_value(f, value)
        # Tensor info
        for info in tensor_infos:
            nb = info['name'].encode('utf-8')
            f.write(struct.pack('<Q', len(nb)))
            f.write(nb)
            f.write(struct.pack('<I', len(info['dims'])))
            for dim in info['dims']:
                f.write(struct.pack('<Q', dim))
            f.write(struct.pack('<I', info['type']))
            f.write(struct.pack('<Q', info['offset']))
        # Align after tensor info
        pos = f.tell()
        if pos % ALIGN != 0:
            f.write(b'\x00' * (ALIGN - (pos % ALIGN)))
        # Tensor data
        f.write(bytes(tensor_data))

    file_size = os.path.getsize(path)
    n_params = sum(arr.size for arr in tensors.values())
    print(f"  {os.path.basename(path)}: {file_size/1024/1024:.1f} MB, "
          f"{len(tensor_infos)} tensors, {n_params/1e6:.1f}M params", flush=True)
    return file_size

def read_gguf(path):
    """Read a GGUF v3 file. Returns (tensors_dict, metadata_dict)."""
    with open(path, 'rb') as f:
        magic = f.read(4)
        assert magic == GGUF_MAGIC, f"Not GGUF: {magic}"
        version = struct.unpack('<I', f.read(4))[0]
        assert version == 3, f"Unsupported GGUF version: {version}"
        tensor_count = struct.unpack('<Q', f.read(8))[0]
        metadata_count = struct.unpack('<Q', f.read(8))[0]

        metadata = {}
        for _ in range(metadata_count):
            key_len = struct.unpack('<Q', f.read(8))[0]
            key = f.read(key_len).decode('utf-8')
            vtype = struct.unpack('<I', f.read(4))[0]
            if vtype == META_TYPE['string']:
                vlen = struct.unpack('<Q', f.read(8))[0]
                value = f.read(vlen).decode('utf-8')
            elif vtype == META_TYPE['int32']:
                value = struct.unpack('<i', f.read(4))[0]
            elif vtype == META_TYPE['int64']:
                value = struct.unpack('<q', f.read(8))[0]
            elif vtype == META_TYPE['float32']:
                value = struct.unpack('<f', f.read(4))[0]
            elif vtype == META_TYPE['bool']:
                value = struct.unpack('<?', f.read(1))[0]
            else:
                raise ValueError(f"Unsupported metadata type: {vtype}")
            metadata[key] = value

        tensor_infos = []
        for _ in range(tensor_count):
            name_len = struct.unpack('<Q', f.read(8))[0]
            name = f.read(name_len).decode('utf-8')
            n_dims = struct.unpack('<I', f.read(4))[0]
            dims = [struct.unpack('<Q', f.read(8))[0] for _ in range(n_dims)]
            ggml_type = struct.unpack('<I', f.read(4))[0]
            offset = struct.unpack('<Q', f.read(8))[0]
            tensor_infos.append({'name': name, 'dims': dims, 'type': ggml_type, 'offset': offset})

        # Align
        pos = f.tell()
        if pos % ALIGN != 0:
            f.read(ALIGN - (pos % ALIGN))
        data_start = f.tell()

        tensors = {}
        for info in tensor_infos:
            f.seek(data_start + info['offset'])
            shape = tuple(info['dims'])
            if info['type'] == GGML_F32:
                count = int(np.prod(shape)) if shape else 1
                arr = np.frombuffer(f.read(count * 4), dtype=np.float32)
            elif info['type'] == GGML_F16:
                count = int(np.prod(shape)) if shape else 1
                arr = np.frombuffer(f.read(count * 2), dtype=np.float16).astype(np.float32)
            else:
                raise ValueError(f"Unsupported tensor type: {info['type']}")
            tensors[info['name']] = torch.from_numpy(arr.reshape(shape))

    return tensors, metadata

def export_all():
    """Export base + all expert bundles to GGUF."""
    print("=" * 60)
    print("GGUF EXPORT: base + experts as plug-and-play modules")
    print("=" * 60, flush=True)

    ckpt = torch.load("outputs/ckpt_base.pt", map_location="cpu", weights_only=False)
    config = ckpt["config"]
    base_state = ckpt["model"]

    base_meta = {
        "general.architecture": "MiniFlashNextLM",
        "MiniFlashNextLM.hidden_dim": config["hidden_dim"],
        "MiniFlashNextLM.num_layers": config["num_layers"],
        "MiniFlashNextLM.num_heads": config["num_heads"],
        "MiniFlashNextLM.head_dim": config["head_dim"],
        "MiniFlashNextLM.num_experts": config["num_experts"],
        "MiniFlashNextLM.intermediate_dim": config["intermediate_dim"],
        "MiniFlashNextLM.vocab_size": config["vocab_size"],
        "MiniFlashNextLM.top_k": config["top_k"],
        "MiniFlashNextLM.bottleneck_rank": config["bottleneck_rank"],
        "MiniFlashNextLM.tokenizer": "Qwen/Qwen2.5-Coder-1.5B",
        "MiniFlashNextLM.training_step": ckpt.get("step", 0),
        "MiniFlashNextLM.description": "Frozen base, 196.5M params, FineWeb-Edu 245M tokens",
    }
    print("\nBase model:", flush=True)
    write_gguf("outputs/base_model.gguf", base_state, base_meta, dtype='f32')

    # Verify round-trip
    print("\n  Round-trip verification:", flush=True)
    loaded_tensors, loaded_meta = read_gguf("outputs/base_model.gguf")
    n_match, n_total, max_diff = 0, 0, 0.0
    for name, orig_tensor in base_state.items():
        if name in loaded_tensors:
            n_total += 1
            diff = (orig_tensor.float() - loaded_tensors[name].float()).abs().max().item()
            max_diff = max(max_diff, diff)
            if diff == 0.0:
                n_match += 1
    print(f"    {n_match}/{n_total} tensors bit-exact, max_diff={max_diff:.2e}", flush=True)

    # Export experts
    domains = ["math", "code", "sql", "regex", "chess", "logics", "units"]
    print("\nExpert bundles:", flush=True)
    exported = []
    for domain in domains:
        expert_path = f"outputs/expert_{domain}.pt"
        if not os.path.exists(expert_path):
            print(f"  Skipping {domain} (not found)", flush=True)
            continue
        saved = torch.load(expert_path, map_location="cpu", weights_only=False)
        bundle_dict = saved["bundle"]

        expert_meta = {
            "general.architecture": "MiniFlashNextExpert",
            "expert.domain": domain,
            "expert.num_layers": config["num_layers"],
            "expert.hidden_dim": config["hidden_dim"],
            "expert.intermediate_dim": config["intermediate_dim"],
            "expert.training_steps": saved.get("steps", 0),
            "expert.description": f"Swappable side-expert bundle for {domain} domain",
        }
        write_gguf(f"outputs/expert_{domain}.gguf", bundle_dict, expert_meta, dtype='f32')
        exported.append(domain)

        # Round-trip verify
        loaded_b, _ = read_gguf(f"outputs/expert_{domain}.gguf")
        n_match, max_diff = 0, 0.0
        for name, orig_tensor in bundle_dict.items():
            if name in loaded_b:
                diff = (orig_tensor.float() - loaded_b[name].float()).abs().max().item()
                max_diff = max(max_diff, diff)
                if diff == 0.0:
                    n_match += 1
        print(f"    {domain}: {n_match}/{len(bundle_dict)} bit-exact, max_diff={max_diff:.2e}", flush=True)

    # Summary
    print(f"\n{'='*60}")
    print(f"GGUF EXPORT COMPLETE")
    print(f"  Base: outputs/base_model.gguf")
    for d in exported:
        print(f"  Expert: outputs/expert_{d}.gguf")
    print(f"\nPlug-and-play usage:")
    print(f"  1. Download base_model.gguf + expert_<domain>.gguf")
    print(f"  2. Load with the provided loader (read_gguf + architecture)")
    print(f"  3. Assemble: model.base.load_state_dict(base_tensors)")
    print(f"                model.bundle.load_state_dict(expert_tensors)")
    print(f"GGUF_DONE", flush=True)

if __name__ == "__main__":
    export_all()
