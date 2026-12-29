"""Memory-mapped Medium G32 weights, expanded only for the current decoder layer."""
from pathlib import Path

import torch
from safetensors import safe_open

from hip_ops import unpack32


class Rows:
    def __init__(self, path: Path, width: int):
        self.width = width
        stride = width // 4 + width // 16
        if path.stat().st_size != 262144 * stride * 2:
            raise ValueError(f'Unexpected embedding table size: {path}')
        self.table = torch.from_file(str(path), size=262144 * stride, dtype=torch.int16).view(-1, stride)

    def __call__(self, ids):
        rows = self.table.index_select(0, ids).cuda()
        return unpack32(rows, self.width)


class Layer:
    def __init__(self, entries):
        self.small = {}
        self.matrices = []
        codes, scales, biases = [], [], []
        offset = 0
        for name, value in entries.items():
            if value.dtype != torch.uint32:
                if not name.endswith(('.scales', '.biases')):
                    self.small[name.removesuffix('.weight')] = value.cuda()
                continue
            key = name.removesuffix('.weight')
            height, words = value.shape
            scale, bias = entries[key + '.scales'], entries[key + '.biases']
            if scale.shape != (height, words // 4) or bias.shape != scale.shape:
                raise ValueError(f'Invalid G32 tensor: {key}')
            codes.append(value.view(torch.int16).flatten())
            scales.append(scale.view(torch.int16).flatten())
            biases.append(bias.view(torch.int16).flatten())
            count = height * words * 8
            self.matrices.append((key, offset, offset + count, height))
            offset += count
        self.width = offset
        self.host = torch.cat(codes + scales + biases).view(1, -1)
        self.data = None

    def weights(self):
        if self.data is None:
            self.data = self.host.cuda(non_blocking=True)
        dense = unpack32(self.data, self.width).view(-1)
        return self.small | {name: dense[a:b].view(rows, -1) for name, a, b, rows in self.matrices}


def load(folder: Path):
    root = folder.parent / 'medium-g32'
    shared = {}
    layers = [{} for _ in range(15)]
    with safe_open(root / 'model.safetensors', framework='pt') as source:
        for key in source.keys():
            if key.startswith('layers.'):
                _, idx, name = key.split('.', 2)
                layers[int(idx)][name] = source.get_tensor(key)
            else:
                shared[key] = source.get_tensor(key)
        inputs = Layer(shared).weights()
        blocks = [Layer(layer) for layer in layers]
    inputs['embed_tokens'] = Rows(root / 'embed_tokens.weight', 1536)
    inputs['embed_tokens_per_layer'] = Rows(root / 'embed_tokens_per_layer.weight', 3584)
    return inputs, blocks
