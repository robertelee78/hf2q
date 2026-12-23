"""Still-image CPU oracle, T image_processing_inkling2 + vision_utils + modeling_inkling2."""
import torch
import torch.nn.functional as fn

from .common import Weights, bf, record


def pixels(image):
    if image.dtype != torch.uint8 or image.ndim != 3 or image.shape[2] not in (3, 4) or not image.numel():
        raise ValueError('expected nonempty RGB or RGBA byte image')
    h, w, channels = image.shape
    if channels == 4:
        y = torch.arange(h)[:, None] // 8
        x = torch.arange(w) // 8
        bg = torch.where((x + y) % 2 == 0, 204, 153).unsqueeze(-1)
        a = image[:, :, 3:].int()
        image = (image[:, :, :3].int() * a + bg * (255 - a) + 127) // 255
    rows, cols = (h + 39) // 40, (w + 39) // 40
    raw = fn.pad(image.float(), (0, 0, 0, cols * 40 - w, 0, rows * 40 - h), value=-1)
    # T fuses both 0.5 statistics with the reciprocal rescale factor.
    normalized = (raw - 127.5) / 127.5
    blocks = normalized.view(rows, 40, cols, 40, 3).transpose(1, 2).reshape(-1, 40, 40, 3)
    return blocks, (1, rows, cols)


def positions(rows, cols):
    grid = torch.cartesian_prod(torch.arange(2 * rows), torch.arange(2 * cols))
    return grid.view(rows, 2, cols, 2, 2).transpose(1, 2).reshape(-1, 2)


def interpolate(table, pos, rows, cols):
    # Coordinates are native patches, not merged language tokens.
    src = ((pos + .5) * 32) / torch.tensor([2 * rows, 2 * cols]) - .5
    base = src.floor()
    delta = src - base
    offsets = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]])
    index = (base.long()[:, None] + offsets).clamp(0, 31)
    taps = table[index[..., 0] * 32 + index[..., 1]]
    weights = (1 - abs(delta[:, None] - offsets)).prod(-1)
    return (weights[..., None] * taps).sum(1)


def rotate(x, pos):
    d = x.shape[-1] // 2
    freq = 1 / (10000 ** (torch.arange(0, d, 2).float() / d))
    angle = (pos.flip(1)[..., None] * freq).flatten(1)[:, None]
    a, b = x[..., ::2], x[..., 1::2]
    c, s = angle.cos(), angle.sin()
    return bf(torch.stack((a * c - b * s, b * c + a * s), -1).flatten(-2))


def layer_norm(w, key, x):
    dim = x.shape[-1]
    return bf(fn.layer_norm(x, (dim,), w(key + '.gain', dim, base=1, scale=.1),
                            w(key + '.bias', dim, scale=.1), 1e-5))


def tower(image, tape, path, *, real=False):
    width, heads, output, layers = (1024, 16, 2304, 1) if real else (32, 4, 32, 23)
    w = Weights('vision')
    blocks, grid = pixels(image)
    _, rows, cols = grid
    flat = bf(blocks).view(-1, 2, 20, 2, 20, 3).transpose(2, 3).reshape(-1, 1200)
    patches = w.linear('patch', flat, width)
    pos = positions(rows, cols)
    learned = bf(interpolate(w('position', 1024, width, scale=.2), pos, rows, cols))
    cls = bf(w('cls', width, scale=1) + w('cls_pos', width, scale=.2))
    pos = fn.pad(pos + 1, (0, 0, 1, 0))
    x = layer_norm(w, 'pre', torch.cat((cls[None], bf(patches + learned))))
    record(tape, path, grid=grid, pixels=blocks, patch=patches, learned=learned, cls=cls, position=pos, pre=x)
    # Run each image independently. The class participates in attention but not merge.
    for i in range(layers):
        layer = Weights(f'vision{i}')
        z = layer_norm(layer, 'before', x)
        q, k, v = [layer.linear(key, z, width, bias=True).view(len(z), heads, -1) for key in 'qkv']
        q, k = rotate(q, pos), rotate(k, pos)
        scores = bf(q.transpose(0, 1) @ k.permute(1, 2, 0))
        prob = bf(torch.softmax(bf(scores * (width // heads) ** -.5), -1))
        attn = bf(prob @ v.transpose(0, 1)).transpose(0, 1).reshape(len(z), width)
        out = layer.linear('o', attn, width, bias=True)
        x = bf(x + bf(layer('lambda1', width, base=.2) * out))
        mlp = layer.linear('fc1', layer_norm(layer, 'after', x), 4 * width, bias=True)
        mlp = layer.linear('fc2', bf(fn.gelu(mlp)), width, bias=True)
        x = bf(x + bf(layer('lambda2', width, base=.2) * mlp))
        record(tape, f'{path}/layer{i}', query=q, key=k, attention=attn, output=x)
    merged = x[1:].reshape(-1, width * 4)
    soft = w.linear('out', bf(fn.gelu(w.linear('in', merged, width * 4))), output)
    record(tape, path, merged=merged, soft=soft)
    return soft


def splice(ids, embeddings, images):
    """One trusted placeholder per image before expansion; controls remain in the text stream."""
    if len(ids) != len(embeddings) or ids.count(200054) != len(images) or ids.count(200005) != len(images):
        raise ValueError('image/placeholder count')
    result, expanded = [], []
    next_image = iter(images)
    for i, token in enumerate(ids):
        if token == 200054:
            if i == 0 or ids[i - 1:i + 2] != [200005, 200054, 200010]:
                raise ValueError('untrusted image placeholder')
            soft = next(next_image)
            if not len(soft) or soft.shape[1:] != embeddings.shape[1:]:
                raise ValueError('bad soft tokens')
            result.append(soft)
            expanded.extend([token] * len(soft))
        else:
            result.append(embeddings[i:i + 1])
            expanded.append(token)
    return expanded, torch.cat(result)


def examples(tape, real=False):
    # Unequal native grids, partial alpha and distinct colors across subpatch boundaries.
    rgba = torch.arange(41 * 83 * 4).view(41, 83, 4).byte()
    rgb = torch.tensor([[[213, 9, 72]]], dtype=torch.uint8)
    if real:
        tower(rgba, tape, 'realVision', real=True)
        return
    images = [tower(img, tape, f'image{i}') for i, img in enumerate([rgba, rgb])]
    ids = [200000, 200004, 23, 200010, 200000, 200005, 200054, 200010,
           200003, 1539, 200005, 200054, 200010, 200000, 200004, 42, 200010]
    text = Weights('splice')('input', len(ids), 32)
    ids, result = splice(ids, text, images)
    record(tape, 'splice', ids=ids, positions=torch.arange(8190, 8190 + len(ids)), embeddings=result)
