"""Huecos exactos, conexos por lado; zonas TEST+BUFFER no se tocan."""
from heapq import heappop, heappush
import numpy as np
from .geography import land_buffer


def touching(ids):
    """Eight-neighbor adjacency with periodic longitude."""
    a = np.zeros((360, 720), bool)
    ids = np.asarray(list(ids), int)
    a[ids // 720, ids % 720] = True
    out = a.copy()
    for dr in [-1, 0, 1]:
        shifted = np.roll(a, dr, axis=0)
        if dr == 1:
            shifted[0] = False
        elif dr == -1:
            shifted[-1] = False
        for dc in [-1, 0, 1]:
            out |= np.roll(shifted, dc, axis=1)
    return out.ravel()


def connected_gaps(pixels, graph, n_gaps, pixels_per_gap, buffer_pixels, seed):
    if n_gaps * pixels_per_gap > len(pixels):
        raise ValueError("Requested gaps exceed available pixels")
    rng = np.random.default_rng(seed)
    eligible = set(pixels.pixel_id.astype(int))
    forbidden = np.zeros(259200, bool)
    latitude = pixels.set_index("pixel_id").latitude
    gaps = []
    buffers = []
    # Explicit search limit; exhausting it does not prove global infeasibility.
    attempts = min(len(pixels), max(1000, n_gaps * 200))
    for start in rng.permutation(sorted(eligible))[:attempts]:
        start = int(start)
        if forbidden[start]:
            continue
        r0, c0 = divmod(start, 720)
        scale = max(.15, float(np.cos(np.deg2rad(latitude.at[start]))))
        queue = [(0., start)]
        seen = {start}
        patch = []
        while queue and len(patch) < pixels_per_gap:
            _, p = heappop(queue)
            patch.append(p)
            rp, cp = divmod(p, 720)
            for q in graph.indices[graph.indptr[p]:graph.indptr[p + 1]]:
                q = int(q)
                r, c = divmod(q, 720)
                if abs(r - rp) + min(abs(c - cp), 720 - abs(c - cp)) != 1:
                    continue
                if q in eligible and q not in seen and not forbidden[q]:
                    seen.add(q)
                    dc = min(abs(c - c0), 720 - abs(c - c0))
                    heappush(queue, ((r - r0) ** 2 + (dc * scale) ** 2 + rng.random() * .05, q))
        if len(patch) != pixels_per_gap:
            continue
        rr = np.asarray(patch) // 720
        cc = np.asarray(patch) % 720
        dc = np.minimum(abs(cc - c0), 720 - abs(cc - c0))
        radius = np.sqrt((rr - r0) ** 2 + (dc * scale) ** 2).max()
        if pixels_per_gap >= 5 and radius > 3 * np.sqrt(pixels_per_gap * scale / np.pi):
            continue
        buf = np.flatnonzero(land_buffer(patch, graph, buffer_pixels))
        zone = np.r_[patch, buf]
        if forbidden[zone].any():
            continue
        gaps.append(patch)
        buffers.append(buf.tolist())
        forbidden |= touching(zone)
        if len(gaps) == n_gaps:
            return gaps, buffers
    raise ValueError(f"Se construyeron {len(gaps)}/{n_gaps} exact gaps with this seed and separation. Reduce the reservation or change the seed")
