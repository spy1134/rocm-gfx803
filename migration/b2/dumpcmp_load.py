import struct
import numpy as np

def load(path):
    d = {}
    with open(path, "rb") as f:
        while True:
            h = f.read(4)
            if not h: break
            nl, = struct.unpack("<I", h)
            name = f.read(nl).decode()
            pos, n = struct.unpack("<ii", f.read(8))
            d[(name, pos)] = np.frombuffer(f.read(4 * n), dtype=np.float32).astype(np.float64)
    return d

