"""compare_pt.py REF.pt NEW.pt: two dicts of tensors saved with torch.save (shim_equal.py writes them), key by key.

Prints every key that is not bit-identical with its element count, differing elements, largest absolute and
relative difference, then "N of M bit-identical". Exit 0 only if every key is bit-identical and no key is missing;
a NaN in NEW where REF has none counts as a difference.
"""
import sys
import torch

ref, new = torch.load(sys.argv[1]), torch.load(sys.argv[2])
same = 0
for k in ref:
    if k not in new:
        print(f"MISSING {k}")
        continue
    a, b = ref[k], new[k]
    if a.shape == b.shape and torch.equal(a, b):
        same += 1
        continue
    if a.shape != b.shape:
        print(f"DIFF {k}: shape {tuple(a.shape)} vs {tuple(b.shape)}")
        continue
    d = (a.double() - b.double()).abs()
    rel = d / a.double().abs().clamp_min(1e-30)
    nd = int((~(a == b)).sum())
    print(f"DIFF {k}: {nd} of {a.numel()} elements differ, max abs {d.max().item():.3g}, max rel {rel.max().item():.3g}, "
          f"NaN new {int(b.isnan().sum())} ref {int(a.isnan().sum())}")
extra = [k for k in new if k not in ref]
print(f"{same} of {len(ref)} bit-identical" + (f"; {len(extra)} keys only in {sys.argv[2]}" if extra else ""))
sys.exit(0 if same == len(ref) and not extra else 1)
