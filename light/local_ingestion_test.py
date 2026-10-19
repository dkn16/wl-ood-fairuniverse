"""Local stand-in for the organisers' ingestion (ingestion_program/ingestion.py): read-only memory-mapped float16 test array,
Model() from the unzipped submission, predict once, the same output validation. Compares with a reference result.json.
    python local_ingestion_test.py <unzipped submission dir> <test .npy> <limit> [<reference zip>]"""
import sys, os, json, time, zipfile, numpy as np
sub, test, limit = sys.argv[1], sys.argv[2], int(sys.argv[3]); ref = sys.argv[4] if len(sys.argv) > 4 else None
data = np.load(test, mmap_mode="r", allow_pickle=False)
if limit: np.save(os.path.join(os.environ["TMPDIR_TEST"], "subset.npy"), np.asarray(data[:limit])); data = np.load(os.path.join(os.environ["TMPDIR_TEST"], "subset.npy"), mmap_mode="r", allow_pickle=False)
print("test data", data.shape, data.dtype, "writeable:", data.flags.writeable)
sys.path.append(sub); from model import Model
t0 = time.time(); m = Model(); s = np.asarray(m.predict(data)); dt = time.time() - t0
assert s.ndim == 1 and len(s) == len(data) and np.issubdtype(s.dtype, np.number) and np.isfinite(s.astype(float)).all(), "ingestion validation failed"
print(f"OK: {len(s)} finite scores in {dt / 60:.1f} min ({dt / len(s):.1f} s/map)")
if os.environ.get("SAVE_SCORES"): np.save(os.environ["SAVE_SCORES"], s)
if ref:
    r = np.array(json.loads(zipfile.ZipFile(ref).read("result.json"))["ood_scores"])[: len(s)]
    print(f"vs reference {os.path.basename(ref)}: max |diff| {np.abs(s - r).max():.3e}, max relative {np.max(np.abs(s - r) / np.maximum(np.abs(r), 1e-9)):.3e}; first 5 {np.round(s[:5], 4).tolist()} vs {np.round(r[:5], 4).tolist()}")
