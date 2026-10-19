"""Codabench model ZIP of a light variant: the final method with every flow integrated in a few second-order Adams-Bashforth steps,
calibrated with null tables built from latents of the same integrator (run_light_ab2.sh + light_tables.py). Code from this
repository (submission/model_full.py as the template, wlpkg/pipeline, wlpkg/vendor); assets from $WL_PKG (models/, data/,
null/si_null.npz) and $WL_LIGHT/<variant> (null_features.npz, u_null.npz). Stages $WL_DIST/codabench_model_light_<variant>/ and zips it.
    python build_light_zip.py <variant> <B method:steps> <A method:steps> <C method:steps> [--gn] [--u <U method:steps>]
    e.g. the submitted model:  python build_light_zip.py GU_477_2 ab2:4 ab2:7 ab2:7 --gn --u ab2:2"""
import os, sys, shutil, subprocess
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]; CODE = REPO / "wlpkg"; TEMPLATE = REPO / "submission" / "model_full.py"
PKG = Path(os.environ.get("WL_PKG", str(CODE)))                      # assets: models/, data/, null/si_null.npz
LIGHT = Path(os.environ.get("WL_LIGHT", str(REPO / "work" / "light")))
DIST = Path(os.environ.get("WL_DIST", str(REPO / "dist")))
variant = sys.argv[1]; (mb, sb), (ma, sa), (mc, sc) = [(a.split(":")[0], int(a.split(":")[1])) for a in sys.argv[2:5]]
GN = "--gn" in sys.argv[5:]      # GroupNorm on bf16 activations in the flows (FM_GN_BF16; the null tables must be built the same way)
U = sys.argv[sys.argv.index("--u") + 1] if "--u" in sys.argv else None   # "<method>:<steps>": + the clean unconditional flow's ||z||^2/n
if U: mu, su = U.split(":")[0], int(U.split(":")[1])                       #   (order 4) and the nuisance flow's PDF: WL_STATS=final_cu
st = DIST / f"codabench_model_light_{variant}"
if st.exists(): shutil.rmtree(st)
(st / "wlpkg" / "null").mkdir(parents=True); (st / "wlpkg" / "models").mkdir()
shutil.copytree(CODE / "pipeline", st / "wlpkg" / "pipeline", ignore=shutil.ignore_patterns("__pycache__"))
for m in ("bnn", "densenet", "densenet_split", "fm_cond4_xpred_clean_v1", "fm_cond4_xpred_v1", "fm_cond_xpred_v2") + (("fm_uncond_xpred_clean_v1",) if U else ()):
    assert (PKG / "models" / m).is_dir(), f"missing {PKG / 'models' / m}"; os.symlink((PKG / "models" / m).resolve(), st / "wlpkg" / "models" / m)
os.symlink((PKG / "data").resolve(), st / "wlpkg" / "data"); os.symlink((CODE / "vendor").resolve(), st / "wlpkg" / "vendor")
shutil.copy2(LIGHT / variant / "null_features.npz", st / "wlpkg" / "null" / "features.npz")
shutil.copy2(PKG / "null" / "si_null.npz", st / "wlpkg" / "null" / "si_null.npz")
if U: shutil.copy2(LIGHT / variant / "u_null.npz", st / "wlpkg" / "null" / "u_null.npz")


def edit(src, dst, subs):
    s = open(src).read()
    for a, b in subs:
        assert a in s, (src, a[:60]); s = s.replace(a, b)
    open(dst, "w").write(s)


arg = lambda n, m: f'"--steps", "{n}", "--method", "{m}"'
nfe = sb + sa + sc + (su if U else 0)
edit(TEMPLATE, st / "model.py", [
    ('CKPT = ["--ckpt", "raw_step60000.pt", "--weights", "raw", "--steps", "100", "--method", "midpoint", "--logdet", "0"]',
     f'CKPT_B = ["--ckpt", "raw_step60000.pt", "--weights", "raw", {arg(sb, mb)}, "--logdet", "0"]\n'
     f'CKPT_A = ["--ckpt", "raw_step60000.pt", "--weights", "raw", {arg(sa, ma)}, "--logdet", "0"]'),
    ('"--steps", "50",\n          "--method", "midpoint", "--logdet", "0"]', f'{arg(sc, mc)},\n          "--logdet", "0"]'),
    ('FLOWS = (("B", "fm_cond4_xpred_v1", "cond_dn4ens.npy", CKPT),\n         ("A", "fm_cond_xpred_v2", "cond_bnn.npy", CKPT),',
     'FLOWS = (("B", "fm_cond4_xpred_v1", "cond_dn4ens.npy", CKPT_B),\n         ("A", "fm_cond_xpred_v2", "cond_bnn.npy", CKPT_A),'),
    ("# the three flows of the final method: (run directory, conditioning file, checkpoint / integration arguments)",
     "# the three flows of the final method: (run directory, conditioning file, checkpoint / integration arguments). Light version: each\n"
     "# reverse ODE is integrated with the second-order Adams-Bashforth rule (one network evaluation per step; fm_common.integrate) in\n"
     f"# {sb} / {sa} / {sc} steps instead of 100 / 100 / 50 midpoint steps; the bundled null tables were computed with the same integrator"),
    ('os.environ["FM_BLOCKS"] = "20"\n', 'os.environ["FM_BLOCKS"] = "20"\n' + ('os.environ["FM_GN_BF16"] = "1"         # flows: GroupNorm on bf16 activations (fm_common.groupnorm_bf16), as in the null tables\n' if GN else '')),
    ("Runtime is dominated by the three ODE integrations (about 25 GPU-seconds per map on an A100).",
     f"Light version: AB2 integration in {sb} / {sa} / {sc} steps (B {mb} / A {ma} / C {mc})" + (f" + {su} (U {mu})" if U else "") + f", {nfe} network evaluations per map; about\n"
     f"{0.053 * nfe + 0.2:.1f} GPU-seconds per map on an A100 including the regressors and features (10,000 maps: about {(0.053 * nfe + 0.2) * 10000 / 3600:.1f} h)."),
])
edit(CODE / "predict.py", st / "wlpkg" / "predict.py", [
    ('CKPT = ["--ckpt", "raw_step60000.pt", "--weights", "raw", "--steps", "100", "--method", "midpoint", "--logdet", "0"]',
     f'CKPT = ["--ckpt", "raw_step60000.pt", "--weights", "raw", {arg(sb, mb)}, "--logdet", "0"]   # light: flow B (and the optional U)'),
    ('"--steps", "50", "--method", "midpoint", "--logdet", "0"]', f'{arg(sc, mc)}, "--logdet", "0"]'),
    ('FLOWS = {"B": ("fm_cond4_xpred_v1", "cond_dn4ens.npy", CKPT), "A": ("fm_cond_xpred_v2", "cond_bnn.npy", CKPT),',
     'CKPT_A = ["--ckpt", "raw_step60000.pt", "--weights", "raw", ' + arg(sa, ma) + ', "--logdet", "0"]\n'
     'FLOWS = {"B": ("fm_cond4_xpred_v1", "cond_dn4ens.npy", CKPT), "A": ("fm_cond_xpred_v2", "cond_bnn.npy", CKPT_A),'),
])
shutil.copy2(CODE / "README.md", st / "wlpkg" / "README.md")
with open(st / "wlpkg" / "README.md", "a") as f:
    f.write("\n## Light version\n\nThe three reverse ODEs are integrated with the second-order Adams-Bashforth rule (one network evaluation per step,\n"
            "Euler first step; `--method ab2` on a uniform time grid, `ab2_p1.5` on t = 0.95 (1 - s^1.5) with s uniform, i.e. denser near the\n"
            f"data end) in {sb} (B, {mb}) / {sa} (A, {ma}) / {sc} (C, {mc}) steps instead of 100 / 100 / 50 midpoint steps. The bundled null tables\n"
            "(`null/features.npz`) were rebuilt from latents of the same integrator, so the calibration matches the test-time pipeline.\n")
if U:
    UEDITS = [
        ('os.environ["WL_STATS"] = "final_c"', 'os.environ["WL_STATS"] = "final_cu"       # final_c + U:z2 (clean unconditional flow) + B:pdf\nos.environ["WL_U_ORDER"] = "4"'),
        ('FLOWS = (', f'CKPT_U = ["--ckpt", "ema_step60000.pt", "--weights", "ema", "--xt_from_obs", "--t_start", "0.522", {arg(su, mu)},\n          "--logdet", "0"]\nFLOWS = ('),
        ('("C", "fm_cond4_xpred_clean_v1", "cond_dn4ens.npy", CKPT_C))', '("C", "fm_cond4_xpred_clean_v1", "cond_dn4ens.npy", CKPT_C),\n         ("U", "fm_uncond_xpred_clean_v1", None, CKPT_U))'),
        ('"--cond_file", str(work / cond), "--out"', '*(["--cond_file", str(work / cond)] if cond else []), "--out"'),
        ('        assert (PKG / "null" / "si_null.npz").exists(), "missing null/si_null.npz"',
         '        assert (PKG / "null" / "si_null.npz").exists(), "missing null/si_null.npz"\n        assert (PKG / "null" / "u_null.npz").exists(), "missing null/u_null.npz"'),
        ("combined by Fisher's method (WL_STATS=final_c, WL_AMP_ORDER=3)", "combined by Fisher's method (WL_STATS=final_cu, WL_AMP_ORDER=3, WL_U_ORDER=4)"),
        ("  4. score: twelve statistics,", "  4. score: fourteen statistics (the twelve + the clean unconditional flow's ||z||^2/n + the nuisance flow's latent PDF),"),
    ]
    m = open(st / "model.py").read()
    for a, b in UEDITS:
        assert m.count(a) == 1, a[:60]; m = m.replace(a, b)
    open(st / "model.py", "w").write(m)
sys.path.insert(0, str(Path(__file__).resolve().parent)); import harden_model; harden_model.main(st)            # CPU budget, disk-sized chunks, progress lines (scores unchanged)
z = DIST / f"codabench_model_light_{variant}.zip"
if z.exists(): z.unlink()
subprocess.run(["zip", "-r", "-q", str(z), ".", "-x", "*__pycache__*"], cwd=st, check=True)
print(f"{z}: {z.stat().st_size / 1e6:.1f} MB")
