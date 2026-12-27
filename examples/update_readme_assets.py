import os, re, shutil, subprocess, sys

def run(cmd):
    print(">>>", " ".join(cmd))
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    subprocess.run([sys.executable] + cmd, env=env, check=True)

def mv(src, dst):
    if os.path.exists(src):
        os.makedirs(dst, exist_ok=True)
        shutil.move(src, os.path.join(dst, os.path.basename(src)))

# 1. IMEX Benchmark + sync README
res = subprocess.run([sys.executable, "examples/benchmark_imex_gresho.py"],
                     env={**os.environ, "MPLBACKEND": "Agg"}, capture_output=True, text=True, check=True)
print(res.stdout.strip())
mv("benchmark_imex_gresho_M1e-03.png", "results/imex_convergence")
m_e = re.search(r"Explicit Solver\s*:\s*(\d+)\s*steps", res.stdout)
m_i = re.search(r"IMEX Solver\s*:\s*(\d+)\s*steps.*Ek/Ek0\s*=\s*([0-9.]+)", res.stdout)
m_s = re.search(r"Speedup \(IMEX vs Explicit\)\s*:\s*([0-9.]+)x", res.stdout)
if m_e and m_i and m_s:
    with open("README.md") as f: txt = f.read()
    line = f"Stationary 2D Gresho vortex at $M = 10^{{-3}}$: the IMEX solver achieves a **{m_s.group(1)}× speedup** ({m_i.group(1)} material steps vs {int(m_e.group(1)):,} acoustic steps) with identical kinetic energy preservation ($E_k / E_{{k0}} = {float(m_i.group(2)):.3f}$):"
    txt = re.sub(r"Stationary 2D Gresho vortex at \$M = 10\^\{-3\}\$:.*", line, txt, count=1)
    with open("README.md", "w") as f: f.write(txt)

# 2. Convergence, 1D & 2D
run(["examples/convergence_study.py"]); mv("results/mesh_convergence.png", "results/imex_convergence")
run(["examples/compare_sod_stretched.py"]); mv("sod_uniform_vs_stretched.png", "results/1d")
run(["examples/run_woodward_colella.py", "--no-show"]); mv("woodward_colella_1d.png", "results/1d")
run(["examples/run_sedov_cr2d.py", "--no-show"]); mv("sedov_cr2d_7200tri.png", "results/2d")
run(["examples/run_dmr_2d.py", "--no-show"]); mv("results/double_mach_reflection_2d.png", "results/2d")

# 3. Animations 2D
for c, n, r in [("khi", None, "180"), ("gresho", None, "100"), ("shock_bubble_cr", None, "80")]:
    run(["examples/animate_2d.py", "--case", c, "--nx", r, "--ny", r])
for fn in os.listdir("."):
    if fn.startswith("anim_") and fn.endswith(".gif"): mv(fn, "results/2d")

run(["examples/animate_2d.py", "--case", "riemann2d", "-n", "3", "--nx", "180", "--ny", "180"])
for fn in os.listdir("."):
    if fn.startswith("anim_") and fn.endswith(".gif"): mv(fn, "results/2d/animated_2d")

run(["examples/animate_jet_2d.py"]); mv("results/anim_jet_2d.gif", "results/2d")

# 4. Rendus & Animations 3D (PyVista + Sedov + KHI)
run(["examples/render_3d_pyvista.py"])
for fn in os.listdir("results"):
    if fn.endswith(".png"): mv(os.path.join("results", fn), "results/3d")

run(["examples/animate_3d_sedov.py"]); mv("results/anim_sedov_3d_vtk.gif", "results/3d")
run(["examples/run_khi_3d.py"]); mv("results/khi_3d_64x64x64.png", "results/3d")
run(["examples/run_sedov_3d.py", "--n", "64", "--frames", "40", "--no-show"])
for fn in os.listdir("."):
    if fn.startswith(("sedov_3d_", "anim_sedov_3d_")): mv(fn, "results/3d")
print("Tous les assets du README sont à jour !")
