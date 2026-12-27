import argparse
import os
import shutil
import subprocess
import sys

def run_cmd(cmd):
    print(f"\n>>> Running: {' '.join(cmd)}")
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    subprocess.run([sys.executable] + cmd, env=env, check=True)

def move_if_exists(src, dst_dir):
    if os.path.exists(src):
        os.makedirs(dst_dir, exist_ok=True)
        dst = os.path.join(dst_dir, os.path.basename(src))
        if os.path.abspath(src) != os.path.abspath(dst):
            shutil.move(src, dst)
        print(f"    Saved -> {dst}")

def main():
    parser = argparse.ArgumentParser(description="Regenerate ALL results/ figures and animations.")
    parser.add_argument("--fast", action="store_true", help="Quick low-res run")
    args = parser.parse_args()

    # 1. IMEX & Convergence
    run_cmd(["examples/benchmark_imex_gresho.py"])
    move_if_exists("benchmark_imex_gresho_M1e-03.png", "results/imex_convergence")
    run_cmd(["examples/convergence_study.py"])
    move_if_exists("results/mesh_convergence.png", "results/imex_convergence")

    # 2. All 1D Benchmarks (tubes_chocs, riemann_1d, animated_1d)
    run_cmd(["examples/compare_sod_stretched.py"])
    move_if_exists("sod_uniform_vs_stretched.png", "results/1d")
    run_cmd(["examples/run_woodward_colella.py", "--no-show"])
    move_if_exists("woodward_colella_1d.png", "results/1d")
    move_if_exists("results/woodward_colella_1d.png", "results/1d")

    for s in ("run_sod.py", "run_lax.py", "run_contact.py"):
        run_cmd([f"examples/{s}", "--no-show"])
    for cfl in ("0.1", "0.9"):
        run_cmd(["examples/run_toro.py", "-n", "1", "2", "3", "4", "5", "6", "7", "--cfl", cfl, "--no-show"])
    for fn in os.listdir("."):
        if fn.endswith("_benchmark.png") or fn.startswith("toro_"):
            move_if_exists(fn, "results/1d/tubes_chocs")

    run_cmd(["examples/run_riemann_1d.py", "--no-show"])
    for fn in os.listdir("."):
        if fn.startswith("riemann1d_") and fn.endswith(".png"):
            move_if_exists(fn, "results/1d/riemann_1d")

    for suite, nx in [("sod", "400"), ("lax", "400"), ("contact", "300")]:
        run_cmd(["examples/animate_1d.py", "--suite", suite, "--nx", nx])
    run_cmd(["examples/animate_1d.py", "--suite", "riemann1d", "-n", "1", "--nx", "500"])
    for k in range(1, 8):
        run_cmd(["examples/animate_1d.py", "--suite", "toro", "-n", str(k), "--nx", "500"])
    for fn in os.listdir("."):
        if fn.startswith("anim_") and fn.endswith(".gif"):
            move_if_exists(fn, "results/1d/animated_1d")

    # 3. All 2D Benchmarks (static, riemann_2d, animated_2d)
    run_cmd(["examples/run_dmr_2d.py", "--no-show"])
    move_if_exists("results/double_mach_reflection_2d.png", "results/2d")
    move_if_exists("double_mach_reflection_2d.png", "results/2d")

    run_cmd(["examples/run_gresho_2d.py", "--no-show"])
    run_cmd(["examples/run_implosion_2d.py", "--no-show"])
    run_cmd(["examples/run_khi_2d.py", "--imex", "--no-show"])
    run_cmd(["examples/run_sedov_cr2d.py", "--no-show"])
    run_cmd(["examples/run_shock_bubble_cr2d.py", "--no-show"])
    for fn in os.listdir("."):
        if fn.endswith(".png") and any(fn.startswith(p) for p in ("gresho2d_", "implosion_2d_", "khi_2d_", "sedov_cr2d_", "shock_bubble_cr2d_")):
            move_if_exists(fn, "results/2d")

    nx2 = "80" if args.fast else "200"
    for cfl in (["0.5"] if args.fast else ["0.1", "0.5", "0.9"]):
        run_cmd(["examples/run_riemann_2d.py", "-n", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14", "15", "16", "17", "18", "19", "--nx", nx2, "--ny", nx2, "--cfl", cfl, "--no-show"])
    for fn in os.listdir("."):
        if fn.startswith("riemann2d_") and fn.endswith(".png"):
            move_if_exists(fn, "results/2d/riemann_2d")

    for c2d, res in [("khi", "180"), ("gresho", "100"), ("shock_bubble_cr", "80")]:
        r = str(int(res) // 2) if args.fast else res
        run_cmd(["examples/animate_2d.py", "--case", c2d, "--nx", r, "--ny", r])
    run_cmd(["examples/animate_jet_2d.py"])
    for fn in os.listdir("."):
        if fn.startswith("anim_") and fn.endswith(".gif"):
            move_if_exists(fn, "results/2d")

    for c2d, num, res in [("riemann2d", "3", "150"), ("riemann2d", "3", "180"), ("riemann2d", "12", "150"), ("implosion", None, "180"), ("sedov_cr", None, "60")]:
        r = str(int(res) // 2) if args.fast else res
        cmd = ["examples/animate_2d.py", "--case", c2d, "--nx", r, "--ny", r]
        if num is not None:
            cmd += ["-n", num]
        run_cmd(cmd)
    for fn in os.listdir("."):
        if fn.startswith("anim_") and fn.endswith(".gif"):
            move_if_exists(fn, "results/2d/animated_2d")

    # 4. All 3D Simulations & PyVista VTK Renders
    if not args.fast:
        run_cmd(["examples/render_3d_pyvista.py"])
        for fn in os.listdir("results"):
            if fn.endswith((".png", ".gif")):
                move_if_exists(os.path.join("results", fn), "results/3d")

        run_cmd(["examples/animate_3d_sedov.py"])
        move_if_exists("results/anim_sedov_3d_vtk.gif", "results/3d")
        move_if_exists("anim_sedov_3d_vtk.gif", "results/3d")

        run_cmd(["examples/run_khi_3d.py"])
        move_if_exists("results/khi_3d_64x64x64.png", "results/3d")

        run_cmd(["examples/run_taylor_green_3d.py", "--no-show"])
        for fn in os.listdir("."):
            if fn.startswith(("tgv_3d_", "anim_tgv_3d_")):
                move_if_exists(fn, "results/3d")

        run_cmd(["examples/run_sedov_3d.py", "--n", "64", "--frames", "40", "--no-show"])
        for fn in os.listdir("."):
            if fn.startswith(("sedov_3d_", "anim_sedov_3d_")):
                move_if_exists(fn, "results/3d")

        run_cmd(["examples/run_cr_3d.py", "--n", "16"])
        for fn in os.listdir("."):
            if fn.startswith("sedov_cr_3d_"):
                move_if_exists(fn, "results/3d")

    print("\nAll 120+ results/ files regenerated and organized successfully!")

if __name__ == "__main__":
    main()
