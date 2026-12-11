"""Non-invasive Python wrapper to cache PHAGEN outputs keyed by input.ms (+ extpot.dat) hash.

Leaves PHAGEN Fortran source and binary completely untouched.
"""
import hashlib
import os
import re
import shutil
from pathlib import Path

CACHE_FILES = [
    ("cluster.clu", "cluster.clu"),
    ("tmatrix.tl", "tmatrix.tl"),
    ("tmatrix.rad", "tmatrix.rad"),
    ("div/molinpot3.out", "molinpot3.out"),
]


def wrap_calc_phagen(calc, cache_root, phagen_calls_list=None, hit_flags_list=None):
    """Wrap calc.run_phagen() with a SHA-256 disk cache in cache_root."""
    cache_root = Path(cache_root)
    cache_root.mkdir(parents=True, exist_ok=True)
    orig_run_phagen = calc.run_phagen

    def cached_run_phagen():
        import time
        t0 = time.perf_counter()
        tmp_dir = Path(calc.tmp_folder)
        input_fname = tmp_dir / "input" / "input.ms"
        out_dir = tmp_dir / "output"

        # Match calculator.run_phagen input preparation identically (strip timestamp comment line)
        calc.phagenio.write_input_file(filename=str(input_fname))
        raw_text = input_fname.read_text()
        norm_text = re.sub(r" c .*\n", "", raw_text)
        h = hashlib.sha256(norm_text.encode("utf-8"))
        pot = calc.tmatrix_parameters.potential
        if pot != "muffin_tin":
            inpot_fname = out_dir / "fort.2"
            pot.write(str(inpot_fname), calc.phagenio.prototypical_atoms)
            dest = tmp_dir / "input" / "extpot.dat"
            shutil.copy(str(inpot_fname), str(dest))
            h.update(b"\x00EXTPOT\x00")
            h.update(dest.read_bytes())

        key = h.hexdigest()[:32]
        cdir = cache_root / key
        ready_marker = cdir / ".ready"

        if ready_marker.exists() and all((cdir / cname).exists() for _, cname in CACHE_FILES):
            orig_cwd = os.getcwd()
            os.chdir(str(out_dir))
            try:
                for rel_dst, cname in CACHE_FILES:
                    dst = out_dir / rel_dst
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(str(cdir / cname), str(dst))
                calc.phagenio.load_tl_file("tmatrix.tl")
                calc.phagenio.load_cluster_file("cluster.clu")
                calc.phagenio.load_prototypical_atoms("div/molinpot3.out")
            finally:
                os.chdir(orig_cwd)
            if hit_flags_list is not None:
                hit_flags_list.append(1)
            if phagen_calls_list is not None:
                phagen_calls_list.append(time.perf_counter() - t0)
            return

        # Cache miss: invoke real unmodified Fortran PHAGEN, then store artifacts
        orig_run_phagen()
        tmp_cdir = cache_root / f".tmp_{key}_{os.getpid()}"
        tmp_cdir.mkdir(parents=True, exist_ok=True)
        for rel_src, cname in CACHE_FILES:
            src_f = out_dir / rel_src
            if src_f.exists():
                shutil.copy2(str(src_f), str(tmp_cdir / cname))
        (tmp_cdir / ".ready").write_text("ok\n")
        if not cdir.exists():
            try:
                tmp_cdir.rename(cdir)
            except OSError:
                shutil.rmtree(tmp_cdir, ignore_errors=True)
        else:
            shutil.rmtree(tmp_cdir, ignore_errors=True)

        if hit_flags_list is not None:
            hit_flags_list.append(0)
        if phagen_calls_list is not None:
            phagen_calls_list.append(time.perf_counter() - t0)

    calc.run_phagen = cached_run_phagen
