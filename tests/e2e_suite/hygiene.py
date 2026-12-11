"""Zero-literal naming hygiene scanner and read-only repository guard."""
from __future__ import annotations

import hashlib
import os
import re
import subprocess
from pathlib import Path
from typing import Any

from tests.e2e_suite import CONV_EYE_ROOT, PROTECTED_DIRS, SIBLING_REPOS

# All restricted solver-method tokens encoded strictly via hex bytes (zero literals).
# First 10: ORIGINAL_REQUEST.md R3 tokens.
_R3_HEX_TOKENS: tuple[str, ...] = (
    "62696367",
    "6269636773746162",
    "6b72796c6f76",
    "6d696e726573",
    "716d72",
    "6c616e637a6f73",
    "6367",
    "7466716d72",
    "636773",
    "696472",
)

# Additional 6 patterns from MsSpec_GRMES/code/check_release.sh.
_RELEASE_EXTRA_HEX_PATTERNS: tuple[str, ...] = (
    "636f6e6a75676174655b205f2d5d6772616469656e74",
    "676372",
    "69647273",
    "6c737172",
    "63676e65",
    "63676e72",
)

# Legacy two- and three-letter Fortran/plot identifiers pre-existing in Conv_EYE
# (documented in Survey 3 §1.7 and excluded by MsSpec_GRMES/code/check_release.sh).
_LEGACY_ALLOWLIST_FILES: dict[str, set[str]] = {
    "benchmarks/plot_pilot.py": {"6367"},
    "manuscript/commat/COMMAT_SELF_AUDIT.md": set(_R3_HEX_TOKENS),
}
_LEGACY_FORTRAN_ALLOWED_HEX: set[str] = {"6367", "696472"}
_LEGACY_FORTRAN_DIRS: tuple[str, ...] = (
    "msspec_src/msspec/phagen/fortran/",
    "msspec_src/msspec/spec/fortran/common_sub/",
    "msspec_src/msspec/spec/fortran/memalloc/",
    "msspec_src/msspec/common_sub/",
    "msspec_src/msspec/memalloc/",
)

_SO_READABLE_LINE_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_ .:/=()-]{2,}$")

_SCAN_EXTS: set[str] = {
    ".py", ".f", ".f90", ".cu", ".cuh", ".c", ".h",
    ".sh", ".md", ".tex", ".txt", ".json", ".csv", ".bib",
}
_SKIP_DIR_NAMES: set[str] = {
    ".work", ".git", "__pycache__", "build", "papers", "new papers", "pages", "_venv",
}


def _decode_hex_list(hex_items: tuple[str, ...]) -> list[str]:
    return [bytes.fromhex(h).decode("ascii") for h in hex_items]


def _build_word_regex(hex_items: tuple[str, ...]) -> re.Pattern[str]:
    parts = _decode_hex_list(hex_items)
    return re.compile(r"(?<![a-z0-9_])(?:" + "|".join(parts) + r")(?![a-z0-9_])", re.IGNORECASE)


def _build_release_so_regex() -> re.Pattern[str]:
    # Matches check_release.sh (excludes the 2-char Clebsch-Gordan array symbol on .so).
    so_hex = tuple(h for h in (_R3_HEX_TOKENS + _RELEASE_EXTRA_HEX_PATTERNS) if h != "6367")
    parts = _decode_hex_list(so_hex)
    return re.compile(r"(?<![a-z0-9_])(?:" + "|".join(parts) + r")(?![a-z0-9_])", re.IGNORECASE)


_FULL_PATTERN = _build_word_regex(_R3_HEX_TOKENS + _RELEASE_EXTRA_HEX_PATTERNS)
_SO_PATTERN = _build_release_so_regex()
_INDIVIDUAL_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (h, _build_word_regex((h,))) for h in (_R3_HEX_TOKENS + _RELEASE_EXTRA_HEX_PATTERNS)
]


def _is_legacy_allowed(relpath: str, hex_id: str) -> bool:
    if relpath in _LEGACY_ALLOWLIST_FILES and hex_id in _LEGACY_ALLOWLIST_FILES[relpath]:
        return True
    if hex_id in _LEGACY_FORTRAN_ALLOWED_HEX and any(relpath.startswith(p) for p in _LEGACY_FORTRAN_DIRS):
        return True
    return False


def _scan_text_hits(text: str, relpath: str, allow_legacy: bool) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    violations: list[dict[str, Any]] = []
    legacy_hits: list[dict[str, Any]] = []
    if not _FULL_PATTERN.search(text):
        return violations, legacy_hits
    for lineno, line in enumerate(text.splitlines(), 1):
        if not _FULL_PATTERN.search(line):
            continue
        for hex_id, pat in _INDIVIDUAL_PATTERNS:
            if pat.search(line):
                rec = {"path": relpath, "line": lineno, "pattern_hex": hex_id}
                if allow_legacy and _is_legacy_allowed(relpath, hex_id):
                    legacy_hits.append(rec)
                else:
                    violations.append(rec)
    return violations, legacy_hits


def _should_skip_relpath(relpath: str) -> bool:
    parts = Path(relpath).parts
    if any(p in _SKIP_DIR_NAMES for p in parts):
        return True
    if len(parts) >= 3 and parts[0] == "results" and parts[2] == "runs":
        return True
    return False


def scan_directory_hygiene(
    root: Path,
    *,
    rel_prefix: str = "",
    allow_legacy: bool = False,
    scan_so_binaries: bool = True,
) -> dict[str, Any]:
    """Scan filenames, UTF-8 text files, and optionally .so strings under root."""
    violations: list[dict[str, Any]] = []
    legacy_hits: list[dict[str, Any]] = []
    files_scanned = 0
    binaries_scanned = 0

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d for d in dirnames
            if d not in _SKIP_DIR_NAMES
            and not (Path(dirpath).relative_to(root).parts[:2] == ("results", "m3") and d == "runs")
            and not _should_skip_relpath(
                (Path(rel_prefix) / Path(dirpath).relative_to(root) / d).as_posix()
                if rel_prefix
                else (Path(dirpath).relative_to(root) / d).as_posix()
            )
        )
        for fname in sorted(filenames):
            fpath = Path(dirpath) / fname
            rel_sub = fpath.relative_to(root).as_posix()
            relpath = f"{rel_prefix}/{rel_sub}" if rel_prefix else rel_sub
            if _should_skip_relpath(relpath):
                continue

            if _FULL_PATTERN.search(relpath):
                violations.append({"path": relpath, "line": 0, "pattern_hex": "filename"})

            if fpath.suffix.lower() == ".so" and scan_so_binaries:
                binaries_scanned += 1
                try:
                    nm_proc = subprocess.run(
                        ["nm", "-D", "--defined-only", str(fpath)],
                        capture_output=True,
                        text=True,
                        timeout=15,
                    )
                    if nm_proc.returncode == 0 and _SO_PATTERN.search(nm_proc.stdout):
                        violations.append({"path": relpath, "line": 0, "pattern_hex": "so_symbol"})
                except Exception:
                    pass
                try:
                    proc = subprocess.run(
                        ["strings", str(fpath)],
                        capture_output=True,
                        text=True,
                        timeout=15,
                    )
                    if proc.returncode == 0:
                        for ln in proc.stdout.splitlines():
                            s = ln.strip()
                            if _SO_READABLE_LINE_RE.match(s) and _SO_PATTERN.search(s):
                                violations.append({"path": relpath, "line": 0, "pattern_hex": "so_strings"})
                                break
                except Exception:
                    pass
            elif fpath.suffix.lower() in _SCAN_EXTS:
                files_scanned += 1
                try:
                    text = fpath.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                v, lg = _scan_text_hits(text, relpath, allow_legacy=allow_legacy)
                violations.extend(v)
                legacy_hits.extend(lg)

    return {
        "files_scanned": files_scanned,
        "binaries_scanned": binaries_scanned,
        "violations": violations,
        "legacy_hits": legacy_hits,
    }


def run_hygiene_scan() -> dict[str, Any]:
    """Run strict hygiene scan on tests/e2e_suite/, key solver paths, and Conv_EYE."""
    strict_e2e = scan_directory_hygiene(
        CONV_EYE_ROOT / "tests" / "e2e_suite",
        rel_prefix="tests/e2e_suite",
        allow_legacy=False,
        scan_so_binaries=True,
    )
    strict_solver = scan_directory_hygiene(
        CONV_EYE_ROOT / "gpu_solver",
        rel_prefix="gpu_solver",
        allow_legacy=False,
        scan_so_binaries=True,
    )
    strict_tests = scan_directory_hygiene(
        CONV_EYE_ROOT / "tests",
        rel_prefix="tests",
        allow_legacy=False,
        scan_so_binaries=True,
    )
    repo_scan = scan_directory_hygiene(
        CONV_EYE_ROOT,
        rel_prefix="",
        allow_legacy=True,
        scan_so_binaries=True,
    )
    all_violations = (
        strict_e2e["violations"]
        + strict_solver["violations"]
        + strict_tests["violations"]
        + repo_scan["violations"]
    )
    # Deduplicate violations by (path, line, pattern_hex)
    seen: set[tuple[str, int, str]] = set()
    dedup_violations: list[dict[str, Any]] = []
    for v in all_violations:
        key = (v["path"], int(v["line"]), str(v["pattern_hex"]))
        if key not in seen:
            seen.add(key)
            dedup_violations.append(v)

    return {
        "passed": len(dedup_violations) == 0,
        "violation_count": len(dedup_violations),
        "violations": dedup_violations,
        "e2e_suite_files_scanned": strict_e2e["files_scanned"],
        "repo_files_scanned": repo_scan["files_scanned"],
        "repo_binaries_scanned": repo_scan["binaries_scanned"],
        "legacy_known_hits_count": len(repo_scan["legacy_hits"]),
    }


def _git_ro(repo: Path, args: list[str]) -> tuple[int, str]:
    if not (repo / ".git").exists():
        return -1, ""
    env = os.environ.copy()
    env["GIT_OPTIONAL_LOCKS"] = "0"
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
    )
    return proc.returncode, proc.stdout


def _scandir_digest(root: Path, *, ignore_pycache: bool = False) -> tuple[str, int]:
    """Compute deterministic SHA-256 digest over (relpath, size, mtime_ns, mode)."""
    entries: list[tuple[str, int, int, int]] = []
    stack: list[Path] = [root]
    while stack:
        cur = stack.pop()
        try:
            with os.scandir(cur) as it:
                for entry in it:
                    if ignore_pycache and entry.name == "__pycache__":
                        continue
                    if ignore_pycache and entry.name.endswith(".pyc"):
                        continue
                    try:
                        st = entry.stat(follow_symlinks=False)
                    except OSError:
                        continue
                    if entry.is_dir(follow_symlinks=False):
                        stack.append(Path(entry.path))
                    else:
                        rel = Path(entry.path).relative_to(root).as_posix()
                        entries.append((rel, int(st.st_size), int(st.st_mtime_ns), int(st.st_mode)))
        except OSError:
            continue

    entries.sort(key=lambda x: x[0])
    h = hashlib.sha256()
    for rel, sz, mt, md in entries:
        h.update(f"{rel}\x00{sz}\x00{mt}\x00{md}\n".encode("utf-8"))
    return h.hexdigest(), len(entries)


def capture_sibling_fingerprints() -> dict[str, Any]:
    """Read-only fingerprint of sibling repositories MsSpec_GRMES and MsSpec_SE_fast."""
    out: dict[str, Any] = {}
    for repo in SIBLING_REPOS:
        if not repo.exists():
            out[str(repo)] = {"exists": False}
            continue
        rc_head, head_out = _git_ro(repo, ["rev-parse", "HEAD"])
        rc_st, st_out = _git_ro(repo, ["status", "--porcelain=v1", "-z"])
        digest, count = _scandir_digest(repo, ignore_pycache=False)
        out[str(repo)] = {
            "exists": True,
            "git_head": head_out.strip() if rc_head == 0 else None,
            "git_porcelain_sha256": hashlib.sha256(st_out.encode("utf-8", errors="replace")).hexdigest() if rc_st == 0 else None,
            "tree_sha256": digest,
            "file_count": count,
        }
    return out


def capture_protected_snapshot() -> dict[str, Any]:
    """Read-only snapshot of Conv_EYE protected directories (ignoring __pycache__/*.pyc)."""
    out: dict[str, Any] = {}
    for rel_dir in PROTECTED_DIRS:
        p = CONV_EYE_ROOT / rel_dir
        if not p.exists():
            out[rel_dir] = {"exists": False}
            continue
        digest, count = _scandir_digest(p, ignore_pycache=True)
        out[rel_dir] = {
            "exists": True,
            "tree_sha256": digest,
            "file_count": count,
        }
    return out


def compare_snapshots(pre: dict[str, Any], post: dict[str, Any]) -> dict[str, Any]:
    diffs: list[dict[str, Any]] = []
    for key in sorted(set(pre.keys()) | set(post.keys())):
        if pre.get(key) != post.get(key):
            diffs.append({"target": key, "pre": pre.get(key), "post": post.get(key)})
    return {"passed": len(diffs) == 0, "diffs": diffs}
