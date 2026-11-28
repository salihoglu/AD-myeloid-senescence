"""Package repository source files with stable ordering and timestamps."""
from pathlib import Path
import hashlib
import zipfile

ROOT = Path(__file__).resolve().parents[1]
NAME = "ad_microglia_senescence"


def main():
    required = ["README.md", "LICENSE", "Makefile", "protocol.md", "environment.yml",
                "requirements.txt", "pytest.ini", ".gitignore", "run_full_rerun.sh"]
    files = [ROOT / name for name in required]
    for folder in ("src", "scripts", "tests", "review"):
        files.extend(p for p in (ROOT / folder).rglob("*") if p.is_file()
                     and p.suffix in {".py", ".R"} and "__pycache__" not in p.parts)
    files = sorted(files, key=lambda p: p.relative_to(ROOT).as_posix())
    checksums = ROOT / "SHA256SUMS"
    checksums.write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(ROOT).as_posix()}\n" for p in files))
    dest = ROOT.parent / (NAME + ".zip")
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in files + [checksums]:
            info = zipfile.ZipInfo(f"{NAME}/{path.relative_to(ROOT).as_posix()}", (2020, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = (0o100755 if path.suffix == ".sh" else 0o100644) << 16
            archive.writestr(info, path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    with zipfile.ZipFile(dest) as archive:
        if archive.testzip() is not None:
            raise RuntimeError("Archive integrity failure")
    print(dest)


if __name__ == "__main__":
    main()
