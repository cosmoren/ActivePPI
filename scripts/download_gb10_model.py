"""Download an exact HF revision, using byte-identical ModelScope blobs if selected."""

from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from urllib.parse import quote


def curl(url, *args):
    return subprocess.run(
        ["curl", "--silent", "--show-error", "--fail", "--location", "--proto", "=https",
         "--proto-redir", "=https", "--connect-timeout", "15", "--speed-limit", "2048",
         "--speed-time", "90", *args, url], check=True, stdout=subprocess.PIPE,
    ).stdout


def manifest(path, url):
    if not path.is_file():
        data = curl(url, "--retry", "3", "--retry-all-errors", "--max-time", "60")
        listing = json.loads(data)
        partial = path.with_suffix(".partial")
        partial.write_bytes(data)
        partial.replace(path)
        return listing
    return json.loads(path.read_bytes())


def matches(path, file):
    if not path.is_file() or path.stat().st_size != file["size"]:
        return False
    lfs = file.get("lfs")
    digest = hashlib.sha256() if lfs else hashlib.sha1(usedforsecurity=False)
    if not lfs:
        digest.update(f"blob {file['size']}\0".encode())
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest() == (lfs or file)["oid"]


def fetch(file, directory, hf_url, mirror_url, mirror_hashes, aria2):
    name = file["path"]
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"unsafe model path: {name}")
    target = directory / relative
    if matches(target, file):
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".partial")
    lfs = file.get("lfs")
    urls = [hf_url + quote(name)]
    if lfs and mirror_hashes.get(name) == lfs["oid"]:
        urls.insert(0, mirror_url + quote(name))
    segmented = partial.with_name(partial.name + ".aria2").is_file()
    if segmented or not partial.exists() or partial.stat().st_size != file["size"]:
        transfer = ("--retry", "3", "--continue-at", "-", "--output", str(partial))
        if aria2 and lfs and file["size"] >= 128 * 2**20:
            subprocess.run([
                *aria2, "--no-conf", "--continue=true", "--file-allocation=none",
                "--auto-file-renaming=false", "--check-integrity=true", f"--checksum=sha-256={lfs['oid']}",
                "--max-connection-per-server=8", "--split=8", "--min-split-size=32M",
                "--connect-timeout=15", "--timeout=75", "--max-tries=8", "--retry-wait=3",
                "--summary-interval=0", "--console-log-level=warn", "--download-result=hide",
                "--dir", str(partial.parent), "--out", partial.name, *urls,
            ], check=True)
        else:
            if segmented:
                raise RuntimeError(f"aria2 is required to resume the segmented file {name}")
            try:
                curl(urls[0], *transfer)
            except subprocess.CalledProcessError:
                if len(urls) == 1:
                    raise
                print(f"Resuming {name} from Hugging Face after a mirror error", flush=True)
                curl(urls[-1], *transfer)

    if not matches(partial, file):
        partial.unlink()
        raise ValueError(f"checksum mismatch for {name}")
    partial.replace(target)
    print(f"Verified {name} ({file['size']:,} bytes)", flush=True)


def download(model, revision, source):
    root = Path.home() / ".local/share/activeppi"
    directory = root / "models" / model.replace("/", "--") / revision
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".download.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (directory / ".complete").is_file():
            print(directory, flush=True)
            return
        hf_repo = f"https://huggingface.co/{model}"
        hf_api = f"https://huggingface.co/api/models/{model}/tree/{revision}?recursive=true"
        files = manifest(directory / ".hf-manifest.json", hf_api)
        files = [file for file in files if file["type"] == "file"]
        mirror_hashes = {}
        if source == "modelscope":
            mirror_api = f"https://modelscope.cn/api/v1/models/{model}/repo/files?Revision=master&Recursive=true"
            try:
                listing = manifest(directory / ".modelscope-manifest.json", mirror_api)["Data"]["Files"]
            except subprocess.CalledProcessError:
                print("ModelScope metadata unavailable; resuming from Hugging Face", flush=True)
            else:
                mirror_hashes = {file["Path"]: file["Sha256"] for file in listing if file["Type"] == "blob"}
        local_aria2 = root / "aria2/usr/bin/aria2c"
        aria2 = []
        if local_aria2.is_file():
            aria2 = ["env", f"LD_LIBRARY_PATH={root / 'aria2/usr/lib/aarch64-linux-gnu'}", str(local_aria2)]
        elif binary := shutil.which("aria2c"):
            aria2 = [binary]
        engine = "segmented transfer" if aria2 else "parallel transfers"
        print(f"Downloading {len(files)} files for {model}@{revision} ({engine})", flush=True)
        files.sort(key=lambda file: file["size"] >= 128 * 2**20)
        with ThreadPoolExecutor(max_workers=8 if aria2 else 24) as executor:
            list(executor.map(lambda file: fetch(file, directory, f"{hf_repo}/resolve/{revision}/",
                                                 f"https://modelscope.cn/models/{model}/resolve/master/",
                                                 mirror_hashes, aria2), files))
        (directory / ".complete").touch()
        print(directory, flush=True)


if __name__ == "__main__":
    download(*sys.argv[1:])
