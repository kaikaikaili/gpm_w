#!/usr/bin/env python3
"""Download released weights and example cases listed in assets/assets.json."""

import argparse
import hashlib
import json
import os
import shutil
import urllib.error
import urllib.request


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url, dst, token=None, headers=None):
    req = urllib.request.Request(url, headers=headers or {})
    if token:
        req.add_header("Authorization", f"token {token}")
    with urllib.request.urlopen(req) as src, open(dst, "wb") as out:
        shutil.copyfileobj(src, out, 1 << 20)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", default="assets/assets.json")
    p.add_argument("--only", default=None, help="download a single asset by name")
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    with open(args.manifest) as f:
        manifest = json.load(f)

    for item in manifest["assets"]:
        if args.only and item["name"] != args.only:
            continue
        dst = item["path"]
        if os.path.exists(dst) and not args.force:
            if sha256(dst) == item["sha256"]:
                print(f"[skip] {dst} (verified)")
                continue
            print(f"[warn] {dst} exists with a different checksum, re-downloading")
        if not item["url"] or item["url"].startswith("REPLACE"):
            print(f"[todo] {item['name']}: set the release URL in {args.manifest}")
            continue
        os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
        print(f"[get ] {item['name']} -> {dst}")
        token = os.environ.get("GITHUB_TOKEN")
        try:
            fetch(item["url"], dst, token)
        except urllib.error.HTTPError as exc:
            # Private repositories return 404 on the browser download URL; the
            # release asset API endpoint works with a token instead.
            if exc.code != 404 or not token or not item.get("api_url"):
                raise
            fetch(item["api_url"], dst, token, {"Accept": "application/octet-stream"})
        digest = sha256(dst)
        status = "ok" if digest == item["sha256"] else "MISMATCH"
        print(f"[{status}] sha256={digest}")

    print("done")


if __name__ == "__main__":
    main()
