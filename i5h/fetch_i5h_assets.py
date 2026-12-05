"""Fetch or verify the i5H URDF and collision meshes from a pinned AUBO revision."""

import argparse
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

from check_models import MODEL_HASHES, MODEL_REVISION, MODEL_URL
from sim_support import UPSTREAM_REPO


MODEL_NAME = "aubo_i5H"
VENDOR_ROOT = MODEL_URL.removesuffix("/urdf")
MESH_ALIAS = b"../aubo_i5/collision/"
ALIAS_PATH = "meshes/aubo_i5H/collision"
MESH_DIR = "meshes/aubo_i5/collision"
MESH_SHA256 = {
    "link0.STL": "fc70e195eeb2e9281e17fc2f32bb418fbca28f7460919902ea2b86a3eef62d6c",
    "link1.STL": "b068360a0c5241568ea8f78a2523c059e96cc954b5a4f4e06c184189bcb6095b",
    "link2.STL": "a887276a3c3241c06cca8b41e86c6dd77496991a9fe29aaec7e83ec5aee0c361",
    "link3.STL": "92b2a48d0e3df35c344725066ccc00e8eb302d83a8037776915482c37ce91ce6",
    "link4.STL": "8922499305bc14a58823b3726b540c5e809a7771ef418823db915bc0b224db1b",
    "link5.STL": "859f746bf0ab64a84db7ffe52f04a346be03bd075b6f1b18b2a267fc57bc0ae2",
    "link6.STL": "e319fd5d4e51c1a5289cc79abafcb5b2a7952897059df428855dad5d60ebd2ab",
}


def asset_manifest() -> dict[str, tuple[str, str]]:
    """Map an on-disk name to the pinned vendor path and expected SHA-256."""
    return {
        f"{MODEL_NAME}.urdf": (f"urdf/{MODEL_NAME}.urdf", MODEL_HASHES[MODEL_NAME]),
        f"{ALIAS_PATH}.symlink": (ALIAS_PATH, sha256(MESH_ALIAS).hexdigest()),
        **{f"{MESH_DIR}/{name}": (f"{MESH_DIR}/{name}", digest) for name, digest in MESH_SHA256.items()},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    locations = parser.add_mutually_exclusive_group(required=True)
    locations.add_argument("--out", type=Path, help="New asset cache outside the repository")
    locations.add_argument("--check-existing", type=Path, help="Verify an existing cache without network access")
    args = parser.parse_args()
    cache = (args.out or args.check_existing).resolve()
    if args.out and (cache.exists() or cache.is_relative_to(UPSTREAM_REPO)):
        parser.error("--out must be a new directory outside the repository")

    assets = {}
    for name, (remote_path, expected) in asset_manifest().items():
        if args.check_existing:
            data = (cache / name).read_bytes()
        else:
            with urlopen(f"{VENDOR_ROOT}/{remote_path}", timeout=30) as response:
                data = response.read()
        if sha256(data).hexdigest() != expected:
            raise ValueError(f"SHA-256 does not match AUBO revision {MODEL_REVISION}: {name}")
        assets[name] = data

    if args.out:
        # Verify the complete set before creating a cache. Save the vendor symlink as its literal target text.
        cache.mkdir(parents=True, exist_ok=False)
        for name, data in assets.items():
            filename = cache / name
            filename.parent.mkdir(parents=True, exist_ok=True)
            with filename.open("xb") as stream:
                stream.write(data)
    print(f"Verified {len(assets)} AUBO assets from {MODEL_REVISION} in {cache}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
