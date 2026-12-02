"""Bind the existing 2222 PhysX binary before creating any environment."""
from pathlib import Path
import runpy
import sys

import sapien.physx as physx

import physx_readonly_runtime as loader


def configure():
    spec = dict(path=loader.SO, bytes=loader.SO_BYTES, sha256=loader.SO_SHA,
                version=loader.VERSION, loader_source_sha256=loader.SOURCE_SHA,
                shared_existing_readonly=True)
    return {k: v for k, v in loader.install(physx, spec).items() if k != 'original'}


if __name__ == '__main__':
    configure()
    script = Path(sys.argv[1])
    assert script.name in ('run_paper.py', 'run_training_paper.py') and script.parent == Path('.')
    sys.argv = sys.argv[1:]
    runpy.run_path(str(script), run_name='__main__')
