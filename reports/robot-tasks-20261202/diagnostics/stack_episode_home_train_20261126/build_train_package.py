"""Seal the tested episode-HOME candidate for one fresh 3M trial."""
import hashlib
import io
import json
from pathlib import Path
import tarfile

here = Path(__file__).resolve().parent
scratch = here.parents[1] / "tmp/stack_abs_retry_home_20261111"
limit = 3_000_000
batch = 128 * 96
rounds = limit // batch


def sha(data):
    return hashlib.sha256(data).hexdigest()


with tarfile.open(scratch / "stack_episode_home_candidate.tar") as archive:
    files = {member.name: archive.extractfile(member).read()
             for member in archive if member.isfile()}
old_manifest = json.loads(files.pop("SOURCE_MANIFEST.json"))
assert old_manifest == {name: sha(data) for name, data in files.items()}
spec = json.loads(files["EXPERIMENT.json"])
audit = json.loads((here.parent / "stack_episode_home_20261126/CPU_HOME_WIRING.json").read_text())
assert audit["passed"] and audit["paired_placement_rows"] == 219
assert spec["parent_checkpoint"] is None and spec["initialization"] == "random_model_empty_adam"
spec["batch"].update(rounds=rounds, planned_model_steps=rounds * batch,
                     max_optimizer_updates=rounds * 32 * 8)
spec["authorized_model_step_cap"] = limit
spec["authorization"] = dict(authorized=True, user_instruction="开训啊",
                             initial_training_cap=limit,
                             reason="Fresh Stack scratch run under the established 3M trial budget")
files["EXPERIMENT.json"] = json.dumps(spec, ensure_ascii=False, indent=2).encode()
for name, data in files.items():
    if name.endswith(".py"):
        compile(data, name, "exec")
files["SOURCE_MANIFEST.json"] = json.dumps({name: sha(data) for name, data in files.items()},
                                           indent=2).encode()
out = scratch / "stack_episode_home_train_package.tar"
with tarfile.open(out, "w") as archive:
    for name, data in files.items():
        member = tarfile.TarInfo(name)
        member.size = len(data)
        archive.addfile(member, io.BytesIO(data))
(here / "EXPERIMENT.json").write_bytes(files["EXPERIMENT.json"])
print(json.dumps(dict(batch=batch, rounds=rounds, model_steps=rounds * batch,
                      update_slots=rounds*32*8, package_sha256=sha(out.read_bytes()))))
