"""Create an isolated Stack HOME candidate; this script does not submit a job."""
import hashlib
import io
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parent
SCRATCH = ROOT.parents[1] / "tmp/stack_abs_retry_home_20261111"
VERSION = "RM75StackTowerGraspEpisodeHome-v1"


def edit(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Source anchor not unique: {old!r}")
    return text.replace(old, new, 1)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def patch_home(text):
    text = edit(text, "qpos[:, :7] - rest[:7]", "qpos[:, :7] - rest")
    text = edit(text, "    original_eval = cls.evaluate", """    original_eval = cls.evaluate
    original_obs_extra = cls._get_obs_extra""")
    text = edit(text, "            ENVIRONMENTS.append(self)", """            self._episode_home_qpos = torch.empty(self.num_envs, 7, device=self.device)
            ENVIRONMENTS.append(self)
        self._episode_home_qpos[idx] = self.agent.robot.get_qpos()[idx, :7]""")
    text = edit(text, """                    self._placed_bank = torch.load(Path(bank_path).parent/'placed_bank.pt',map_location=self.device,weights_only=False)""", """                    path = Path(bank_path).parent / 'placed_bank.pt'
                    self._placed_bank = torch.load(path, map_location=self.device, weights_only=False)
                    self._placed_home_qpos = read_placed_home(path, self._placed_bank, self.device)""")
    text = edit(text, "                d = torch.linalg.vector_norm(packed[:, 13:20] - self.rest_qpos[:7], dim=-1)",
                """                self._episode_home_qpos[target] = self._placed_home_qpos[picked]
                d = torch.linalg.vector_norm(packed[:, 13:20] - self._episode_home_qpos[target], dim=-1)""")
    text = edit(text, """        eligible, distance, speed = home_eligibility(stack_ok, self.agent.robot.get_qpos(),
                                                    self.agent.robot.get_qvel(), self.rest_qpos)""",
                """        qpos = self.agent.robot.get_qpos()
        eligible, distance, speed = home_eligibility(
            stack_ok, qpos, self.agent.robot.get_qvel(), self._episode_home_qpos)
        error = (qpos[:, :7] - self._episode_home_qpos).abs()
        info['home_actual_mean_abs'] = error.mean(-1)
        info['home_actual_max_abs'] = error.amax(-1)""")
    text = edit(text, "    def reset(self, *args, **kwargs):", """    def obs_extra(self, info):
        obs = original_obs_extra(self, info)
        if hasattr(self, '_episode_home_qpos'):
            obs['dist_to_rest_qpos'] = self._get_arm_target_qpos() - self._episode_home_qpos
        return obs

    def reset(self, *args, **kwargs):""")
    start = text.index("        home_reward = 7 + 3 *")
    end = text.index("        value = torch.where(placed", start)
    text = text[:start] + """        home_reward = stable_home_reward(info['home_actual_mean_abs'], info['touching_table'])
""" + text[end:]
    text = edit(text, "    cls.evaluate = evaluate\n", "    cls.evaluate = evaluate\n    cls._get_obs_extra = obs_extra\n")
    text = edit(text, "import torch\n", "import torch\nfrom episode_home import read_placed_home, stable_home_reward\n")
    return text


def main():
    with tarfile.open(SCRATCH / "stack_tower_grasp_fresh_package.tar") as source:
        files = {member.name: source.extractfile(member).read()
                 for member in source if member.isfile()}
    manifest = json.loads(files.pop("SOURCE_MANIFEST.json"))
    assert manifest == {name: digest(data) for name, data in files.items()}

    files["task_patch.py"] = patch_home(files["task_patch.py"].decode()).encode()
    files["episode_home.py"] = (ROOT / "episode_home.py").read_bytes()
    files["inputs/PLACED_HOME_TARGETS.json"] = (ROOT / "PLACED_HOME_TARGETS.json").read_bytes()
    home = json.loads(files["inputs/PLACED_HOME_TARGETS.json"])
    assert home["bank_sha256"] == digest(files["inputs/placed_bank.pt"])
    for name in ("runtime_install.py", "train_entry.py"):
        files[name] = files[name].replace(b"RM75StackTowerGrasp-v1", VERSION.encode())

    spec = json.loads(files["EXPERIMENT.json"])
    spec.update(task_version=VERSION,
                experiment_design="Episode-specific HOME target and mean absolute arm error "
                                  "during the existing stable released stack phase.",
                authorization=dict(authorized=False, reason="Offline HOME candidate only"))
    spec["home"].update(target="actual seven-joint episode start or paired placed-source reset",
                        shaped_term="8 - mean absolute joint error - 2 * table contact",
                        physical_hold_and_speed_acceptance=True)
    files["EXPERIMENT.json"] = json.dumps(spec, indent=2, ensure_ascii=False).encode()
    for name, data in files.items():
        if name.endswith(".py"):
            compile(data, name, "exec")
    files["SOURCE_MANIFEST.json"] = json.dumps({name: digest(data) for name, data in files.items()},
                                               indent=2).encode()
    archive = SCRATCH / "stack_episode_home_candidate.tar"
    with tarfile.open(archive, "w") as package:
        for name, data in files.items():
            member = tarfile.TarInfo(name)
            member.size = len(data)
            package.addfile(member, io.BytesIO(data))
    (ROOT / "task_patch.py").write_bytes(files["task_patch.py"])
    (ROOT / "EXPERIMENT.json").write_bytes(files["EXPERIMENT.json"])
    print(json.dumps(dict(candidate=str(archive), sha256=digest(archive.read_bytes()), files=len(files),
                          registered=False, ppo_updates=0)))


if __name__ == "__main__":
    main()
