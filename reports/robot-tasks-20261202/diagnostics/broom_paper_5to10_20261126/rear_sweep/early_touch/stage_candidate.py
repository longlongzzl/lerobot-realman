"""Install the provisional touch penalty and its accounting in a fresh trial copy."""
import ast
import shutil
import sys
from pathlib import Path


def stage(root):
    if (root/'NATIVE_START.json').exists():
        raise ValueError("Select a fresh experiment copy")
    edits = {
        'train.py': ('from rear_sweep_reward import install as install_rear',
                     'from early_touch_reward import install as install_rear'),
        'ablation_hooks.py': (" + t['rear_push_pay']", " + t['rear_push_pay'] - t['early_broom_contact_cost']"),
        'trial_geometry_preflight.py': (" + terms['rear_push_pay']",
                                        " + terms['rear_push_pay'] - terms['early_broom_contact_cost']"),
    }
    files = {}
    for name, (old, new) in edits.items():
        path = root/name
        text = path.read_text()
        if new in text or text.count(old) != 1:
            raise ValueError(f"Unexpected {name} in the fresh rear-shaping trial")
        files[path] = text.replace(old, new)
        ast.parse(files[path])
    shutil.copyfile(Path(__file__).with_name('early_touch_reward.py'), root/'early_touch_reward.py')
    for path, text in files.items():
        path.write_text(text)


if __name__ == '__main__':
    stage(Path(sys.argv[1]).resolve())
