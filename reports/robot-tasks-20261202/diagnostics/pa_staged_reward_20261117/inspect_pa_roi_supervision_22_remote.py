from pathlib import Path
from json import dumps
V=Path('/home/lpy/claude_exp/pa_simple_grasp_102k_22_20261125_r1')
S=Path('/home/lpy/claude_exp/pa_home_splitclip_20261101/pick_anything_v11_contact_approach_20261018')
def scan(path,expressions,pad=0):
    lines=path.read_text().splitlines()
    indices=sorted({j for i,line in enumerate(lines) if any(x in line for x in expressions)
                    for j in range(max(i-pad,0),min(i+pad+1,len(lines)))})
    return {str(i+1):lines[i] for i in indices}
print(dumps(dict(
    train=scan(V/'continuation_worker.py',('roi_loss','roi_optimizer.step(', 'roi_gradient','_stack_roi','binary_cross_entropy','loss_attn','area>','masks_from_infos'),3),
    environment=scan(S/'parent_v52.py', ('_append_visual_info(', '_segmentation_ids_by_roi[','self.obj =', 'self.object ='),1),
    frame=scan(V/'pa_grasp_training.py',('PHYSICAL_FIELDS =',),10)
), ensure_ascii=False))
