from pathlib import Path
import subprocess,json,os
w=Path('/home/lpy/claude_exp/ours_tower_six_stage_contact_s1_22_20261130_r1')
src=(w/'verify_six_stage.py').read_text()
i=src.index('    # Dropping beside')
src=src[:i]+"""
    # Five same-centre drops, held approach from above and an open gripper in free flight.
    rgb=torch.tensor([.010,.015,.020,.030,.050])
    red.pose.p[:]=blue.pose.p
    red.pose.p[:,2]+=.045+.040
    tcp.copy_(red.pose.p);tcp[:,2]+=.012
    step()
    red.pose.p[:,2]=blue.pose.p[:,2]+.045+rgb
    tcp.copy_(red.pose.p);tcp[:,2]+=.012
    step()
    assert u._stack_pairs.over_goal.all()
    jaw[:,7]=0.
    held[id(red)][:]=False
    # Time between consecutive checked post-physics states is one 50 ms control.
    ready=[]
    first_in_air=[]
    for i in range(1,16):
        gap=(rgb-.5*9.81*(.05*i)**2).clamp(min=0.)
        red.pose.p[:,2]=blue.pose.p[:,2]+.045+gap
        forces(red,blue)[:,2]=(gap<=0).float()
        step()
        if i==1:first_in_air=gap.tolist()
        ready=u._released_lower.ready.tolist()
    return dict(trial='centered_clean_freefall',initial_gap_mm=(rgb*1000).tolist(),
                first_unheld_gap_mm=[v*1000 for v in first_in_air],handoff=ready,collision=u._stack_pairs.last_pair_rewards['collision'].tolist())
print(json.dumps(verify()))
"""
p=subprocess.run(['/home/lpy/anaconda3/envs/maniskill3/bin/python','-B','-c',src],cwd=str(w),env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1'),stdout=subprocess.PIPE,stderr=subprocess.PIPE)
if p.returncode:raise RuntimeError(p.stderr.decode()[-1300:])
print(p.stdout.decode().strip())
