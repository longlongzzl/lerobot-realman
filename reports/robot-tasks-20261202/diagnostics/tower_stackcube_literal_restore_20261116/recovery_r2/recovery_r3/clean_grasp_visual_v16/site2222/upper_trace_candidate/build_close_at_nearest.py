"""Test a jaw-only close at the nearest actually observed green pose in each recorded trajectory."""
import ast
from pathlib import Path

here=Path(__file__).resolve().parent
source=(here/'queue_sampled_credit_1640.py').read_text('utf8')
previous='diag_tower_stage_sampled_credit_1640_2222_20261126'
job='diag_tower_stage_green_jaw_only_1640_2222_20261126'

def once(body,old,new):
    if body.count(old)!=1:
        raise ValueError(old[:160])
    return body.replace(old,new)

files=next(n.value for n in ast.parse(source).body if isinstance(n,ast.Assign) and ast.unparse(n.targets[0])=='files')
old=next(ast.literal_eval(v) for k,v in zip(files.keys,files.values) if k.value=='long_entry.py')
native=once(old,"    handoff={}", """    handoff={}
    original_path=Path(spec['trace_report'])
    assert hashlib.sha256(original_path.read_bytes()).hexdigest()==spec['trace_report_sha']
    original=json.loads(original_path.read_bytes())
    reference=next(s for s in original['scenes'] if s['mode']==mode and s['seed']==seed)
    archive=original_path.parent/reference['trace']
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==reference['trace_sha']
    with np.load(archive,allow_pickle=False) as z:
        fields=z['fields'].tolist()
        old_trace=z['values']
    col=lambda key:old_trace[:,:,fields.index(key)]
    trigger=torch.full_like(end,-1000)
    planned={}
    for i in range(n):
        # Trace entries describe post-action positions. The next control starts at this known pose.
        qualified=(col('upper_actor')[:,i]>.5)&(col('supported')[:,i]>.5)&(col('active')[:,i]>.5)&(col('distance')[:,i]<=.025)
        indices=np.flatnonzero(qualified & (np.arange(len(qualified))+15<=reference['rows'][i]['end']))
        if len(indices):
            j=int(indices[np.argmin(col('distance')[indices,i])])
            trigger[i]=j+1
            planned[str(i)]=dict(control=j+2,distance_m=float(col('distance')[j,i]),raw_jaw=float(col('jaw')[j+1,i]))
    jaw_audit=[]
    link_names=[link.name for link in u.gripper_links]""")
native=once(native,"            if idx%4==0:frames.append", """            baseline_jaw=action[:,7].clone()
            pulse=(idx>=trigger)&(idx<trigger+14)&after
            for i in torch.where((idx==trigger)&after)[0].tolist():
                proof=planned[str(i)]
                distance=float((u.agent.tcp.pose.p[i]-u.cube_c.pose.p[i]).norm())
                assert abs(distance-proof['distance_m'])<1e-5 and abs(float(baseline_jaw[i])-proof['raw_jaw'])<2e-4
            arm=action[:,:7].clone()
            action[:,7]=torch.where(pulse,torch.ones_like(baseline_jaw),baseline_jaw)
            assert torch.equal(action[:,:7],arm)
            if idx%4==0:frames.append""")
native=once(native,"            close=torch.where(valid,torch.minimum(close,d),close)", """            raw_green=u.agent.is_grasping(u.cube_c)
            table=u._compute_contact_mask(u.gripper_links,u.table_scene.table)
            forces=[u.scene.get_pairwise_contact_forces(link,u.cube_c).norm(dim=-1) for link in u.gripper_links]
            relative=u.agent.tcp.pose.p-u.cube_c.pose.p
            jaw_audit.append(torch.stack([baseline_jaw,pulse,obs['state'][:,7],raw_green,table,
                                           bottom_clearance(u.cube_c.pose,.015),*relative.unbind(1),*forces],dim=1).cpu().numpy())
            close=torch.where(valid,torch.minimum(close,d),close)""")
native=once(native,"    rows=[]","""    extra=art/('jaw_%s_%d.npz'%(mode,seed))
    np.savez_compressed(extra,values=np.stack(jaw_audit),fields=['unmodified_jaw','pulse','actual_jaw_rad','raw_green','table','green_bottom','dx','dy','dz',*link_names])
    rows=[]""")
native=once(native,"return dict(trace=trace_file.name,", "return dict(jaw_trace=extra.name,jaw_sha=hashlib.sha256(extra.read_bytes()).hexdigest(),planned=planned,trace=trace_file.name,")
compile(native,'jaw_only_counterfactual','exec')
source=once(source,repr(old),repr(native))
source=once(source,"JOB="+repr(previous),"JOB="+repr(job))
before="recipe.update(modes=['new_upper','sample_0','sample_1','sample_2'])"
source=once(source,before,before+f"""
trace_work=Path('/data4/py')/{previous!r}
trace_art=trace_work/'artifacts'
trace_report=trace_art/'REPORT.json'
with (Q/'queue.jsonl').open() as stream:
    trace_job=next(r for line in stream if (r:=json.loads(line))['id']==trace_work.name)
assert trace_job['status']=='completed' and trace_job['exit_code']==0 and (trace_art/'TEARDOWN_READY.json').is_file()
trace_data=json.loads(trace_report.read_bytes())
assert trace_data['model']==recipe['model_digest'] and trace_data['donor_model']==recipe['donor_model']
recipe.update(trace_report=str(trace_report),trace_report_sha=sha(trace_report))
""")
source=once(source,'pins[str(cp)]=sha(cp)',"""pins[str(trace_report)]=sha(trace_report)
for scene in trace_data['scenes']:
    path=trace_art/scene['trace']
    assert sha(path)==scene['trace_sha']
    pins[str(path)]=scene['trace_sha']
pins[str(cp)]=sha(cp)""")
source=once(source,'Frozen upper actor mean and native Normal rollouts with observed rewards and critic values after a matched lower handoff',
    'Fourteen absolute close commands at the closest previously recorded qualified green pose, with all seven arm actions computed by the frozen actor')
compile(source,'queue_jaw_only','exec')
(here/'queue_close_at_nearest_1640.py').write_text(source,'utf8')
