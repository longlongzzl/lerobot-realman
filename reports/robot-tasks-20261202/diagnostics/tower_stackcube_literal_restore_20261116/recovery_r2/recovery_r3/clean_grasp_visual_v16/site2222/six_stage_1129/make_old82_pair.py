from pathlib import Path
import ast
d=Path(__file__).resolve().parent
s=(d/'queue_first_pick82.py').read_text('utf8')
s=s.replace('eval_tower_sixstage_first_pick82_2222_20261130_r1','eval_tower_sixstage_previous_pick82_2222_20261130_r1')
i=s.index("weights=Path('/data4/py/diag_tower_sixstage_early_actor22_20261130')")
j=s.index('fixed=training',i)
s=s[:i]+"""rng_folder=Path('/data4/py/diag_tower_sixstage_early_actor22_20261130')
rng_cp=rng_folder/'actor.pt'
assert sha(rng_cp)==json.loads((rng_folder/'official.json').read_bytes())['sha']
cp=weights/'artifacts/native/milestone_0082.pt'
ev=json.loads((weights/'artifacts/native/evaluation_0082.json').read_bytes())
assert ev['training_model_step']==1007616 and ev['model_digest']=='59a9fc5caee44362b13954b7f969cb7a3299a8df83f6ac8426d9f98fd8c215d8'
"""+s[j:]
n=next(x.value.value for x in ast.parse(s).body if isinstance(x,ast.Assign) and getattr(x.targets[0],'id','')=='native_code')
m=n.replace("        random.setstate(cp['rng_python'])","""        rng_path=Path(spec['rng_checkpoint'])
        assert hashlib.sha256(rng_path.read_bytes()).hexdigest()==spec['rng_sha']
        common=torch.load(rng_path,map_location='cpu',weights_only=False)
        random.setstate(common['rng_python'])""").replace("np.random.set_state(cp['rng_numpy'])","np.random.set_state(common['rng_numpy'])").replace("torch.set_rng_state(cp['rng_torch'])","torch.set_rng_state(common['rng_torch'])").replace("torch.cuda.set_rng_state_all(cp['rng_cuda'])","torch.cuda.set_rng_state_all(common['rng_cuda'])\n        del common")
compile(m,'paired','exec')
s=s.replace('native_code='+repr(n),'native_code='+repr(m))
s=s.replace('recipe=dict(iteration=IT,','recipe=dict(rng_checkpoint=str(rng_cp),rng_sha=sha(rng_cp),iteration=IT,')
s=s.replace("source_files=[D/","source_files=[rng_cp,D/",1)
s=s.replace('Frozen first six-stage PPO checkpoint from HOME; measure physical reach, actual opening, alignment and grasp.','Frozen previous-reward PPO at the same step with common visual-reset RNG; measure reach, opening and grasp.')
compile(s,'old_pair','exec')
(d/'queue_previous_pick82.py').write_text(s,'utf8')
s=(d/'first_pick_stats.py').read_text('utf8').replace('eval_tower_sixstage_first_pick82_2222_20261130_r1','eval_tower_sixstage_previous_pick82_2222_20261130_r1').replace('07b4948b89bd5113292c7e9627625cb5654ba8789eebcc8c22b7592db224db51','59a9fc5caee44362b13954b7f969cb7a3299a8df83f6ac8426d9f98fd8c215d8')
s=s.replace("    out['passed']=True","""    match=json.loads((b/'eval_tower_sixstage_first_pick82_2222_20261130_r1/artifacts/REPORT.json').read_bytes())['scenes']
    assert [s['seed'] for s in match]==[s['seed'] for s in scenes]
    out['matched_initial_rgb']=sum(x==y for new,old in zip(match,scenes) for x,y in zip(new['first_rgb_sha256'],old['first_rgb_sha256']))
    out['passed']=True""")
(d/'previous_pick_stats.py').write_text(s,'utf8')

