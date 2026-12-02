"""Build the equal-step, learned-policy comparison without modifying either training job."""
from pathlib import Path
import sys

here=Path(__file__).resolve().parent
site=here.parents[2]
it=int(sys.argv[1])
assert it>0
header=(site/'independent_credit_formal_entry.py').read_text('utf8').split('def rank(scene,lane):')[0]
old=(here.parent/'held_target_response_body.py').read_text('utf8')
rng=old[old.index('def rng_state():'):old.index('def rollout(')]
native=header+rng+(here/'paired_learned_carry_body.py').read_text('utf8')
compile(native,'paired_learned_carry','exec')
source=(here.parent/'queue_natural_green_release.py').read_text('utf8').replace('diag_tower_natural_green_release_1640_2222_20261126',
    'diag_tower_paired_learned_carry_%04d_2222_20261126'%it)
a=source.index("files={'long_entry.py'")
b=source.index("(W/'inputs').mkdir",a)
source=source[:a]+"files={'long_entry.py':"+repr(native)+",'site_entry.py':(D/'site_entry.py').read_text()}\n"+source[b:]
a=source.index("recipe.update(seeds=");b=source.index("\nspec={",a)
selection="""
IT=ITERATION
candidate=Path('/data4/py/codex_tower_green_postlift_stack_s1_2222_20261126_r1')
matched={}
extra={}
for k,w,version in [('old',D,'tower_phase_handoff_v1'),('new',candidate,'tower_green_postlift_stack_v1')]:
    formal=w/'artifacts/native'/('evaluation_%04d.json'%IT)
    ff=json.loads(formal.read_bytes())
    assert ff['iteration']==IT and ff['training_model_step']==IT*12288 and ff['reward_version']==version
    weight=w/'artifacts/native'/('milestone_%04d.pt'%IT)
    if not weight.is_file():
        name='released_roles_ref095' if k=='old' else 'green_postlift'
        folder=Path('/data4/py')/('diag_tower_%s_checkpoints_2222_20261126'%name)
        notes=[j for path in folder.glob('*.json') if (j:=json.loads(path.read_bytes()))['iteration']==IT and j['model']==ff['model_digest']]
        assert notes,'No immutable matching checkpoint'
        weight=Path(notes[0]['checkpoint'])
        assert sha(weight)==notes[0]['sha']
    matched[k]=dict(path=str(weight),sha256=sha(weight),model=ff['model_digest'],step=ff['training_model_step'])
    extra[str(weight)]=sha(weight);extra[str(formal)]=sha(formal)
for fn in ('TRAIN_CONFIG.json','TRAIN_ENV.json','model_runtime.py','actor_phase_routes.py','actor_target_roles.py','actor_release_roles.py','release_history.py','full_task_factory.py','full_private_bridge.py'):
    assert (candidate/fn).read_bytes()==(D/fn).read_bytes(),fn
    extra[str(candidate/fn)]=sha(candidate/fn)
matched['donor']=dict(path=str(cp),sha256=sha(cp),model=ev['model_digest'],step=1640*12288)
recipe.update(seeds=src['evaluation_seeds'],learners=matched,conditions=['old','new'],common_prefix='frozen neural HOME policy through supported green lift')
""".replace('ITERATION',str(it))
source=source[:a]+selection+source[b:]
source=source.replace('pins[str(official)]=sha(official)','pins.update(extra)\npins[str(official)]=sha(official)')
a=source.index("method='");b=source.index("',seed=30001",a)
source=source[:a]+"method='Pair two equal-step learned policies at the same physical green lift produced by a frozen learned prefix from HOME. Compare their subsequent unaided arm and jaw commands. No optimizer and no scripted motor actions."+source[b:]
source=source.replace("measured_peak_mib=oldrow['measured_peak_mib']", "measured_peak_mib=oldrow['measured_peak_mib']+256")
source=source.replace('picked = visible[0]','picked = next((gpu for gpu in visible if gpu != 1), visible[0])')
source=source.replace('visible = []','visible = []\nempty_card_decisions = {}')
marker='if not dispatcher.admission(dict(row), gpu, uuid, total, free, [])[0]:'
assert source.count(marker)==1
source=source.replace(marker,"decision = dispatcher.admission(dict(row), gpu, uuid, total, free, [])\n            empty_card_decisions[gpu]=[str(x)[:200] for x in decision]\n            if not decision[0]:")
source=source.replace("'eligible': visible", "'eligible': visible, 'empty_card_decisions': empty_card_decisions")
compile(source,'queue_paired_learned','exec')
(here/('queue_paired_learned_%04d.py'%it)).write_text(source,'utf8')
