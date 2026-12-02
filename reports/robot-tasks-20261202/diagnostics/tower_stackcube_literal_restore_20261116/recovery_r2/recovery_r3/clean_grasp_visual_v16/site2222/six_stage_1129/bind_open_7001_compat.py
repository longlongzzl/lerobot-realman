from pathlib import Path
h=Path(__file__).resolve().parent
p=h/'make_7001_comparison.py';s=p.read_text('utf8')
marker="for obj in (s,r):"
block="""report=json.loads((d/'verify_7001_adam_diff.result.json').read_bytes())['data']
assert report['torch']=='2.8.0+cu128' and report['adam']==0 and report['groups']==[dict(extra={'decoupled_weight_decay':False},missing={},different=[])]*2
host_bridge=b['action_domain_training_bridge.py']
key=b"  if optimizer.state_dict()['param_groups']!=cp['optimizer']['param_groups']:raise ValueError('original Adam groups')"
i=host_bridge.index(b'  # Torch 2.8 serializes')
j=host_bridge.index(key,i)
assert a['action_domain_training_bridge.py'].count(key)==1 and b"saved_group['decoupled_weight_decay']=False" in host_bridge[i:j]
a['action_domain_training_bridge.py']=a['action_domain_training_bridge.py'].replace(key,host_bridge[i:j]+key)
"""
assert s.count(marker)==1
p.write_text(s.replace(marker,block+marker),'utf8')

