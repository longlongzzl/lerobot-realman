from pathlib import Path
import json
base=Path('/data4/py')
job='eval_tower_sixstage_reward_readback_2222_20261129_r3'
a=base/job/'artifacts'
r=next(row for row in map(json.loads,(base/'claude_queue/queue.jsonl').read_bytes().splitlines()) if row['id']==job)
def read(path):
    return json.loads(path.read_bytes()) if path.exists() else {}
rep=read(a/'REPORT.json')
receipt=read(a/'EVALUATION_RECEIPT.json')
out=dict(status=r['status'],rc=r.get('exit_code'),gpu=r.get('gpu'),scenes=[s.get('reward_counts') for s in rep.get('scenes',[])],receipt=receipt.get('passed'))
if r['status'] in ('failed','completed','stopped','held','cancelled'):
    out['log']=(a/'native.log').read_bytes()[-2000:].decode(errors='replace') if (a/'native.log').exists() else ''
    if r['status']=='completed':
        assert r['exit_code']==0 and receipt['passed'] and receipt['episodes']==64
        assert receipt['optimizer_steps']==receipt['training_steps']==0 and (a/'TEARDOWN_READY.json').is_file()
        out['counts']=dict(zip(['red_reach','red_close','red_place','green_reach','green_close','green_place',
                     'collision','wrong_gripper','before_green_grasp','wrong_before_green_grasp','wrong_while_red_upright',
                     'legal_release_controls','arm_hit','wrong_block','wrong_block_only'],map(sum,zip(*out['scenes']))))
        out.pop('log',None)
print(json.dumps(out))
