from pathlib import Path
here=Path(__file__).resolve().parent
base=here.parent/'red_topple_1127'
old='green_postlift_red_topple_s1_2222_20261127_r1'
new='six_stage_contact_s1_2222_20261129_r3'
old_version='tower_green_postlift_red_topple_v1'
new_version='tower_six_stage_contact_v1'
def adapt(name):
    s=(base/name).read_text('utf8')
    return s.replace(old,new).replace('green_postlift_stack_s1_2222_20261126_r1',old).replace(old_version,new_version).replace('tower_green_postlift_stack_v1',old_version).replace('UPPER_TRAINING_EXPOSURE.jsonl','SIX_STAGE_EXPOSURE.jsonl')
def emit(file,code):
    compile(code,file,'exec');(here/file).write_text(code,'utf8')
emit('read_training.py',adapt('watch_carry_training.py').replace('carry_exposure=', 'phase_exposure='))
emit('preserve_training.py',adapt('preserve_carry_weights.py').replace('diag_tower_red_topple_checkpoints_2222_20261127','diag_tower_six_stage_checkpoints_2222_20261129').replace("('stable_tower','released_top_pose','held_top_pose','within_xy20','clean_carry')","('full_ordered','stage_6','stage_5','stage_4')"))
finish=adapt('verify_carry_finished.py').replace("upper['observed_controls']==upper['model_step']==29995008","upper['controls']==sum(upper['counts']['stage_'+str(i)] for i in range(1,7))==29995008")
emit('verify_training.py',finish)

