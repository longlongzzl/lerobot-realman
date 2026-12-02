import os
def validate_runtime_env(c):
    if os.environ.get('STACK_LOGSTD_G') or float(os.environ.get('STACK_BOUND_C', '0')) != 0 or int(os.environ.get('STACK_CRITIC_WARM', '0')) != 0 or (float(os.environ.get('STACK_ACTOR_LR', '.0003')) != 0.0003):
        raise ValueError('inherited learning override rejected before native environment')
    if os.environ.get('STACK_LOG') != c['workdir'] + '/artifacts/native/original_stack_stats.jsonl':
        raise ValueError('original STACK_LOG must stay in this new artifact budget')
