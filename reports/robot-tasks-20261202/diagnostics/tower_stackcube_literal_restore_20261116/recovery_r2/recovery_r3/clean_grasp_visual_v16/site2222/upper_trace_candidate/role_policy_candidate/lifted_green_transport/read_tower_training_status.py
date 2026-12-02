"""Read the Tower training entries in the scheduler that owns the completed run."""
import json
from pathlib import Path

queue = Path('/data4/py/claude_queue/queue.jsonl')
entries = [json.loads(line) for line in queue.read_bytes().splitlines() if line.strip()]
current_id = 'ours_tower_green_postlift_stack_s1_2222_20261126_r1'
index = next(i for i, row in enumerate(entries) if row['id'] == current_id)

def tower_training(row):
    return ('tower' in (str(row.get('task', '')) + ' ' + row['id']).lower()
            and (row.get('training_job') is True or row['id'].startswith('ours_tower_')))

def describe(row):
    return {key: row.get(key) for key in ('id', 'status', 'gpu', 'exit_code')}

active_states = {'queued', 'ready', 'pending', 'running', 'starting', 'held', 'retrying'}
print(json.dumps(dict(previous=describe(entries[index]),
                      active=[describe(row) for row in entries if tower_training(row) and row.get('status') in active_states],
                      newer=[describe(row) for row in entries[index + 1:] if tower_training(row)])))
