from pathlib import Path
import sys,json,inspect
q=Path('/data-training/zz/claude_robot_rl/out/dispatcher_ops16');sys.path.insert(0,str(q));import unified_dispatcher as d
for f in [d.allocator_requires_empty_gpu,d.allocator_check_empty_gpu]:
 print(inspect.getsource(f)[:6000])
p=Path('/data-training/zz/claude_robot_rl/claude_gpu_leases/gpu1_claude_pa_home_v9r_s1/owner.json');print(p.read_text()[:1700])
for pid in [696972]:
 p=Path('/proc')/str(pid);print(pid,(p/'cmdline').read_bytes().decode(errors='replace').replace('\0',' ')[:350] if p.exists() else 'absent')

