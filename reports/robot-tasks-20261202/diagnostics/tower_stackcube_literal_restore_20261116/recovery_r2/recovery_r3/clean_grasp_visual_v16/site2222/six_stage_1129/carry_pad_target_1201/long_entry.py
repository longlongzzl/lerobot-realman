import os,sys,json,time,hashlib
from pathlib import Path
W=Path(__file__).resolve().parent;c=json.loads((W/'LONG_SPEC.json').read_text());a=W/'artifacts'
assert os.environ.get('TOWER_LONG_NONCE')==c['nonce'] and os.environ['CUDA_VISIBLE_DEVICES'] == os.environ['TOWER_SELECTED_GPU_UUID']
for name,want in json.loads((W/'SOURCE_SHA256.json').read_text()).items():assert hashlib.sha256((W/name).read_bytes()).hexdigest()==want,name
from artifact_fence import fence
os.chdir(a/'private_run');import tempfile;tempfile.tempdir=str(a/'cache/tmp');fence(a)
import torch,sapien
assert torch.__version__=='2.6.0+cu124' and not torch.cuda.is_initialized()
torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
from physx_readonly_runtime import install as install_physx
install_physx(sapien.physx,c['physx_shared_library']);sapien.render.set_imgui_ini_filename(str(a/'cache/imgui.ini'))
from process_control import identity
c['native_identity']=identity(os.getpid())
from tower_io import IO
from six_stage_training import Context,load_training_module
io=IO(c);ctx=Context(c,io.emit,io.save);m=load_training_module(ctx)
args=m.PPOArgs()
for k,v in json.loads((W/'TRAIN_CONFIG.json').read_text())['trainer_args'].items():setattr(args,k,v)
args.exp_name='tower_camera_boxes_fresh_seed1';args.evaluate=False;args.include_state=True;args.env_kwargs=json.loads((W/'TRAIN_ENV.json').read_text())
yielded=None
try:
 m.train(args);result=ctx.finish()
except RuntimeError as error:
 # Only the existing complete-checkpoint interface may take this exit.
 # Other failures retain their original error semantics.
 request=Path(c['queue'])/(c['id']+'.yield.json');ready=a/'native/YIELD_READY.json'
 if str(error)!='original higher-priority yield after full checkpoint; no auto resume/refund' or not request.exists() or not ready.exists():raise
 rq=json.loads(request.read_bytes());yielded=json.loads(ready.read_bytes())
 if rq.get('id')!=c['id'] or not yielded.get('requires_root_review') or yielded['iteration']!=ctx.iteration:raise
 cp=yielded['checkpoint'];path=Path(cp['path']).resolve();path.relative_to((a/'native').resolve())
 if cp['model_step']!=ctx.iteration*12288 or hashlib.sha256(path.read_bytes()).hexdigest()!=cp['sha256']:raise
finally:ctx.close()

torch.cuda.synchronize();io.emit('TEARDOWN_READY.json',dict(envs_closed=True,cuda_synchronized=True,original_stack_explicit_exit=True,controlled_yield=yielded is not None))
if yielded is not None:
 io.emit('CONTROLLED_YIELD_RESULT.json',dict(passed=True,controlled_yield=True,full_stage_completed=False,iteration=ctx.iteration,checkpoint=yielded['checkpoint'],budget=ctx.budget.snapshot(),no_refund=True,requires_root_review=True,task_success_not_implied=True))
sys.stdout.flush();sys.stderr.flush();os._exit(0)
