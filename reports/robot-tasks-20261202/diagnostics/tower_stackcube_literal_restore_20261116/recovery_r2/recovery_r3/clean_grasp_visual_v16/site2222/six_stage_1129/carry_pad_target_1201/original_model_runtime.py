"""Pure shared frozen model runtime. No CUDA visibility assignment or CPU driver.
Functions below preserve the accepted CPU helper AST, not its process policy.
"""
import os,pathlib,json,hashlib,ast,types,sys,math,copy
from collections import defaultdict
from dataclasses import dataclass,field
from typing import Optional
import numpy as np
import torch
from torch import nn,optim
from torch.nn import functional as F
from torch.distributions import Normal
W=pathlib.Path(__file__).parent
SOURCE=W/'reference/working_stack_training.py'
EXPECTED='8b1b1197ebe92ed7c5492b1b18bd87ec248b917606d56367b356d05cb8b1af96'
sha=lambda b:hashlib.sha256(b).hexdigest()
def tensor_digest(state):
    h = hashlib.sha256()
    for k in sorted(state):
        v = state[k].detach().cpu().contiguous()
        h.update(k.encode())
        h.update(str(v.dtype).encode())
        h.update(str(tuple(v.shape)).encode())
        h.update(v.numpy().tobytes())
    return h.hexdigest()

def load_model_source():
    raw = SOURCE.read_bytes()
    assert sha(raw) == EXPECTED
    tree = ast.parse(raw)
    names = {'ROIPredictor', 'DualRoIAttnEncoderNCHW', 'AttnConvEncoderNCHW', 'NatureCNN', 'Agent', 'PPOArgs', 'DictArray'}
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name != 'train' or (isinstance(n, ast.ClassDef) and n.name in names)]
    mod = types.ModuleType('tower_frozen_model_cpu')
    sys.modules[mod.__name__] = mod
    mod.__dict__.update(np=np, torch=torch, nn=nn, optim=optim, F=F, Normal=Normal, math=math, Optional=Optional, dataclass=dataclass, field=field, defaultdict=defaultdict, copy=copy, _so=os, _sj=json, _sm=math, __file__=str(SOURCE))
    code = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)] + nodes, type_ignores=[])
    exec(compile(ast.fix_missing_locations(code), str(SOURCE), 'exec'), mod.__dict__)
    return mod
