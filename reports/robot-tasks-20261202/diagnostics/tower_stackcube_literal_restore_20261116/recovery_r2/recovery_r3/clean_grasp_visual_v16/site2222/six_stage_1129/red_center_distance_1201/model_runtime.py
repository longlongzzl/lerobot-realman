from original_model_runtime import *
from original_model_runtime import load_model_source as _original_load
from action_domain import stable_agent_class
from actor_box_routes import with_actor_boxes
from actor_phase_routes import with_actor_phase
from actor_release_roles import with_release_roles

def load_model_source():
 m=_original_load()
 m.Agent=with_release_roles(with_actor_phase(with_actor_boxes(stable_agent_class(m.Agent))))
 return m
