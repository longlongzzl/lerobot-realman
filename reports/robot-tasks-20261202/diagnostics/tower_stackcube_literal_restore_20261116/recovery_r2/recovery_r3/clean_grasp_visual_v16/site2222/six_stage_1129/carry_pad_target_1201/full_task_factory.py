"""Isolated full-task candidate. Native qualification is NOT performed.

Requires the original frozen asset directory explicitly; no hidden absolute path.
Old stage1/stage2 files are never edited. Root must review and stage dependencies.
"""
import ast, hashlib, pathlib, sys, types
from full_task_contract import ENV_ID, HORIZON, current_geometry, advance

def record_ordered_outcome(env, info, physical_success):
    """Report both the geometric benchmark and completion of the two legal releases."""
    info['physical_success'] = physical_success
    env.compute_dense_reward(None, None, info)
    info['success'] = env._stack_pairs.last_pair_rewards['full_ordered']


def install(asset_dir):
    import torch
    from mani_skill.utils.registration import register_env
    assets = pathlib.Path(asset_dir).resolve()
    source = assets / 'tower4_env.py'
    # Bind the exact reviewed input rather than accepting any similarly named file.
    reviewed = pathlib.Path(__file__).parent/'inputs/tower4_env.py'
    if source.read_bytes() != reviewed.read_bytes():
        raise RuntimeError('tower4 source differs from reviewed bytes')
    tree = ast.parse(source.read_text(encoding='utf-8-sig'))
    class Rewrite(ast.NodeTransformer):
        def visit_Constant(self,node):
            if node.value=='RM75Tower4Absolute':
                return ast.copy_location(ast.Constant('RM75TowerFullAbsolute'),node)
            return node
        def visit_Assign(self, node):
            if any(isinstance(t,ast.Name) and t.id=='ENV_ID' for t in node.targets):
                node.value=ast.Constant('_TowerFullTableBase-v1')
            if any(isinstance(t,ast.Name) and t.id=='stage' for t in node.targets):
                node.value=ast.Constant(1)  # original separated table A/B/C branch
            return self.generic_visit(node)
        def visit_ClassDef(self,node):
            if node.name=='Tower4AbsoluteRM75':
                for item in node.body:
                    if isinstance(item,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='uid' for t in item.targets):
                        item.value=ast.Constant('RM75TowerFullAbsolute')
            return self.generic_visit(node)
        def visit_If(self,node):
            # User requests absolute gripper; change only the private gripper
            # configuration. Table starts remain stage1, without reset banks.
            if any(isinstance(n,ast.ClassDef) and n.name=='Tower4AbsoluteRM75' for n in node.body):
                node.test=ast.Constant(True)
            return self.generic_visit(node)
    module=types.ModuleType('_tower_full_table_base');module.__file__=str(source)
    sys.modules[module.__name__]=module
    exec(compile(ast.fix_missing_locations(Rewrite().visit(tree)),str(source),'exec'),module.__dict__)
    Base=module.install()
    @register_env(ENV_ID,max_episode_steps=HORIZON)
    class TowerFull(Base):
        def __init__(self,*args,**kwargs):
            if kwargs.get('obs_mode','rgb+segmentation') != 'rgb+segmentation':
                raise ValueError('Full actor requires RGB; state observations forbidden')
            kwargs['obs_mode']='rgb+segmentation'
            if kwargs.get('reset_state_ratio',0):
                raise ValueError('No reset state pool in full task')
            for key,value in kwargs.items():
                if key.startswith('reset_state_path') and value:
                    raise ValueError('No reset state paths in full task')
            super().__init__(*args,**kwargs)

        def _before_control_step(self):
            # Reconcile an already-applied buffer before original camera DR
            # samples/writes a new pose. Never fetch after that new pose write.
            if self.gpu_sim_enabled and self.scene._needs_fetch:
                self.scene._gpu_fetch_all()
                self._tower_full_pending_fetch_count = getattr(self, "_tower_full_pending_fetch_count", 0) + 1
            return super()._before_control_step()

        def _clear_sim_state(self):
            # Fetch BEFORE parent writes reset velocities: a later fetch would
            # overwrite those writes with stale GPU values. No physics/RNG step.
            if self.gpu_sim_enabled and self.scene._needs_fetch:
                self.scene._gpu_fetch_all()
                self._tower_full_reset_fetch_count = getattr(self, '_tower_full_reset_fetch_count', 0) + 1
            return super()._clear_sim_state()

        def _get_obs_agent(self):
            # Exact frozen task getter: seven arm + one master gripper qpos,
            # then original controller target state. No qvel/object/phase.
            return super()._get_obs_agent()

        def _refresh_rois(self):
            # Reuse the original segmentation->bbox projection for all four
            # static semantic objects; no phase-dependent alias/ROI switching.
            self.register_roi('cube_c',self.cube_c)
            super()._refresh_rois()
            assert torch.equal(self._segmentation_ids_by_roi['cube_c'],torch.unique(self.cube_c.per_scene_id))

        def _get_obs_extra(self,info):
            target=self._get_arm_target_qpos()
            from release_history import ReleaseHistory
            if not hasattr(self,'_released_lower'):
                self._released_lower=ReleaseHistory(self._elapsed_steps)
            if 'phase_current' in info:
                self.compute_dense_reward(None,None,info)
            return dict(dist_to_rest_qpos=target-self.rest_qpos[:target.shape[-1]],
                        released_lower_history=self._released_lower.ready[:,None].to(target.dtype))

        def full_critic_observation(self):
            from full_task_contract import critic_observation
            actors=(self.physical_a,self.physical_b,self.cube_c)
            poses=torch.stack([a.pose.raw_pose for a in actors]+[self.agent.tcp.pose.raw_pose],1)
            info=self.evaluate()
            return critic_observation(poses,info['phase_current'],self._full_count)

        def begin_stage2(self,*args,**kwargs):
            raise RuntimeError('External stage transition forbidden in full task')

        def reset(self,*args,**kwargs):
            # Selected rows only, at most five 100-Scene settling attempts.
            # Base table partial-reset contact clear adds two Scene per attempt.
            all_ids=None
            prior_counters=(self._full_count.clone(),self._full_last.clone()) if hasattr(self,'_full_count') else None
            for attempt in range(5):
                from internal_reset_retry import internal_retry_scope
                with internal_retry_scope(self,attempt>0):
                    obs,info=super().reset(*args,**kwargs)
                ids=self._tower4_pending_ids
                if all_ids is None:all_ids=ids.clone()
                keep=torch.ones(self.num_envs,dtype=torch.bool,device=self.device)
                keep[ids]=False;keep=keep.nonzero().flatten()
                preserved={g:{k:v[keep].clone() for k,v in f.items()} for g,f in self.get_state_dict().items()} if len(keep) else None
                # Finish a previous GPU transaction BEFORE writing hold targets.
                if self.gpu_sim_enabled and self.scene._needs_fetch:
                    self.scene._gpu_fetch_all()
                for c in self.agent.controller.controllers.values():
                    if getattr(c,'_target_qpos',None) is not None:
                        c.set_drive_targets(c._target_qpos)
                # Raw Scene.step() only calls PhysX.step(); it does not upload
                # controller target buffers. Submit them before settling.
                if self.gpu_sim_enabled:
                    self.scene._gpu_apply_all()
                    self._tower_hold_target_apply_count = getattr(self,'_tower_hold_target_apply_count',0) + 1
                for _ in range(100):
                    self.scene.step()
                    if self.gpu_sim_enabled:self.scene._gpu_fetch_all()
                    if preserved is not None:
                        self.set_state_dict(preserved,keep)
                        if self.gpu_sim_enabled:self.scene._gpu_apply_all()
                actors=(self.physical_a,self.physical_b,self.cube_c)
                heights=torch.stack([a.pose.p[ids,2] for a in actors],1)
                expected=torch.tensor([.02,.025,.015],device=self.device)
                xy=torch.stack([a.pose.p[ids,:2] for a in actors],1)
                separated=torch.stack([(xy[:,i]-xy[:,j]).norm(dim=-1)>.06 for i,j in ((0,1),(0,2),(1,2))],1).all(-1)
                good=((heights-expected).abs()<.01).all(-1)&separated
                if bool(good.all()):
                    if hasattr(self,'_full_count'):
                        self._full_count[all_ids]=0;self._full_last[all_ids]=-1
                        if prior_counters is not None:
                            untouched=torch.ones(self.num_envs,dtype=torch.bool,device=self.device);untouched[all_ids]=False
                            self._full_count[untouched]=prior_counters[0][untouched]
                            self._full_last[untouched]=prior_counters[1][untouched]
                    self._elapsed_steps[all_ids]=0
                    if hasattr(self,'_stack_pairs'):
                        self._stack_pairs.reset(all_ids)
                    if hasattr(self,'_released_lower'):
                        self._released_lower.reset(all_ids)
                    info=self.get_info();obs=self.get_obs(info=info)
                    # get_info/evaluate may update counters: reset owns the final
                    # counter commit for ALL originally requested rows.
                    self._full_count[all_ids]=0;self._full_last[all_ids]=-1
                    if prior_counters is not None:
                        untouched=torch.ones(self.num_envs,dtype=torch.bool,device=self.device);untouched[all_ids]=False
                        self._full_count[untouched]=prior_counters[0][untouched]
                        self._full_last[untouched]=prior_counters[1][untouched]
                    return obs,self._append_visual_info(obs,info)
                if attempt==4:raise RuntimeError('Full table settling failed after five attempts')
                kwargs=dict(kwargs);kwargs['options']=dict(kwargs.get('options') or {},env_idx=ids[~good],reconfigure=False)

        def evaluate(self):
            # During constructor/reset the base needs its original table info.
            info=super().evaluate()
            if getattr(self,'_tower4_initializing',True):
                info['success']=torch.zeros(self.num_envs,dtype=torch.bool,device=self.device)
                return info
            actors=(self.physical_a,self.physical_b,self.cube_c)
            p=torch.stack([a.pose.p for a in actors],1)
            q=torch.stack([a.pose.q for a in actors],1)
            v=torch.stack([a.linear_velocity for a in actors],1)
            w=torch.stack([a.angular_velocity for a in actors],1)
            touch=torch.stack([self._compute_contact_mask(self.gripper_links,a) for a in actors],1)
            g=current_geometry(p,q,v,w,touch,self.agent.is_static(.2))
            if not hasattr(self,'_full_count'):
                self._full_count=torch.zeros(self.num_envs,dtype=torch.long,device=self.device)
                self._full_last=torch.full_like(self._full_count,-1)
            self._full_count,self._full_last,success=advance(self._full_count,self._full_last,self._elapsed_steps,g)
            info.update(g)
            info['gripper_cube_contacts'] = touch
            record_ordered_outcome(self, info, success)
            return info

        def _initialize_episode(self,env_idx,options):
            if hasattr(self,'_released_lower'):self._released_lower.reset(env_idx)
            super()._initialize_episode(env_idx,options)
            if hasattr(self,'_stack_pairs'):self._stack_pairs.reset(env_idx)

        def compute_dense_reward(self,obs,action,info):
            from literal_two_placements import StackCubeTwoPlacements
            if (not hasattr(self,'_stack_pairs') or self._stack_pairs.ab.cube_a is not self.physical_a
                or self._stack_pairs.ab.cube_b is not self.physical_b
                or self._stack_pairs.ca.cube_a is not self.cube_c):
                self._stack_pairs=StackCubeTwoPlacements(self)
            return self._stack_pairs.reward(obs,action,info)

        def compute_normalized_dense_reward(self,obs,action,info):
            return self.compute_dense_reward(obs,action,info)/8
    return TowerFull
