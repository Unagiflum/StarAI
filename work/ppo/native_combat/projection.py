"""Isolated Python iteration controls. Only invoked inside the pause window."""
from contextlib import ExitStack
from dataclasses import asdict
import shutil

from work.ppo.performance_checkpoint import (training, plan_for, timed_method, timer, restore,
                                              file_hashes, synchronize)
from work.ppo.performance_learning import learner_hashes
from src.training.ppo import trainer, learner, rollout
from .panels import BASE
from .delivery import fly
from .window import append, write, profile_job


def planned_jobs(session):
    seeds = trainer.iteration_seeds(session.state['seed_base'],session.iteration,session.role)
    matches = trainer.training_matches(session.ship,trainer.SHIP_TYPE_CATALOG_ORDER,seeds)
    choices = session.opponents_for(matches)
    path = session._pilot_file(session.learner.pilot(),'schedule')
    return [rollout.RolloutJob(m,path,op,session.pace,session.fight_frames,
                               damage_rewards=session.damage_rewards)
            for m,(op,_) in zip(matches,choices,strict=True)]


def initialize(session,panel):
    shutil.copytree(panel/'populated'/'pool',session.pool.directory,dirs_exist_ok=True)
    session.pool.check_compatible()
    pilot = rollout.load_pilot(str(panel/'weights'/'Yehat.npz'))
    session.state.update(copy=trainer.pilot_arrays(pilot),seed_base=BASE,stage=trainer.STAGE_PPO)
    session._ensure_learner()


def projection(run,panel,device,n):
    import torch
    if device=='cuda' and not torch.cuda.is_available():
        write(run/'no-cuda.json',dict(available=False))
        return
    torch.set_num_threads(min(8,n))
    learner.configure_training(device)
    base = run/f'checkpoint-{device}'
    print('Preparing private',device,'critic state',flush=True)
    with trainer.open_pool(n) as pool:
        with training(run,base,device) as session:
            initialize(session,panel)
            for _ in range(learner.WARMUP_ITERATIONS):
                stats = session.iterate(pool,check=False)
                assert not stats.policy_updated
            synchronize(device)
        files = file_hashes(base)
        expected = None
        for index in range(3):
            restored = run/f'{device}-{index}'
            restore(base,restored,files)
            with training(run,restored,device) as session:
                plan = plan_for(session)
                if expected is None:
                    expected = plan
                    write(run/f'{device}-plan.json',plan)
                    # Separate pass, only used to estimate the tail of the work queue.
                    write(run/f'{device}-durations.json',fly(pool,profile_job,planned_jobs(session)))
                elif expected!=plan:
                    raise RuntimeError('PPO restore changed the plan')
                times = {}
                with ExitStack() as stack:
                    for obj,method,part in ((pool,'fly','dispatch'),(session.learner,'update','learning'),
                                            (session,'_save','save')):
                        stack.enter_context(timed_method(obj,method,times,part,device))
                    with timer(times,'iteration',device):
                        stats = session.iterate(pool,check=False)
                assert stats.policy_updated
                append(run/f'{device}.jsonl',dict(index=index,stats=asdict(stats),times=times,
                    hashes=learner_hashes(session.learner.state_dict()),runtime=session.runtime))
                print(device,index,'complete',flush=True)
