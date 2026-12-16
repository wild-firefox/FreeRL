"""在临时目录从真实的第 2442 次权重出发，比较下一批的完整动作、回报和模型。"""
import tempfile
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from experience.trick.experiments.train_seaquest_10m import HERE, START, EpisodeCheckpoint, prepare, train, torch


class StopTest(Exception):
    pass


class Probe(EpisodeCheckpoint):
    def after_update(self, agent):
        super().after_update(agent)
        if agent.learn_iterations == START + 2:
            self.result = (agent.state.clone(), agent.P_model.state_dict(), agent.optim.state_dict(),
                           agent.episode_num, agent.episode_reward, agent.eval_history[-1],
                           agent.train_env.actions, agent.eval_env.actions, torch.get_rng_state())
            raise StopTest


def check(x,y):
    if torch.is_tensor(x):
        assert torch.equal(x,y)
    elif isinstance(x,dict):
        assert x.keys()==y.keys()
        for key in x: check(x[key],y[key])
    elif isinstance(x,(tuple,list)):
        assert len(x)==len(y)
        for a,b in zip(x,y): check(a,b)
    else:
        assert x==y


def exercise(folder, use_speed):
    cfg, opt=prepare(0,folder)
    cfg['use_speed'] = use_speed
    probe=Probe(folder,opt.model,opt.elapsed/60)
    try:
        train(0,cfg,probe)
    except StopTest:
        return probe.result
    raise RuntimeError('Unexpectedly ran past the two-step probe')


def test_resume():
    torch.set_num_threads(1)
    for use_speed in (False, True):
        with tempfile.TemporaryDirectory(dir=HERE/'logs') as tmp:
            folder=Path(tmp)
            expected=exercise(folder, use_speed)
            actual=exercise(folder, use_speed)
            check(expected,actual)
            print('PASS 2442 -> 2443 -> 2444 / resume 2443 -> 2444', use_speed, expected[5])


if __name__=='__main__':
    test_resume()
