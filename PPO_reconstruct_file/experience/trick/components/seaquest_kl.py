"""仅用于 Seaquest 重放。训练走修正后的 PPO，旧 KL 只做对照，异常时存证。"""
import json
from pathlib import Path

from experience.trick.PPO2 import PPO as BasePPO
import torch
from torch.distributions import Categorical, kl_divergence
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def scalars(folder):
    log = EventAccumulator(str(folder), size_guidance={'scalars': 0}).Reload()
    return {tag: [(x.step, x.value) for x in log.Scalars(tag)] for tag in log.Tags()['scalars']}


def compare_prefix(previous, current):
    """保留原日志写出的所有步号及数值，忽略时间戳。"""
    old, new = scalars(previous), scalars(current)
    differences = {}
    for tag, values in old.items():
        replay = new.get(tag, [])
        if replay[:len(values)] != values:
            differences[tag] = next((a[0] for a, b in zip(values, replay) if a != b),
                                    values[min(len(replay), len(values) - 1)][0])
    return dict(tags=len(old), different_tags=differences, last_old=old['Policy/KL_old_new'][-1][0])


def diagnose(old, new, actions, step, folder, states, model):
    """两种计算共用同一份前向结果。按批次保存完整分布，首个异常再保存状态和网络权重。"""
    legacy = kl_divergence(old, new)
    stable = (old.probs * (old.logits - new.logits)).sum(-1)
    bad = ~torch.isfinite(legacy)
    if not bad.any():
        if not torch.equal(legacy, stable):
            raise ArithmeticError('Finite old and corrected KL differ')
        return

    pairs = (old.probs > 0) & (new.probs == 0) & torch.isfinite(new.logits)
    p64 = Categorical(logits=old.logits.double())
    q64 = Categorical(logits=new.logits.double())
    reference = kl_divergence(p64, q64)
    sample = actions.reshape(-1).long()
    events = folder / 'kl_events.jsonl'
    first = not events.exists()
    snapshot = dict(step=step, actions=sample, old_logits=old.logits, new_logits=new.logits,
                    old_probs=old.probs, new_probs=new.probs, original_kl=legacy,
                    direct_kl=stable, reference_kl=reference)
    if first:
        snapshot.update(states=states, actor=model.P.state_dict(), critic=model.V.state_dict())
    torch.save(snapshot, folder / f'bad_{step}.pt')
    i, j = pairs.nonzero()[0].tolist() if pairs.any() else (int(bad.nonzero()[0, 0]), 0)
    row = dict(iteration=step, legacy=str(legacy.mean().item()), bad_states=int(bad.sum()),
               pairs=int(pairs.sum()), sampled_bad=int(pairs.gather(1, sample[:, None]).sum()),
               same_rows=torch.equal(bad, pairs.any(-1)), params_finite=all(
                   bool(torch.isfinite(p).all()) for p in model.parameters()),
               logits_finite=bool(torch.isfinite(old.logits).all() and torch.isfinite(new.logits).all()),
               index=i, action=j, sampled=int(sample[i]), logp=old.logits[i,j].item(),
               logq=new.logits[i,j].item(), p32=old.probs[i,j].item(),
               q32=new.probs[i,j].item(), q64=q64.probs[i,j].item(),
               direct=stable.mean().item(), reference=reference.mean().item(),
               max_error=(stable-reference).abs().max().item())
    row['confirmed'] = bool(row['same_rows'] and row['params_finite'] and row['logits_finite']
                            and (q64.probs[pairs] > 0).all() and torch.isposinf(legacy[bad]).all()
                            and torch.allclose(stable.double(), reference, atol=2e-5, rtol=1e-4))
    with events.open('a', encoding='utf-8') as out:
        print(json.dumps(row), file=out)
    print('KL_CAPTURE', row, flush=True)
    if not row['confirmed']:
        raise ArithmeticError('Unexpected KL discrepancy, see snapshot')


class PPO(BasePPO):
    @torch.no_grad()
    def track_update(self, states, actions, old_dist, old_log_probs, values, returns, grad_norms):
        folder = Path(self.config['log_dir'])
        previous = Path(self.config['kl_reference'])
        if self.learn_iterations == 1:
            cfg = json.loads((previous / 'config.json').read_text(encoding='utf-8'))
            current = json.loads((folder / 'config.json').read_text(encoding='utf-8'))
            # 旧单环境日志未显式记录这些运行参数。补齐当时的默认值，再对比所有字段。
            for run in (cfg, current):
                run.setdefault('num_workers', 1)
                run.setdefault('agent_class', 'PPO')
                run.setdefault('num_envs', 1)
                run.setdefault('env_seeds', [run['seed']])
                run.setdefault('use_speed', False)
            keys = (cfg.keys() | current.keys()) - {'kl_reference', 'log_dir'}
            changed = [k for k in keys if cfg.get(k) != current.get(k)]
            if changed:
                raise ValueError(f'Changed training configuration: {changed}')
            self.check_step = scalars(previous)['Policy/KL_old_new'][-1][0] + 1

        # 只在 track_update 内捕获一次 Actor 输出，避免额外的 CNN 推理或重新采样。
        outputs = []
        with self.P.register_forward_hook(lambda module, inputs, output: outputs.append(output)):
            super().track_update(states, actions, old_dist, old_log_probs, values, returns, grad_norms)
        logits, = outputs
        diagnose(old_dist, Categorical(logits=logits), actions, self.learn_iterations,
                 folder, states, self.P_model)
        if self.learn_iterations == self.check_step:
            self.writer.flush()
            check = compare_prefix(previous, folder)
            log = folder / 'kl_events.jsonl'
            first = json.loads(log.read_text(encoding='utf-8').splitlines()[0]) if log.exists() else None
            check['first_event'] = first
            check['reproduced'] = bool(first and first['confirmed'] and not check['different_tags']
                                       and first['iteration'] == self.check_step)
            (folder / 'prefix_check.json').write_text(json.dumps(check, indent=2), encoding='utf-8')
            print('PREFIX_CHECK', check, flush=True)
