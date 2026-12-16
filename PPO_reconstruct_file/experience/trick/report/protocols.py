"""将公开成绩与可确认的参数、代码邻近默认值及硬件证据按任务关联。"""
from collect import DATA, group, records, write_csv
from tables import table, fmt
from resources import public_hardware


def public_protocols(runs):
    configs={r['实现与场景']:r for r in records(DATA/'recipes.csv')}
    observed=group(runs,'shift')['SB3']
    rows=[]
    rendered=[]
    for b in records(DATA/'benchmarks.csv'):
        name,env,budget=b['实现'],b['任务'],b['预算']
        score=b['公开回报']
        device=minutes='未核实'
        recipe=''
        url=b['来源']
        outcome_url=b['来源']
        if name=='SB3 模型卡':
            evidence='模型卡'
            if env=='BipedalWalker-v3':
                recipe='Zoo Walker v3'
                tricks='MLP，向量环境。卡片列出 norm_obs=True、norm_reward=False，未推断训练期间全部包装'
            elif env=='LunarLander-v2':
                params='16×1024，64×4，γ 0.999，λ 0.98，熵 0.01。LR 与 clip 未列'
                tricks='MlpPolicy，未开 VecNormalize。保留 v2 版本标签'
            elif env=='SeaquestNoFrameskip-v4':
                params='8×128，256×4，LR 2.5e−4 和 clip 0.1 线性衰减，熵 0.01'
                tricks='CnnPolicy，4 帧堆叠，NoFrameskip-v4 包装'
            else:
                raise ValueError(env)
        elif name=='SB3 社区模型':
            device='CPU，型号未列'
            evidence='模型卡'
            params='每环境 1024，64×4，γ 0.999，λ 0.98，熵 0.01。环境数、LR 与 clip 未列'
            tricks='MlpPolicy，20 回合确定性评估。模型卡未确认训练归一化设置'
        elif name.startswith('ElegantRL'):
            single=budget=='79.7 万步'
            recipe='ElegantRL Walker '+('单环境' if single else '向量')
            device='日志 ID 0，型号未列'
            minutes='14.28（857 秒）' if single else '21.30（1,278 秒）'
            evidence='相邻函数'
            url=configs[recipe]['来源']
            tricks='2 个 worker，256/128/128，AdamW，有放回抽样，动作 tanh。'+('保存名 VecPPO' if single else '保存名 PPO')+'，配方与日志对应关系未确认'
        elif name=='pdarl 论文 PPO':
            url='https://arxiv.org/pdf/2603.10199#page=21'
            evidence='论文表 3'
            params='小批 64，LR 3e−4 衰减，γ 0.99，λ 0.95，clip 0.2，熵 0'
            tricks='64/64 Tanh，价值系数 0.25，不裁价值，不用双裁剪，梯度上限 0.5。v5 硬件未单列'
        elif name.startswith('CleanRL'):
            jax='JAX' in name
            recipe='CleanRL Seaquest JAX' if jax else 'CleanRL 连续'
            url=configs[recipe]['来源']
            evidence='文档对应脚本'
            if jax:
                hardware=public_hardware()['ALE/Seaquest-v5']
                evidence='文档脚本与同名运行'
                device=hardware['设备简写']+'（同名运行）'
                minutes=hardware['用时']+' / 种子'
                tricks='共享 CNN，像素缩放，符号奖励，掉命切段，优势标准化，未裁剪的价值 MSE，LR 退火'
            else:
                device='文档命令指定 CPU'
                tricks='Tanh MLP，动作裁边，观测与奖励标准化再裁剪，LR 退火，价值裁剪'
        elif name=='Baselines PPO2 CNN':
            recipe='Baselines PPO2 Atari'
            evidence='同库默认'
            url=configs[recipe]['来源']
            tricks='CNN，优势标准化，价值裁剪。标准 Atari 包装可裁奖励并按生命切段，原表命令未核定'
        elif name=='SB3 PPO · DMGT 论文':
            evidence='论文 §5 与表 6'
            url='https://arxiv.org/pdf/2611.07934#page=8'
            params='SB3 默认网络及参数，版本与具体数值未列。5 个训练种子'
            tricks='普通 PPO 从零训练，无示范。固定测试回合选最可能动作。'
            hardware=public_hardware()['MiniGrid-MultiRoom-N6-v0']
            device=hardware['设备简写']
            minutes=hardware['用时']+'（跨方法与种子）'
        elif name=='公开探索项目':
            evidence='训练入口默认'
            url='https://github.com/Ruichu-Xia/minigrid-with-curiosity/blob/main/src/training/train.py'
            params='采样 2048，入口批量写 64，模型接口不同，实际批量待核，4 轮，LR 3e−4，γ 0.99，λ 0.95，clip 0.2，熵 0.01'
            tricks='无内奖基线用 CNN + LSTM。入口默认隐层 256、序列上限 128。基线实际参数及设备未核实'
        elif name=='同协议普通 PPO':
            name='SB3 2.8.0 复跑'
            evidence='本报告实测'
            recipe='SB3 2.8.0 DistShift1'
            budget='501,760 步'
            outcome_url='data/shift_pairs.csv'
            url='experiments/train_sb3_distshift.py'
            device='275HX CPU 单线程'
            minutes=fmt([x['minutes'] for x in observed],2)
            score='源 '+fmt([r['score'] for r in observed],4)+'，迁移 '+fmt([r['transfer_score'] for r in observed],4)
            tricks='64/64 Tanh，正交初始化，小批优势标准化，无价值裁剪，独热网格。五种子冻结迁移'
        elif name=='SLM-Lab PPO':
            recipe,tag,tricks={
                'LunarLander-v3':('SLM-Lab Lunar v3','ppo_lunar_arc_2026_02_11_201303','分开 128/128 Tanh，双 AdamW，正交初始化，梯度上限 1，价值系数 1.1395'),
                'Humanoid-v5':('SLM-Lab Humanoid v5','ppo_mujoco_arc_humanoid_2026_02_12_185439','分开 Tanh，AdamW，观测、奖励和价值目标归一化，初始 log σ=0'),
                'Seaquest-v5':('SLM-Lab Seaquest v5','ppo_atari_arc_seaquest_2026_02_11_095444','共享 32/64/64 CNN，正交初始化，AdamW 线性退火，像素缩放，life_loss_info=true')
            }[env]
            evidence='发布配置'
            device='gpu=auto，型号未列'
            prefix=tag.split('_2026_')[0]
            root=f'https://huggingface.co/datasets/SLM-Lab/benchmark/blob/main/data/{tag}/{prefix}'
            url=root+('_spec.json' if env=='Humanoid-v5' else '_t0_spec.json')
            outcome_url=root+'_t0_trial_metrics_scalar.json'
        else:
            raise ValueError((env,name))
        if recipe:
            c=configs[recipe]
            params=(f"{c['N × T']}，小批 {c['小批量']}，{c['遍历或重复']}，LR {c['LR']}，"
                    f"γ {c['γ']}，λ {c['λ']}，clip {c['clip']}，熵 {c['熵']}")
        rows.append(dict(task=env,library=name,return_value=score,budget=budget,
                         evidence=evidence,parameters=params,tricks=tricks,hardware=device,
                         minutes=minutes,score_source=outcome_url,parameter_source=url))
        note=b['如何理解'] if name!='SB3 2.8.0 复跑' else '五种子复跑。未核实同版本、同迁移协议的独立公开分数'
        rendered.append([f"{env}<br>{name}",f"[{score}]({outcome_url})<br>{budget}<br>{note}",
                         f"[{evidence}]({url})<br>{params}",tricks,device,minutes])
    write_csv('score_protocols.csv',rows)
    return table(['任务与实现','成绩与来源','参数依据与训练设置','网络及处理','设备证据','分钟'],rendered)
