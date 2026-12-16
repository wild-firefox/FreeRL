"""旧消融入口从 tricks 读取环境数，进程、播种和末状态处理共用主 PPO 的实现。"""
from PPO2_utils import VectorEnv as BaseVectorEnv


class VectorEnv(BaseVectorEnv):
    def __init__(self, config, make_env):
        super().__init__(config, make_env, num_envs=config['tricks']['num_envs'])
