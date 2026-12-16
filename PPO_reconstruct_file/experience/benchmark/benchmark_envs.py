"""训练、在线评估与固定种子评估共用相同的观测变换。"""
import gymnasium as gym
import numpy as np


class PartialGrid(gym.ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)
        cells = int(np.prod(env.observation_space["image"].shape))
        self.directions = np.eye(4, dtype=np.float32)
        self.observation_space = gym.spaces.Box(0, 1, shape=(cells + 4,), dtype=np.float32)

    def observation(self, obs):
        # 这些任务的文字目标固定，仅使用可见网格和朝向。
        return np.concatenate((obs["image"].ravel(), self.directions[obs["direction"]]))


class GrayFrame(gym.ObservationWrapper):
    def __init__(self, env, frame_size):
        super().__init__(env)
        self.observation_space = gym.spaces.Box(0, 1, shape=(frame_size, frame_size), dtype=np.float32)

    def observation(self, obs):
        import cv2
        return cv2.resize(obs, self.observation_space.shape, interpolation=cv2.INTER_AREA).astype(np.float32) / 255


def make_env(env_id, *, seaquest_frame_size=42):
    if env_id in ("MiniGrid-MultiRoom-N6-v0", "MiniGrid-DistShift1-v0", "MiniGrid-DistShift2-v0"):
        from minigrid.wrappers import OneHotPartialObsWrapper
        return PartialGrid(OneHotPartialObsWrapper(gym.make(env_id)))
    if env_id == "ALE/Seaquest-v5":
        import ale_py
        import cv2
        gym.register_envs(ale_py)
        cv2.setNumThreads(1)
        env = GrayFrame(gym.make(env_id, obs_type="grayscale"), seaquest_frame_size)
        return gym.wrappers.FlattenObservation(gym.wrappers.FrameStackObservation(env, stack_size=4))
    return gym.make(env_id)


def make_env_from_config(config):
    # 首批 Seaquest 模型未记录尺寸，训练时使用 42×42。
    return make_env(config['id'], seaquest_frame_size=config.get('seaquest_frame_size', 42))
