from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlDistillationAlgorithmCfg, RslRlDistillationRunnerCfg, RslRlMLPModelCfg


@configclass
class IgrisTrackingDistillationRunnerCfg(RslRlDistillationRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 1500
    save_interval = 250
    experiment_name = "igris_c_tracking_student"
    obs_groups = {"student": ["student"], "teacher": ["policy"]}
    # 학생: 로브로스 배포 구조(512,512,256,128), 정규화 포함
    student = RslRlMLPModelCfg(hidden_dims=[512, 512, 256, 128], activation="elu", obs_normalization=True,
                               distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.1))
    # 교사: PPO actor 와 동일 구조여야 actor_state_dict 가 로드된다
    teacher = RslRlMLPModelCfg(hidden_dims=[512, 256, 128], activation="elu", obs_normalization=True,
                               distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.0))
    algorithm = RslRlDistillationAlgorithmCfg(num_learning_epochs=2, learning_rate=1.0e-3, gradient_length=15, loss_type="mse")
