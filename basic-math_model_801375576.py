# UNC Charlotte
# ITCS 5153 - Applied AI - Spring 2025
# Lab 5
# Reinforcement Learning 
# This module implements BasicMath Environment
# Student ID: 801375576
# Name of the environment: "ALE/BasicMath-v5"
# Type of algorithm used to train the model: A2C (Advantage Actor-Critic)
# Configuration parameters used to train the model:
  """- Algorithm Used to Train Model: A2C
  - Policy: MlpPolicy (Multilayer Perceptron policy)
  - Environment: ALE/BasicMath-v5
  - VecEnv: make_atari_env with n_envs=4 for parallel training
  - Frame stacking: VecFrameStack with n_stack=4
  - Learning Rate: 0.0007
  - n_steps: 5
  - gamma: 0.99
  - gae_lambda: 0.95
  - Total timesteps: 3,000,000
  - Verbose: 1 (for training progress output)"""
# Time taken for training: 4 hours and 30 minutes
# GPU Used: NVIDIA RTX 500 Ada Generation Laptop GPU
# RAM: 64 GB
# OS: Windows 11 Version 20H2
# CPU: Intel Core Ultra 7 165H @ 3.0 GHz
# GPU Memory: 4 GB (NVIDIA RTX 500 Ada)

from stable_baselines3 import A2C
from stable_baselines3.common.env_util import make_atari_env
from stable_baselines3.common.vec_env import VecFrameStack
import ale_py

# Create the training environment for BasicMath
env = make_atari_env("ALE/BasicMath-v5", n_envs=4, seed=0)
env = VecFrameStack(env, n_stack=4)

# Create the model using A2C with MLP Policy
model = A2C("MlpPolicy", env, verbose=1, learning_rate=0.0007, n_steps=5, gamma=0.99, gae_lambda=0.95)

# Train iteratively
model.learn(total_timesteps=3_000_000)  # Trained with 10,000 along with 1 + 3 million

# Save the model
print("Training complete. Saving model...")
model.save("basicmath_model_801375576")
print("Model saved.")

env.close()
