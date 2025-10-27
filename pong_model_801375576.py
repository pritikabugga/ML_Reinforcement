# UNC Charlotte
# ITCS 5153 - Applied AI - Spring 2025
# Lab 5
# Reinforcement Learning
# This module trains and saves an improved Pong agent
# Student ID: 801375576

from stable_baselines3 import A2C
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack
import gymnasium as gym

# Create and wrap environment
env = gym.make("ALE/Pong-v5", n_envs=4, seed=0)  # Use environment ALE/Pong-v5
env = DummyVecEnv([lambda: env])
env = VecFrameStack(env, n_stack=4)

# Train the model
model = A2C("CnnPolicy", env, verbose=2)  # Increased verbosity for monitoring
model.learn(total_timesteps=1_000_000)  # Increased training steps to 1,000,000

# Save the model
print("Training complete. Saving model...")
model.save("pong_model_801375576")
print("Model has been saved.")
env.close()

