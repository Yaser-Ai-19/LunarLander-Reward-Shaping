import gymnasium as gym
from stable_baselines3 import PPO

# 1. دالة المكافأة المخصصة لتسريع الهبوط وتوجيه المركبة للمنتصف
class FastCenterLander(gym.Wrapper):
    def step(self, action):
        state, reward, terminated, truncated, info = self.env.step(action)
        x_pos = state[0]  # الإحداثي الأفقي (0 = المنتصف)
        
        center_penalty = abs(x_pos) * 1.5
        time_penalty = 0.1
        custom_reward = reward - center_penalty - time_penalty
        
        return state, custom_reward, terminated, truncated, info

def evaluate(model, episodes=5):
    env = gym.make("LunarLander-v3")
    total_rewards = []
    for _ in range(episodes):
        state, _ = env.reset()
        done = False
        ep_reward = 0
        while not done:
            action, _ = model.predict(state, deterministic=True)
            state, reward, terminated, truncated, info = env.step(action)
            ep_reward += reward
            done = terminated or truncated
        total_rewards.append(ep_reward)
    env.close()
    return sum(total_rewards) / len(total_rewards)

if __name__ == "__main__":
    # تدريب النموذج القياسي (Baseline)
    base_env = gym.make("LunarLander-v3")
    base_model = PPO("MlpPolicy", base_env, verbose=0, device="cpu")
    base_model.learn(total_timesteps=100000)
    print(f"Baseline Score: {evaluate(base_model):.2f}")

    # تدريب النموذج بعد هندسة المكافأة (Reward Shaping)
    shaped_env = FastCenterLander(gym.make("LunarLander-v3"))
    shaped_model = PPO("MlpPolicy", shaped_env, verbose=0, device="cpu")
    shaped_model.learn(total_timesteps=150000)
    print(f"Reward-Shaped Score: {evaluate(shaped_model):.2f}")
