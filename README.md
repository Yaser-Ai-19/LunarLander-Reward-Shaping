# LunarLander-v3: Behavioral Optimization via Reward Shaping (PPO)

An experimental Reinforcement Learning project comparing standard **PPO** training against custom **Reward Shaping** in the `LunarLander-v3` physics environment.

## Key Results
* **Baseline PPO (100k steps):** Landed safely near the left flag but hovered for **20 seconds**, wasting fuel (`Score: ~24.6`).
* **Custom Reward Shaping (`FastCenterLander`):** Added horizontal center-distance and time penalties, reducing landing time to **8 seconds** with a centered touchdown between the flags.

## Tech Stack
* Python
* Gymnasium (`Box2D`)
* Stable-Baselines3
* PyTorch

![Landing Result](https://github.com/Yaser-Ai-19/LunarLander-Reward-Shaping/blob/main/اسم_الصورة_بالضبط?raw=true)
  

## How to Run
```bash
pip install swig "gymnasium[box2d]" stable-baselines3
python lunar_lander_rl.py


