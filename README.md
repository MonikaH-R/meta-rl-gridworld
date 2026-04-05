# Meta RL Grid Environment 

##  Project Overview
This project demonstrates a Reinforcement Learning (RL) environment using a Grid World.
An agent learns to navigate from a starting position to a goal while avoiding obstacles using Q-learning.
Built a Grid World Reinforcement Learning environment using Q-learning. The agent learns to navigate from 
start to goal while avoiding obstacles.
Deployed using Gradio on Hugging Face for interactive demonstration.
##  Key Concepts
- Reinforcement Learning
- Q-Learning Algorithm
- Exploration vs Exploitation

##  Environment Details
- Grid Size: 5x5
- Start Position: (0,0)
- Goal Position: (4,4)
- Obstacles included

## Reward System
- +10 → Goal reached
- -10 → Hit obstacle
- -1 → Each step

## 🤖 Algorithm
Q-Learning:
- Learning Rate (α): 0.1
- Discount Factor (γ): 0.9
- Exploration Rate (ε): 0.2

##  How to Run
```bash
python main.py