import random
import numpy as np
import gradio as gr

GRID_SIZE = 5
actions = ["up", "down", "left", "right"]

alpha = 0.1
gamma = 0.9
epsilon = 0.2

class GridWorld:
    def __init__(self):
        self.reset()

    def reset(self):
        self.agent_pos = [0, 0]
        self.goal_pos = [4, 4]
        self.obstacles = [[1, 1], [2, 2], [3, 1]]
        return tuple(self.agent_pos)

    def step(self, action):
        x, y = self.agent_pos

        if action == "up": x -= 1
        elif action == "down": x += 1
        elif action == "left": y -= 1
        elif action == "right": y += 1

        x = max(0, min(GRID_SIZE - 1, x))
        y = max(0, min(GRID_SIZE - 1, y))

        self.agent_pos = [x, y]

        if self.agent_pos == self.goal_pos:
            return tuple(self.agent_pos), 10, True
        elif self.agent_pos in self.obstacles:
            return tuple(self.agent_pos), -10, True
        else:
            return tuple(self.agent_pos), -1, False


def run_agent():
    q_table = np.zeros((GRID_SIZE, GRID_SIZE, len(actions)))
    env = GridWorld()

    for _ in range(200):
        state = env.reset()
        done = False

        while not done:
            x, y = state

            if random.random() < epsilon:
                action_index = random.randint(0, 3)
            else:
                action_index = np.argmax(q_table[x, y])

            action = actions[action_index]
            next_state, reward, done = env.step(action)
            nx, ny = next_state

            q_table[x, y, action_index] += alpha * (
                reward + gamma * np.max(q_table[nx, ny]) - q_table[x, y, action_index]
            )

            state = next_state

    path = []
    state = env.reset()
    done = False

    while not done:
        x, y = state
        action_index = np.argmax(q_table[x, y])
        action = actions[action_index]

        state, reward, done = env.step(action)
        path.append(f"{action} → {state}")

    return "\n".join(path) + "\n\nGoal Reached 🚀"


demo = gr.Interface(
    fn=run_agent,
    inputs=[],
    outputs="text",
    title="RL Grid World Agent 🤖",
    description="Agent learns to reach goal using Q-learning"
)

demo.launch()