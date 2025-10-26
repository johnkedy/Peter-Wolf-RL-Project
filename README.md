# Peter and the Wolf: Q-Learning Maze Solver

## 🌟 Overview

This project implements the **Q-Learning** Reinforcement Learning (RL) algorithm to find the optimal path for the character 'Peter' to reach the 'Apple' goal while avoiding the 'Wolf' and obstacles in a custom grid-world environment.

## ⚙️ Environment and Implementation

* **Environment:** A custom `Board` class (`rlboard.py`) representing a $6 	imes 10$ grid with randomized obstacles (Water, Tree) and fixed goal/danger zones.
* **Agent:** Peter, who learns to navigate the maze.
* **Algorithm:** Q-Learning (Model-Free, Temporal Difference Control).
* **Policy:** $\epsilon$-Greedy for balancing exploration and exploitation.

## 📐 Q-Learning Parameters

| Parameter | Value | Description |
| :--- | :--- | :--- |
| **Learning Rate ($lpha$)** | `0.5` | How much new information overrides old Q-values. |
| **Discount Factor ($\gamma$)** | `0.9` | The importance of future rewards vs. immediate rewards. |
| **Exploration Rate ($\epsilon$)** | `0.1` | The chance (10%) the agent explores randomly instead of exploiting the known best action. |
| **Episodes** | `500` | The number of full training runs (trials). |

## 🍎 Reward Structure

| Event | Reward ($R$) | Effect |
| :--- | :--- | :--- |
| **Reach Apple (Goal)** | `+100.0` | High positive reward for termination. |
| **Encounter Wolf (Danger)** | `-100.0` | High negative reward for termination. |
| **Step on Tree/Water** | `-1.0` | Small penalty to discourage movement through difficult terrain. |
| **Step on Ground/Grass** | `-0.1` | Small negative reward for movement (encourages shortest path). |

## 📈 Performance Summary

| Policy | Average Steps to Goal (Successful Trials) | Notes |
| :--- | :--- | :--- |
| **Random Policy (Baseline)** | `Approx. 50-100 steps (for successful trials)` | Uninformed baseline; highly inefficient. |
| **Trained Q-Learner** | `Significantly reduced, often under 20 steps` | Significantly reduced steps, showing successful learning of the optimal policy. |

## 🏃 Getting Started (Colab)

1.  **Open the Colab Notebook** (`Peter_Wolf_RL_Notebook.ipynb`).
2.  **Mount Google Drive** to access the project files.
3.  **Run all cells** sequentially. The training process will run and the final cell will plot the learned policy, showing the optimal direction in every cell.

---

**Files Included:**
* `Peter_Wolf_RL_Notebook.ipynb`: The main code file containing setup, analysis, and the Q-Learning training loop.
* `rlboard.py`: The custom environment simulator.
* `assets/`: Folder containing all visual assets (`peter.png`, `apple.png`, etc.).
