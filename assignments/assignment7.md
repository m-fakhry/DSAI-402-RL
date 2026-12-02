# Assignment 7

Graded. Due at Dec 18th.

## Reading

- Read Section 16.5 of Sutton and Barto (human-level video game play).

## Implementation: DQN on CartPole

DQN copies the policy network into the target network every $C$ steps. In the lecture we said that $C = 1$ brings back the moving target and that a very large $C$ makes the target old. In this assignment you train the same DQN with different values of $C$ and see this yourself.

### The game

Create the CartPole environment of Gymnasium.

```python
import gymnasium as gym
env = gym.make("CartPole-v1")
```

These are the rules the environment follows.

- A pole stands on a cart that moves along a track. The goal is to keep the pole up.
- The state is 4 real numbers: the cart position, the cart velocity, the pole angle and the pole angular velocity. This is why a Q-table does not work here.
- There are two actions: 0 = push the cart left and 1 = push it right.
- Every step gives a reward of $+1$, so the return is the number of steps the pole stayed up.
- The episode ends (`terminated`) when the pole leans more than 12 degrees or the cart leaves the track. It is cut (`truncated`) at 500 steps, so the best return is 500.

### Part A. Write DQN

1. Implement DQN as in the lecture, with a policy network, a target network and a replay buffer. You may start from the loop on the "DQN in One Loop" slide.
2. Use these settings for every run:

| Setting | Value |
|---|---|
| Network | 4 inputs, two hidden layers of 64 units with ReLU, 2 outputs |
| Optimizer | Adam, learning rate $10^{-3}$ |
| Discount $\gamma$ | 0.99 |
| Replay buffer | 50,000 transitions |
| Mini-batch | 64 |
| Steps before training starts | 1,000 (random actions) |
| $\epsilon$ | from 1.0 down to 0.05 over the first 10,000 steps, then 0.05 |
| Total steps | 50,000 |

3. Use `terminated` in the target, not `truncated`. If $s'$ is a real end, $y = r$. If the episode was only cut at 500 steps, the pole was still up, so keep $\gamma \max_a q(s', a; \theta^-)$. Explain in one line why.

### Part B. The effect of $C$

1. Train DQN with $C = 1$, $100$, $1{,}000$ and $5{,}000$. Run each value with 3 different seeds. One run takes a few minutes on a laptop CPU.
2. For each run, record the return of every episode. Plot the mean curve of each $C$ on one figure, with the step number on the x-axis. Smooth the curves with a moving average over 20 episodes.
3. Fill in this table.

| $C$ | Copies in 50,000 steps | Average return over the last 50 episodes | First step where the smoothed return reaches 400 (or "never") |
|---|---|---|---|
| 1 | | | |
| 100 | | | |
| 1,000 | | | |
| 5,000 | | | |

4. Which $C$ learns fastest? Which one ends with the highest return? Is the order the same for every seed?
5. At the start of training, sample 500 states from the buffer and keep them fixed. Every 1,000 steps, compute the average of $\max_a q(s, a; \theta)$ over these states. Plot this value for $C = 1$ and for your best $C$. Which one jumps up and down more? Does it match what the lecture said about the moving target?
6. With $C = 5{,}000$, the target network is copied only 10 times. What is the cost of a very large $C$?

## What to submit

- Your code and plots.
- A short report with your answers and the table.
