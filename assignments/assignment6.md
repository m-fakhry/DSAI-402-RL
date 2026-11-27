# Assignment 6

Graded. Due at Dec 11th.

## Reading

- Read Sections 6.4 and 6.5 of Sutton and Barto (SARSA and Q-learning).

## Implementation: Cliff Walking

SARSA and Q-learning differ in one line of code, which is the target they build after each step. In this assignment you run both on the same problem with the same settings and see how far apart that one line takes them. The lecture showed the answer with a picture. Here you produce it yourself.

### The game

Create the Cliff Walking environment of Gymnasium.

```python
import gymnasium as gym
env = gym.make("CliffWalking-v0")
```

These are the rules the environment follows.

- The map is a grid of 4 rows and 12 columns. The start S is the bottom left cell and the goal G is the bottom right cell. The 10 cells between them along the bottom row are the cliff.
- The states are the cells, numbered 0 to 47 row by row. The start is state 36 and the goal is state 47.
- There are four actions: 0 = up, 1 = right, 2 = down and 3 = left.
- Every step gives a reward of $-1$. A step into the cliff gives $-100$ and sends the agent back to the start without ending the episode.
- Moves are not slippery, i.e. the agent always goes where it picked. A move into a wall leaves it where it is.
- The episode ends when the agent reaches the goal. Use $\gamma = 1$.
- Cap each episode at 500 steps so an early bad policy cannot run forever.

The shortest path is 13 steps along the row above the cliff and its return is $-13$. The safe path is 17 steps along the top row and its return is $-17$.

### Part A. Write both algorithms

1. Implement SARSA and Q-learning as in the lecture. Write them as one function with a `method` argument so that the only difference between them is the target. Both use an $\epsilon$-greedy policy to pick actions and a table $Q$ that starts at zero. When two actions have the same value, pick one of them at random.
2. Write down the two targets side by side and mark which one needs the next action $a'$ before it can be computed. Say in one line why Q-learning does not need it.
3. Write a function that takes a $Q$ table and returns the greedy path from the start, which is the list of cells the agent visits when it always picks the best action. Stop the path after 100 steps in case it loops.

### Part B. Run both with the same settings

Use $\alpha = 0.5$, $\epsilon = 0.1$ and 500 episodes.

1. Train both methods. For each episode, record the total reward. Plot the two reward curves on one figure. Smooth them with a moving average over 10 episodes, otherwise the plot is too noisy to read.
2. Report the average reward over the last 100 episodes for each method. Which method collects more reward while it learns?
3. Draw the greedy path of each method on the 4x12 grid. How many steps does each path take and where does each one run?
4. Report the return of each greedy path when you play it with no exploration, i.e. with $\epsilon = 0$. Which method ends with the better policy?
5. Parts B.2 and B.4 give opposite winners. Explain in a few lines why both answers are correct.
6. Look at $Q(s, a)$ for the cells next to the cliff on the row above it. Compare the value of the action "right" under the two methods. Which method thinks that row is dangerous, and where does that fear come from in the update rule?

### Part C. The effect of $\epsilon$

1. Repeat Part B with $\epsilon = 0.5$ and with $\epsilon = 0.01$. Run each setting with 5 different seeds and plot the mean curve. Fill in this table.

| $\epsilon$ | Method | Average reward over the last 100 episodes | Steps in the greedy path | Return of the greedy path |
|---|---|---|---|---|
| 0.01 | SARSA | | | |
| 0.01 | Q-learning | | | |
| 0.1 | SARSA | | | |
| 0.1 | Q-learning | | | |
| 0.5 | SARSA | | | |
| 0.5 | Q-learning | | | |

2. With $\epsilon = 0.5$, how far from the cliff does SARSA keep its path? Explain the number you see.
3. With $\epsilon = 0.01$, do the two methods still disagree? Explain what happens to the gap between them as $\epsilon$ goes down.
4. Now run SARSA with a decaying $\epsilon_k = 1 / (1 + k / 100)$ for 2,000 episodes, where $k$ is the episode number. Does its greedy path reach the 13-step one? The lecture claimed that both methods end at the optimal policy if $\epsilon$ goes to zero slowly. Does your run support that claim?

### Part D. Questions

Answer each one in a few lines.

1. In Part B you ran Q-learning with an $\epsilon$-greedy policy. Q-learning is called off-policy, so name its behaviour policy and its target policy in this run.
2. Suppose you are handed a log of episodes that somebody else played on the cliff with an unknown policy, with no environment to play in. Which of the two methods can learn from that log and why can the other one not?
3. You want the value of the policy that you will actually run, exploration included. Which method gives you that?
4. The cliff gives $-100$ and the environment sends the agent back to the start instead of ending the episode. What would change in your Part B results if falling in ended the episode instead?
5. Think about your class project. Are mistakes during learning cheap or expensive in your environment? Which of the two methods fits it, and what would a fall off the cliff look like in your problem?

## What to submit

- Your code and plots.
- A short report with your answers, the grids, the paths and the table.
