---
theme: neversink
layout: cover
colorSchema: light
routerMode: hash
transition: slide-left
title: RL (DSAI 402)
author: Mohamed Ghalwash
year: Fall 2026-2027
venue: Zewail City
class: 'text-center'
mdc: true
lecture: 7 - TD
slide:
  disableSlideNumbers: true
slide_info: false
---

# Reinforcement Learning <br> (DSAI 402)
## Lecture 7: Temporal Difference (TD) Prediction

**Prof. Mohamed Ghalwash**
<Email v="mghalwash@zewailcity.edu.eg" />
_Zewail City University_

:: note ::

Lecture 7, Monday 16 November 2026

---
layout: top-title
color: sky-light
align: lt
title: Today
---

:: title ::

# Agenda

:: content ::

**Objectives**: you should be able to run the TD(0) update by hand, explain bootstrapping, compare the MC and TD targets and decide whether DP, MC or TD fits a given problem.

- Recap: where we stopped with MC control
- Why wait for the end of the episode?
- TD(0) prediction: the TD target, the TD error and bootstrapping
- MC vs TD: bias, variance and which one learns faster
- Apply it: the fifth application paper, TD-Gammon
- Practice it: turn six problems into RL problems

Next week: TD control, i.e. Q-learning and SARSA.


---
layout: top-title
color: light
align: lt
title: Recap
---

:: title ::

# Where We Stopped: MC Control

:: content ::

- Without a model, we learn action values $Q(s, a)$, so the greedy step is $\arg\max_a Q(s, a)$.
- An $\epsilon$-greedy policy keeps every action tried.
- MC control is GPI. After each episode, it updates $Q$ with the returns and then makes the policy $\epsilon$-greedy with respect to the new $Q$.
- It is on-policy, i.e. the policy that plays is the policy that we improve.

<v-click>

MC changes its values only after the episode ends. When is that a problem?

</v-click>


---
layout: section
color: sky
---

# Part 1: TD(0) Prediction

---
layout: top-title
color: light
align: lt
title: Why wait
---

:: title ::

# Driving Home

:: content ::

| Situation | Minutes so far | Guess of minutes left | Guess of total |
|---|---|---|---|
| Leave office | 0 | 30 | 30 |
| Reach car, it is raining | 5 | 35 | 40 |
| Exit highway | 20 | 15 | 35 |
| Stuck behind a truck | 30 | 10 | 40 |
| Enter home street | 40 | 3 | 43 |
| Arrive home | 43 | 0 | 43 |

When you see the rain at minute 5, do you wait until you get home to say "my first guess was too low"?


---
layout: top-title
color: light
align: lt
title: Why wait
---

:: title ::

# MC Waits, TD Does Not

:: content ::

$$
V(S_t) \leftarrow V(S_t) + \alpha \big[\, \textcolor{#eb6834}{G_t - V(S_t)} \,\big]
$$

Each orange arrow is $G_t - V(S_t)$, i.e. the real total (43) minus the guess. At *Leave office* it is ${43 - 30 = 13}$.

![MC and TD changes to the guesses of the drive home](./images/lec6_driving.svg){width=62% .mx-auto}

**MC** can move its guesses only after you arrive. **TD** can move each guess one step later.


---
layout: top-title
color: light
align: lt
title: The update
---

:: title ::

# From MC to TD(0)

:: content ::

MC, from the last slide:

$$
V(S_t) \leftarrow V(S_t) + \alpha \big[\, \textcolor{#eb6834}{G_t} - V(S_t) \,\big]
$$

TD(0): replace the full return $G_t$ by one real reward plus the current guess of the next state.

$$
V(S_t) \leftarrow V(S_t) + \alpha \big[\, \underbrace{\textcolor{#2a78d6}{R_{t+1} + \gamma\, V(S_{t+1})}}_{\text{TD target}} - V(S_t) \,\big]
$$

$$
\delta_t = R_{t+1} + \gamma\, V(S_{t+1}) - V(S_t) \qquad \text{(the TD error)}
$$

- Drive home: the first step took $R = 5$ minutes and the new guess is 35 minutes left. The TD target is $5 + 35 = 40$, so $\delta = 40 - 30 = 10$. This is the first blue arrow.
- Using a guess like $V(S_{t+1})$ to update another guess is called **bootstrapping**.
- The value of the end state is always 0.


---
layout: top-title
color: light
align: lt
title: Recall
---

:: title ::

# Recall: The Bridge Walk

:: content ::

![The bridge walk: the river, squares A to E and home](./images/lec5_bridge.svg){width=100%}

- From lecture 5: each walk starts at C, and a coin moves the robot one square left or right.
- Every move gives 0, except the move into 🏠, which gives $+1$. We use $\gamma = 1$.
- A walk ends at 🌊 or 🏠. Nothing comes after the end, so the value of 🌊 and of 🏠 is 0.
- The true values of A to E are $\tfrac{1}{6}, \tfrac{2}{6}, \dots, \tfrac{5}{6}$, i.e. the chance that a walk from that square ends at 🏠.


---
layout: top-title
color: light
align: lt
title: By hand
---

:: title ::

# TD(0) on the Bridge Walk

:: content ::

Every value starts at 0.5, $\alpha = 0.1$ and $\gamma = 1$. We replay walk 1 from lecture 5, i.e. C B C D E 🏠.

| Step | Reward | TD target | Update |
|---|---|---|---|
| C → B | 0 | $0 + 0.5 = 0.5$ | $V(C) = 0.5 + 0.1(0.5 - 0.5) = 0.5$ |
| B → C | 0 | $0 + 0.5 = 0.5$ | $V(B) = 0.5$ |
| C → D | 0 | $0.5$ | $V(C) = 0.5$ |
| D → E | 0 | $0.5$ | $V(D) = 0.5$ |
| E → 🏠 | $+1$ | $1 + 0 = 1$ | $V(E) = 0.5 + 0.1(1 - 0.5) = 0.55$ |

<v-click>

Only $V(E)$ changed. MC with the same $\alpha$ moves C, B, D and E toward the return 1.

</v-click>


---
layout: top-title
color: light
align: lt
title: Your turn
---

:: title ::

# Two More Walks

:: content ::

Start from the values after walk 1, i.e. 0.5 everywhere except $V(E) = 0.55$.

**Walk 2**: C B A 🌊 

| | $V(A)$ | $V(B)$ | $V(C)$ | $V(D)$ | $V(E)$ |
|---|---|---|---|---|---|
| After walk 2 | <span v-click="1" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">0.45</span> | <span v-click="1" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">0.5</span> | <span v-click="1" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">0.5</span> | 0.5 | 0.55 |

**Walk 3**: C D E 🏠

| | $V(A)$ | $V(B)$ | $V(C)$ | $V(D)$ | $V(E)$ |
|---|---|---|---|---|---|
| After walk 3 | <span v-click="1">0.45</span> | <span v-click="1">0.5</span> | <span v-click="2" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">0.5</span> | <span v-click="2" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">0.505</span> | <span v-click="2" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">0.595</span> |

<v-click at="3">

In walk 3, $V(D)$ went up because $V(E)$ had gone up in walk 1. Each TD update passes news back only one square.

</v-click>

---
layout: top-title
color: light
align: lt
title: The algorithm
---

:: title ::

# TD(0) Prediction

:: content ::

```text
Input: policy π, step size α in (0, 1]
Set V(s) to any value, e.g. 0, for every state s. V of the end state must be 0

repeat for many episodes:
    S = start state
    repeat until S is the end:
        A = action chosen by π in S
        take A, see R and S'
        V(S) = V(S) + α [ R + γ V(S') − V(S) ]
        S = S'

return V   (close to v_π)
```

- It updates **after every step**, not at the end of the episode.
- It works for tasks that **never end** (with $\gamma < 1$), because it never needs $G_t$.

---
layout: section
color: sky
---

# Part 2: MC or TD?

---
layout: top-title
color: light
align: lt
title: DP, MC or TD
---

:: title ::

# One Backup in DP, MC and TD

:: content ::

![Backup diagrams of DP, MC and TD](./images/lec7_backup.svg){width=60% .mx-auto}

| | DP | MC | TD(0) |
|---|---|---|---|
| Needs the model | Yes | No | No |
| Bootstraps (uses $V(s')$) | Yes | No | Yes |
| Waits for the end of the episode | No | Yes | No |


---
layout: top-title
color: light
align: lt
title: Bias and variance
---

:: title ::

# Which Target Is Better?

:: content ::

**MC target**: $G_t$

- No bias. On average, $G_t$ equals $v_\pi(S_t)$.
- High variance. It depends on every random step until the end.

**TD target**: $R_{t+1} + \gamma V(S_{t+1})$

- Biased while $V$ is still wrong.
- Low variance. It depends on one random step only.

In practice, TD usually learns faster. The next slide shows this on the bridge walk.


---
layout: top-title
color: light
align: lt
title: The bridge walk again
---

:: title ::

# MC vs TD on the Bridge Walk

:: content ::

![One TD run, and the error of TD and MC averaged over 200 runs](./images/lec7_td_vs_mc.svg){width=72% .mx-auto}

- **Left**, one TD run: after 1 walk, only $V(A)$ moved. After 100 walks, all values are close.
- **Right**: TD has a lower error than MC for every step size we tried.
- A larger $\alpha$ learns faster at first, but then its error stays flat, because each update jumps.


---
layout: top-title
color: light
align: lt
title: Lab preview
---

:: title ::

# TD(0) in Gymnasium

:: content ::

We reuse the `BridgeWalk` environment from lecture 5.

```python
import numpy as np

env = BridgeWalk()
alpha, gamma = 0.01, 1.0
V = np.full(7, 0.5)
V[0] = V[6] = 0.0                       # river and home

for walk in range(5000):
    s, _ = env.reset()
    done = False
    while not done:
        s2, r, terminated, truncated, _ = env.step(0)
        target = r + (0.0 if terminated else gamma * V[s2])
        V[s] += alpha * (target - V[s])  # TD(0) update
        s, done = s2, terminated or truncated
```

Try it: run TD(0) and MC on the same walks with the same step sizes and compare their errors.

---
layout: top-title
color: light
align: lt
title: Choosing a method
---

:: title ::

# DP, MC or TD?

:: content ::

Ask these questions in order.

| Question | If yes | If no |
|---|---|---|
| 1. Do we know the model $p(s', r \mid s, a)$ and is the state space small? | DP | Learn from experience. Go to 2 |
| 2. Does every episode end? | Go to 3 | TD only |
| 3. Are the episodes short? | MC works well, and so does TD | TD, since MC learns slowly |

<AdmonitionType type='important'>
If the state space is too large for a table, none of these methods work as they are. That is the second half of the course.
</AdmonitionType>

---
layout: top-title
color: light
title: Apply it
---

:: title ::

# Questions for the TD-Gammon Paper

:: content ::

1. The network outputs a guess of how the game will end. Is this $v_\pi$ or $q_\pi$? Of which policy?
2. The reward comes only at the end of the game. Why can TD still learn from every move?
3. Backgammon has dice. Does the TD update need the dice probabilities?
4. To pick a move, TD-Gammon looks at the board after each legal move and takes the best one. Is it using a model? Which part of the game does it need to know?
5. Why does TD-Gammon use a neural network and not a table?
6. It learned by playing against itself. How is this like the GPI loop of MC control?


---
layout: section
color: sky
---

# Part 3: Practice

---
layout: top-title
color: light
align: lt
title: Practice
---

:: title ::

# Turn Each Problem Into an RL Problem

:: content ::

Work in pairs, 2 minutes per problem. For each problem on the next slides, write:

| Part | Question |
|---|---|
| States | What does the agent need to know to decide? |
| Actions | What can it choose? |
| Reward | What does it get, and when? |
| Episodes | Does the task end? |
| Model | Do we know where each action leads, and with what chance? |
| Method | DP, MC or TD? Why? |


---
layout: top-title
color: light
align: lt
title: Practice
---

:: title ::

# Problem 1: The Shop

:: content ::

A small shop orders new stock at the end of each day. The owner knows the chance of each level of demand from years of sales. The shop can hold at most 20 units.

- **States**: <span v-click="1" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">units in stock, from 0 to 20</span>
- **Actions**: <span v-click="2" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">how many units to order</span>
- **Reward**: <span v-click="3" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">profit minus storage cost, every day</span>
- **Episodes**: <span v-click="4" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">never end, so we use $\gamma < 1$</span>
- **Model**: <span v-click="5" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">known, from the chances of each demand level</span>
- **Method**: <span v-click="6" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">DP</span>

<v-click at="7">

**Why DP?** We know where each order leads and there are only 21 states. DP does not need episodes that end, as long as $\gamma < 1$.

</v-click>


---
layout: top-title
color: light
align: lt
title: Practice
---

:: title ::

# Problem 2: The Warehouse Robot

:: content ::

A robot moves on a known floor map to reach a shelf. Every move goes exactly where it is told.

- **States**: <span v-click="1" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">the robot's square</span>
- **Actions**: <span v-click="2" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">up, down, left, right</span>
- **Reward**: <span v-click="3" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">$-1$ for each move</span>
- **Episodes**: <span v-click="4" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">end when the robot reaches the shelf</span>
- **Model**: <span v-click="5" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">known, from the map, and every move is certain</span>
- **Method**: <span v-click="6" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">DP</span>

<v-click at="7">

**Why DP?** The map tells us exactly where each move leads, and there are few squares. This is like our grid from lectures 1 to 4.

</v-click>

---
layout: top-title
color: light
align: lt
title: Practice
---

:: title ::

# Problem 3: Tic-Tac-Toe

:: content ::

An agent plays tic-tac-toe against an opponent whose style it does not know.

- **States**: <span v-click="1" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">the board</span>
- **Actions**: <span v-click="2" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">an empty cell</span>
- **Reward**: <span v-click="3" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">$+1$ win, $-1$ loss, $0$ draw, only at the end</span>
- **Episodes**: <span v-click="4" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">end after a few moves</span>
- **Model**: <span v-click="5" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">unknown, because we do not know how the opponent plays</span>
- **Method**: <span v-click="6" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">MC</span>

<v-click at="7">

**Why MC?** Games are short, the reward comes at the end and the boards fit in a table. TD also works.

</v-click>

---
layout: top-title
color: light
align: lt
title: Practice
---

:: title ::

# Problem 4: The Office Thermostat

:: content ::

A thermostat controls the temperature of an office all year, day and night. There is no reset.

- **States**: <span v-click="1" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">room and outside temperature (in bins), time of day</span>
- **Actions**: <span v-click="2" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">heat, cool, off</span>
- **Reward**: <span v-click="3" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">minus energy cost minus discomfort, every step</span>
- **Episodes**: <span v-click="4" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">never end, so we use $\gamma < 1$</span>
- **Model**: <span v-click="5" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">unknown, because we do not know how the building heats and cools</span>
- **Method**: <span v-click="6" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">TD</span>

<v-click at="7">

**Why TD?** The task never ends, so MC never gets a return to average. TD learns after every step.

</v-click>

---
layout: top-title
color: light
align: lt
title: Practice
---

:: title ::

# Problem 5: The Field Sensor

:: content ::

A sensor in a farm field collects readings. Every minute it decides whether to send them now or wait for a stronger signal. Sending on a weak signal uses more battery. The episode ends when the battery is empty, after about a month.

- **States**: <span v-click="1" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">battery level, readings waiting, signal strength (in bins)</span>
- **Actions**: <span v-click="2" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">send now, wait</span>
- **Reward**: <span v-click="3" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">$+1$ for each reading sent</span>
- **Episodes**: <span v-click="4" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">end, but only after tens of thousands of steps</span>
- **Model**: <span v-click="5" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">unknown, because we do not know how the signal and the battery change</span>
- **Method**: <span v-click="6" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">TD</span>

<v-click at="7">

**Why TD?** MC would wait a whole month for each return, and that return adds up tens of thousands of random steps. TD learns every minute.

</v-click>

---
layout: top-title
color: light
align: lt
title: Practice
---

:: title ::

# Problem 6: The Self-Driving Car

:: content ::

A car drives in a city using its camera images.

- **States**: <span v-click="1" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">the camera images</span>
- **Actions**: <span v-click="2" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">steering and speed</span>
- **Reward**: <span v-click="3" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">progress along the route minus crashes</span>
- **Episodes**: <span v-click="4" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">end at the end of each trip</span>
- **Model**: <span v-click="5" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">unknown, because traffic and people are hard to predict</span>
- **Method**: <span v-click="6" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">none of them yet</span>

<v-click at="7">

**Why none?** There are far too many camera images for a table, and the car almost never sees the same image twice. We need function approximation, which comes in week 11.

</v-click>

---
layout: top-title
color: light
align: lt
title: Reflect
---

:: title ::

# Debrief

:: content ::

- Which part was the hardest to write? <span v-click="1" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">usually the reward, because a bad reward teaches the wrong thing</span>

- When did DP win? <span v-click="2" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">when the model was known and the state space was small</span>

- When did MC lose to TD? <span v-click="3" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">when episodes never end or are very long</span>

- What broke all three methods? <span v-click="4" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">too many states for a table</span>

- Pick your own project. Which of the six problems does it look like? <span v-click="5" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">its method is the one to try first for your working agent</span>

---
layout: top-title
color: light
align: lt
title: Avoid these
---

:: title ::

# Common Mistakes

:: content ::

- Using $V$ for control without a model. Without $p(s', r \mid s, a)$, you need $Q(s, a)$ to pick an action.
- Using a fully greedy policy in MC control. Some actions are never tried.
- Forgetting that $V$ of the end state is 0 in the TD target.
- Updating $V(S_{t+1})$ instead of $V(S_t)$. The TD update changes the state we **left**.
- Treating the TD target as the truth. It is built from a guess, so it is biased while $V$ is wrong.
- Using a large $\alpha$ and expecting the error to keep going down.
- Using MC on a task whose episodes may never end.

---
layout: top-title
color: light
align: lt
title: Your turn
---

:: title ::

# Practice Check

:: content ::

1. Why does MC control estimate $q$ and not $v$?
2. With 4 actions and $\epsilon = 0.2$, what is the chance of the greedy action? Of each other action?
3. $V(B) = 0.4$, $V(C) = 0.6$, $\alpha = 0.5$, $\gamma = 1$. The agent moves from B to C with reward 0. Compute the TD error and the new $V(B)$.
4. Which target is biased, the MC return or the TD target? Which one has more variance?
5. A task never ends and we do not know the model. Which of DP, MC and TD(0) can we use?
6. After walk 1 of the bridge walk (C B C D E 🏠) with every value at 0.5 and $\alpha = 0.1$, which values does TD change? Which values does MC change?

---
layout: grid-cards
cols: 4
---

# Key Ideas

:: card-1 ::
#### TD target
$R_{t+1} + \gamma V(S_{t+1})$, i.e. one real reward plus a guess

:: card-2 ::
#### TD error
$\delta_t$ = TD target − $V(S_t)$, i.e. how far off the old guess was

:: card-3 ::
#### Bootstrapping
Update a guess from another guess. DP and TD do it, MC does not

:: card-4 ::
#### Every step
TD updates after each step, so it learns in long tasks and in tasks that never end

:: card-5 ::
#### No model
Like MC, TD needs no model. It learns from experience

:: card-6 ::
#### MC vs TD
MC has no bias but high variance. TD has some bias and low variance

:: card-7 ::
#### Step size
A larger $\alpha$ learns faster at first, but then the error stops going down

:: card-8 ::
#### DP, MC or TD
Model known and few states: DP. Long or endless episodes: TD

---
layout: top-title
color: sky-light
align: lt
title: Before next week
---

:: title ::

# Before We Meet Again

:: content ::

1. **Read Sutton and Barto, Sections 6.1 and 6.2**.
2. **Write a short response to the TD-Gammon paper**, with a focus on the questions on the slide.
3. **Read the elevator paper for next week**: Crites and Barto, Improving Elevator Performance Using Reinforcement Learning, NeurIPS 8 (1996).
4. **Assignment 5** (MC control on FrozenLake) is due on 27 November.
5. **Next project milestone**: a working RL agent with training curves and your mentor's check.

Next lecture: TD control, i.e. Q-learning and SARSA.

<AdmonitionType type='tip'>
Fill in today's six-row table for your own project. Does the method you plan to use fit your answers?
</AdmonitionType>

---
layout: section
title: Questions
class: text-center
---

# Learn More

[Course Homepage](https://github.com/m-fakhry/DSAI-402-RL)
