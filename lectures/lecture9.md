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
lecture: 9 - DQN
slide:
  disableSlideNumbers: true
slide_info: false
---

# Reinforcement Learning <br> (DSAI 402)
## Lecture 9: Deep Q-Network (DQN)

**Prof. Mohamed Ghalwash**
<Email v="mghalwash@zewailcity.edu.eg" />
_Zewail City University_

:: note ::

Lecture 9, Monday 30 November 2026

---
layout: top-title
color: sky-light
align: lt
title: Today
---

:: title ::

# Agenda

:: content ::

**Objectives**: explain why the Q-table fails, write the DQN target and loss, say what the target network and the replay buffer each fix, and run one DQN update by hand.

- Recap: Q-learning and its Q-table
- The problem: too many states for a table
- A neural network as the Q-function
- DQN: Q-learning as a regression task
- The full algorithm and the Atari Breakout example

---
layout: top-title
color: light
align: lt
title: Recap
---

:: title ::

# Lecture 8 Recap: Q-learning

:: content ::

$$
q(s_t, a_t) \leftarrow q(s_t, a_t) + \alpha \big[\, \underbrace{\textcolor{#eb6834}{r_{t+1} + \gamma \max_{a} q(s_{t+1}, a)}}_{\text{target}} - \underbrace{\textcolor{#2a78d6}{q(s_t, a_t)}}_{\text{current}} \,\big]
$$

Every value lives in a **Q-table**, one row per state and one column per action. 

| State | up | down | left | right |
|---|---|---|---|---|
| $s_1$ | $-1.0$ | $-2.5$ | $-1.8$ | $-0.6$ |
| $s_2$ | $-3.1$ | $-0.4$ | $-2.2$ | $-1.0$ |
| $\vdots$ | $\vdots$ | $\vdots$ | $\vdots$ | $\vdots$ |

---
layout: top-title
color: light
align: lt
title: The problem
---

:: title ::

# The Problem with the Q-table

:: content ::

| Problem | The state | Rows in the table |
|---|---|---|
| Cliff walking | the cell | 48 |
| Self-driving car | speed, position, nearby cars | endless, real numbers |
| Network traffic control | the load on every link | far too many |
| Atari from images | $84 \times 84$ pixels, 256 grey levels | $256^{7056}$ |

<v-click>

- Most rows are never visited. Two screens that differ in one pixel are two rows, so learning on one does not help the other.
- **The Q-table becomes infeasible for high-dimensional inputs.**

</v-click>

---
layout: top-title
color: light
align: lt
title: The idea
---

:: title ::

# A Neural Network as the Q-function

:: content ::

Do not store the table. **Approximate** $q$ with a function that has weights $\textcolor{#2f9e62}{\theta}$.

$$
q(s, a; \textcolor{#2f9e62}{\theta}) \approx q_*(s, a)
$$

![A Q-table next to a Q-network](./images/lec9_table_vs_net.svg){width=68% .mx-auto}

- The state goes in, and one Q-value per action comes out. One forward pass gives the whole row.
- It handles high-dimensional states such as images, and similar states get similar values.

---
layout: cover
---

## Human-Level Control Through Deep Reinforcement Learning

Mnih, Volodymyr, Koray Kavukcuoglu, David Silver, Andrei A. Rusu, Joel Veness, Marc G. Bellemare, Alex Graves et al.

Nature, 2015

_Cited by 46k papers 🤯_

---
layout: section
color: sky
---

# Part 1: Q-learning as Regression

---
layout: top-title
color: light
align: lt
title: The loss
---

:: title ::

# DQN: Q-learning with a Neural Network

:: content ::

The Q-value update still comes from the Bellman optimality equation. The target is the same as in Q-learning:

$$
\textcolor{#eb6834}{y_t} = r_{t+1} + \gamma \max_{a} q(s_{t+1}, a; \theta)
$$

We cannot write a new number into a cell any more. We change $\theta$ instead, so learning becomes a **regression task**: the loss is the squared [temporal difference (TD) error]{.decoration-4.underline.decoration-pink-500}.

$$
L(\theta) = \big(\, \textcolor{#eb6834}{y_t} - \textcolor{#2a78d6}{q(s_t, a_t; \theta)} \,\big)^2
$$

where $\textcolor{#2a78d6}{q(s_t, a_t; \theta)}$ is the predicted Q-value and $\textcolor{#eb6834}{y_t}$ is the target Q-value.

<AdmonitionType type='tip'>
Same TD error as last week. The table update moved one cell toward the target. The gradient step moves the weights toward it.
</AdmonitionType>

---
layout: top-title-two-cols
color: light
align: l-lt-lt
columns: is-6
title: Your turn
---

:: title ::

# Activity 1: One Update by Hand

:: left ::

The agent is in $s$ and takes **right**. It gets $r = 1$ and lands in $s'$. Take $\gamma = 0.9$. The network gives:

| | left | right | nothing |
|---|---|---|---|
| $q(s, \cdot\,; \theta)$ | 2 | **3** | 1 |
| $q(s', \cdot\,; \theta)$ | 4 | 6 | 5 |

**Compute the target $y$, the TD error and the loss.** 

:: right ::

| | Value |
|---|---|
| Target $y$ | <span v-click="1" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">$1 + 0.9 \times \max(4, 6, 5) = 6.4$</span> |
| TD error | <span v-click="2" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">$6.4 - 3 = 3.4$</span> |
| Loss | <span v-click="3" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">$3.4^2 = 11.56$</span> |

<v-click at="4">

- Only the **right** output has a target. The other two outputs get no error, because we did not take those actions.
- The gradient step pushes $q(s, \text{right}; \theta)$ up, toward 6.4.

</v-click>

---
layout: statement
color: light
---

## Regression needs fixed labels. Where does our label $y$ come from? 🤔

<br/>

<v-click>

### From the same network we are training.

</v-click>

---
layout: section
color: sky
---

# Part 2: The Target Network

---
layout: top-title
color: light
# align: l-lt-lt
columns: is-4
title: The problem
---

:: title ::

# DQN with One Neural Network

:: content ::

![One network makes both the prediction and the target](./images/lec9_one_net.svg){width=75% .mx-auto}

- The same weights $\theta$ make both the [current prediction]{.bg-indigo-200} AND the [target]{.bg-red-200} value.

- The targets depend on the network weights. In supervised learning the targets are fixed before learning begins.



---
layout: top-title
color: light
align: lt
title: The problem
---

:: title ::

# Issues in DQN with One Neural Network

:: content ::

- We regress the current prediction $q(s_t, a_t; \theta)$ toward the target $y_t$, but [the same weights]{.decoration-4.underline.decoration-pink-500} $\theta$ make both.
- Every training step changes $\theta$, so the target $y_t$ keeps moving. The network never aims at a stable goal.
- This leads to oscillation and divergence (instability) during training, and the Q-values have a hard time converging.

---
layout: top-title
color: light
align: lt
title: The problem
---

:: title ::

# Activity 1, One Step Later

:: content ::

**Back to Activity 1.** Say the step moved $q(s, \text{right})$ from 3 to 3.8. But $s$ and $s'$ are two frames in a row and look almost the same, so the same step also moved $q(s', \text{right})$, from 6 to 6.5.

| | Before the step | After the step |
|---|---|---|
| Prediction $q(s, \text{right})$ | 3 | 3.8 |
| Target $y = 1 + 0.9 \max_a q(s', a)$ | 6.4 | 6.85 |
| Gap | 3.4 | 3.05 |

<v-click>

We moved 0.8 closer, and the target ran 0.45 away. It is like chasing your own shadow.

</v-click>

---
layout: top-title
color: light
align: lt
title: The fix
---

:: title ::

# Solution: Two Networks

:: content ::

![A policy network and a target network](./images/lec9_two_nets.svg){width=58% .mx-auto}

- **Policy network** $\theta$: picks the action in the environment with the $\epsilon$-greedy policy, and gives the current Q-value $q(s, a; \theta)$.

- **Target network** $\theta^{-}$: only used to compute a stable target, with the greedy $\max$, $\; y = r + \gamma \max_{a} q(s', a; \theta^{-})$

- The gradient step changes $\theta$ only. $\theta^{-}$ stays frozen.

---
layout: top-title
color: light
align: lt
title: The fix
---

:: title ::

# Update the Target Every While

:: content ::

- Update the target network every $C$ steps by copying the weights, $\theta^{-} \leftarrow \theta$.
- Between two copies, the target is a fixed label, just like in supervised learning.
- The DQN paper on Atari used $C = 10{,}000$ updates.

What if $C = 1$? <span v-click style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">we copy after every step, so we are back to one network</span>

<AdmonitionType type='important'>
By adding this delay to the target, DQN gets the stability that deep learning needs to converge in a reinforcement learning setting.
</AdmonitionType>

---
layout: section
color: sky
---

# Part 3: Experience Replay

---
layout: top-title
color: light
align: lt
title: What is left
---

:: title ::

# Issues That Are Still Left

:: content ::

The target network fixes the moving target. Two problems remain.

- **Successive samples are correlated, i.e. not IID.** In Breakout, a hundred frames in a row look almost the same. Training on them in order is like studying one page a hundred times and then forgetting the rest of the book.
- **Small updates to $q$ may change the policy, and with it the data.** If $q$ starts to like "go left", the agent goes left, so the next batch is all left-side screens, so $q$ learns more about the left side only.

<v-click>

**Solution**: experience replay, which removes the correlations in the observations.

</v-click>

---
layout: top-title
color: light
align: lt
title: The fix
---

:: title ::

# Experience Replay

:: content ::

![Experience replay: store transitions, then sample a random mini-batch](./images/lec9_replay.svg){width=62% .mx-auto}

- The agent stores each experience $(s_t, a_t, r_{t+1}, s_{t+1})$ in a large memory called the **replay buffer** (or replay memory).
- During training, it samples a **random mini-batch** of past experiences to update the policy network.
- The target network is still updated every $C$ steps.

---
layout: top-title
color: light
align: lt
title: Why it works
---

:: title ::

# Why Can We Learn from Old Experience?

:: content ::

The transitions in the buffer were made by **older** policies, not the one we have now.

<v-clicks>

- From lecture 8: Q-learning is **off-policy**. Its target uses $\max_a$, so it does not matter which policy chose the stored actions.
- SARSA needs $a_{t+1}$ from the current policy, so old data would be wrong for it.
- So the off-policy property is what makes the replay buffer possible.
- A bonus: each transition is used in many mini-batches, not once and thrown away.

</v-clicks>

---
layout: top-title
color: light
align: lt
title: Summary
---

:: title ::

# DQN

:: content ::

- **Stability**
  - The weights of the target network $\theta^{-}$ stay fixed for $C$ training steps.
  - This makes the target $y$ a stable reference point for the policy network to chase.
- **Decoupling**
  - The predicted value changes every step. The target value stays the same for $C$ steps.
- **Update rule**
  - After $C$ steps, copy the weights of the policy network to the target network, $\theta \rightarrow \theta^{-}$.
  - The target is refreshed now and then, but not all the time.
- **Replay**
  - Random mini-batches from the buffer break the correlation between samples.

---
layout: top-title-two-cols
color: light
align: l-lt-lt
columns: is-7
title: The algorithm
class: text-sm
---

:: title ::

# Full Algorithm

:: left ::

1. **Initial population**: play with a random policy and fill the buffer with transitions $(s, a, r, s')$ from many episodes.
2. **Training phase**, at every step
   - Act $\epsilon$-greedy on $\theta$ and store $(s, a, r, s')$.
   - Sample a random mini-batch.
   - Target $y$ from the frozen $\theta^-$, or $y = r$ at the end.
   - Prediction $q(s, a; \theta)$ from the policy network.
   - Compute the loss and update $\theta$.
3. **Update the target network**: every $C$ steps, copy $\theta$ to $\theta^-$.

:: right ::

![Flow diagram of the DQN loop](./images/lec9_dqn_loop.svg){width=85% .mx-auto}

---
layout: top-title
color: light
align: lt
title: Your turn
class: text-sm
---

:: title ::

# Activity 2: One Mini-batch by Hand

:: content ::

Three transitions were sampled from the buffer, with $\gamma = 0.9$ and the actions ordered left, right, nothing. **Compute $y$ for each, then the loss as the mean of the squared errors.** Three minutes, in pairs.

| $(s, a, r, s')$ | $q(s, a; \theta)$ | $q(s', \cdot\,; \theta^-)$ | Target $y$ |
|---|---|---|---|
| $(s_1, \text{right}, 1, s_2)$ | 5 | 2, 5, 3 | <span v-click="1" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">$1 + 0.9 \times 5 = 5.5$</span> |
| $(s_3, \text{left}, 0, s_4)$ | 4 | 4, 1, 2 | <span v-click="2" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">$0 + 0.9 \times 4 = 3.6$</span> |
| $(s_5, \text{nothing}, -1, \text{end})$ | 0 | none, it ended | <span v-click="3" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">$-1$</span> |

<v-click at="4">

Errors $0.5$, $-0.4$, $-1$, so the loss $= \frac{1}{3}(0.25 + 0.16 + 1) \approx 0.47$. The targets use $\theta^-$ and the predictions use $\theta$. The three transitions come from different times, maybe different episodes, and that is the point.

</v-click>

---
layout: top-title
color: light
align: lt
title: Example
---

:: title ::

# Example: Atari Breakout

:: content ::

![Four stacked frames go into a network that outputs one Q-value per action](./images/lec9_atari.svg){width=66% .mx-auto}

| State | Actions | Reward |
|---|---|---|
| the last 4 grey frames | left, right, nothing, fire (launch the ball) | $+1$ per brick (score clipped); losing the ball gives $0$ |

DQN learns to maximize the total reward by moving the paddle.

Why 4 frames and not 1? <span v-click style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">one frame shows where the ball is, not where it is going, so one frame is not Markov</span>

---
layout: top-title
color: light
align: lt
title: Lab preview
class: text-sm
---

:: title ::

# DQN in One Loop

:: content ::

```python
target_net = copy.deepcopy(q_net)                   # θ⁻ starts as a copy of θ
buffer = deque(maxlen=50_000)

for step in range(total_steps):
    a = eps_greedy(q_net, s, eps)
    s2, r, terminated, truncated, _ = env.step(a)
    buffer.append((s, a, r, s2, terminated))         # store
    s = env.reset()[0] if (terminated or truncated) else s2

    if len(buffer) < 1_000:                          # fill the buffer first
        continue
    S, A, R, S2, T = sample(buffer, batch_size=64)   # random mini-batch
    with torch.no_grad():                            # no gradient into the target
        y = R + gamma * target_net(S2).max(1).values * (1 - T)
    q = q_net(S).gather(1, A.unsqueeze(1)).squeeze(1)   # only the action taken
    loss = F.mse_loss(q, y)
    opt.zero_grad(); loss.backward(); opt.step()

    if step % C == 0:
        target_net.load_state_dict(q_net.state_dict())  # θ⁻ ← θ
```

Try it: run it on `CartPole-v1`, then set `C = 1` and compare the reward curves.

---
layout: top-title
color: light
title: Apply it
---

:: title ::

# Questions for the DQN Paper

:: content ::

**Mnih et al.**, _Human-Level Control Through Deep Reinforcement Learning_, Nature (2015)

1. The same network and the same settings were used for 49 Atari games. Why is that the main claim of the paper?
2. What goes into the network and what comes out? Why one output per action, and not $(s, a)$ as the input?
3. The rewards were clipped to $-1$, $0$ and $+1$. Why? What does the agent lose?
4. Find the table where they turn off the replay and the target network. Which one hurts more?
5. Find a game where DQN stays far below human level. What makes it hard?

---
layout: top-title
color: light
title: Apply it
---

:: title ::

# Questions for the Balloon Paper

:: content ::

**Bellemare et al.**, _Autonomous Navigation of Stratospheric Balloons Using Reinforcement Learning_, Nature (2020)

1. Write the state, the action and the reward in one line each.
2. The balloon can only go up or down. How can it stay over one place?
3. Why a network and not a table here?
4. Was the agent trained on real flights or in a simulator? Why does that matter for a replay buffer?
5. Compare it with Breakout. What plays the role of the screen frames?

---
layout: section
color: sky
---

# Part 4: Practice

---
layout: top-title
color: light
align: lt
title: Practice
class: text-sm
---

:: title ::

# Table or Network?

:: content ::

For each problem: **a Q-table or DQN** (or neither yet), **why**, and **what the state is**. In pairs, two minutes each.

| | Problem |
|---|---|
| **1** | The cliff walking grid of last week, 4 rows and 12 columns. |
| **2** | An agent plays Pong from the screen images alone. |
| **3** | A thermostat. The state is the room temperature and the outside temperature, both real numbers. Actions: heat on, heat off. |
| **4** | One traffic light. The state is the queue length of 4 lanes, each from 0 to 50 cars. |
| **5** | A robot arm. The actions are the torques of 6 joints, each any real number. |
| **6** | Data center cooling, learned from a year of logs of how the operators set the fans. |

---
layout: top-title
color: light
align: lt
title: Reflect
---

:: title ::

# Debrief

:: content ::

- When was a table still fine? <span v-click="1" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">few states that you can list, like the cliff</span>

- What sent you to DQN? <span v-click="2" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">images, real numbers, or a huge count like $51^4 \approx 6.8$ million</span>

- Why can DQN not do the robot arm? <span v-click="3" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">the target needs $\max_a$, i.e. one output per action, and real-valued actions have endless outputs</span>

- Which part of DQN let you use the fan logs? <span v-click="4" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">off-policy Q-learning, so the logs can go into the replay buffer</span>

- Your project: is your state small enough for a table? <span v-click="5" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">if not, and your actions are discrete, swap the table for a DQN</span>

---
layout: top-title
color: light
align: lt
title: Avoid these
class: text-sm
---

:: title ::

# Common Mistakes

:: content ::

- Computing the target with the policy network. That is the one-network DQN, and it is unstable.
- Letting the gradient flow into the target. Compute $y$ under `torch.no_grad()`.
- Forgetting that $y = r$ when $s'$ is the end of the episode. Adding $\gamma \max_a q(s', a)$ of a state after the end is a common bug.
- Putting the error on all outputs. Only the output of the action taken has a target.
- Sampling the buffer in order. Then the replay buffer does nothing.
- Starting to train when the buffer has only a few transitions. Fill it first.
- Reading one lucky run as the result. DQN is noisy, so plot several seeds.

---
layout: top-title
color: light
align: lt
title: Your turn
---

:: title ::

# Practice Check

:: content ::

1. Give two reasons why a Q-table fails for an Atari game.
2. Write the DQN target and the DQN loss. Which network appears in each?
3. $r = 2$, $\gamma = 0.5$, the target network gives $q(s', \cdot\,; \theta^-) = (6, 8, 4)$, and the policy network gives $q(s, a; \theta) = 5$. Compute $y$ and the loss.
4. In question 3, what is $y$ if $s'$ is the end of the episode?
5. What does the target network fix? What does the replay buffer fix?
6. Why does experience replay work with Q-learning but not with SARSA?
7. Why does the Atari state use 4 frames and not 1?

---
layout: grid-cards
cols: 4
---

# Key Ideas

:: card-1 ::
#### The table fails
Too many states, and nothing carries over between similar ones

:: card-2 ::
#### Q-network
$q(s, a; \theta)$, the state goes in and one value per action comes out

:: card-3 ::
#### Regression
Loss $(y - q(s, a; \theta))^2$, i.e. the squared TD error

:: card-4 ::
#### Moving target
With one network, every step moves the label too

:: card-5 ::
#### Target network
$y$ uses a frozen $\theta^-$, copied from $\theta$ every $C$ steps

:: card-6 ::
#### Replay buffer
Store transitions, train on random mini-batches

:: card-7 ::
#### Off-policy
Old data in the buffer is fine, because of the $\max$

:: card-8 ::
#### Limit
One output per action, so discrete actions only

---
layout: top-title
color: sky-light
align: lt
title: Before next week
---

:: title ::

# Before We Meet Again

:: content ::

1. **Read Sutton and Barto, Section 16.5** on Atari game play.
2. **Write a short response to the DQN paper or the balloon paper**, with a focus on the questions on the slide.
3. **Read for next week**: Olivecrona et al., _Molecular De-Novo Design Through Deep Reinforcement Learning_, Journal of Cheminformatics (2017).
4. **Project**: if your state is too large for a table, swap the table for a DQN this week.

Next lecture: what to do when the actions are real numbers too, i.e. policy gradients and REINFORCE.

<AdmonitionType type='tip'>
Before you trust a DQN curve, run it with <code>C = 1</code> and with replay turned off. If nothing changes, something in your code is not doing what you think.
</AdmonitionType>

---
layout: section
title: Questions
class: text-center
---

# Learn More

[Course Homepage](https://github.com/m-fakhry/DSAI-402-RL)
