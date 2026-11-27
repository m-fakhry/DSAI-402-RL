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
lecture: 8 - TD Control
slide:
  disableSlideNumbers: true
slide_info: false
---

# Reinforcement Learning <br> (DSAI 402)
## Lecture 8: TD Control, SARSA and Q-learning

**Prof. Mohamed Ghalwash**
<Email v="mghalwash@zewailcity.edu.eg" />
_Zewail City University_

:: note ::

Lecture 8, Monday 23 November 2026

---
layout: top-title
color: sky-light
align: lt
title: Today
---

:: title ::

# Agenda

:: content ::

**Objectives**: run both updates by hand, say which policy each one learns, explain on-policy and off-policy, and pick one for a given problem.

- Recap: the four update rules we have, and why control needs $Q$
- SARSA: the on-policy TD control update
- Q-learning: the off-policy TD control update
- The same experience, two different updates: on-policy and off-policy
- Cliff walking: the safe path and the optimal path
- Apply it: this week's application paper, the elevator controller
- Practice it: pick the algorithm for six problems

Next week: what to do when the table is too large, i.e. function approximation and DQN.

---
layout: top-title
color: light
align: lt
title: Recap
---

:: title ::

# Every Update Rule So Far

:: content ::

$$
\begin{array}{rlll}
\text{Policy evaluation} & \Rightarrow \qquad &
v_\pi(s) & = \sum_a \pi(a|s) \sum_{s^\prime} p(s^\prime|s,a) \left[ r(s,a,s^\prime) + \gamma v_\pi(s^\prime) \right]
\\\\
\text{Value iteration} & \Rightarrow \qquad &
v(s) & = \max_a \sum_{s^\prime} p(s^\prime|s,a) \left[ r(s,a,s^\prime) + \gamma v(s^\prime) \right]
\\\\
\text{MC} & \Rightarrow \qquad &
V(S_t) & = V(S_t) + \alpha \left[ \textcolor{#eb6834}{G_t} - V(S_t) \right]
\\\\
\text{TD(0)} & \Rightarrow \qquad &
V(S_t) & = V(S_t) + \alpha \left[ \textcolor{#2a78d6}{R_{t+1} + \gamma V(S_{t+1})} - V(S_t) \right]
\\
\end{array}
$$

- The first two need the model $p(s^\prime|s,a)$. The last two only need experience.
- The first one evaluates a fixed policy. The second one improves it with the $\max$.

---
layout: top-title
color: light
align: lt
title: Recap
---

:: title ::

# All Four Learn $v$. Control Needs $q$

:: content ::

With a model, $V$ is enough, because we can look one step ahead and pick

$$
\arg\max_a \sum_{s^\prime} p(s^\prime|s,a) \left[ r(s,a,s^\prime) + \gamma V(s^\prime) \right]
$$

<v-click>

Without a model, that sum cannot be computed, so a state value cannot tell us what to do. We learn an action value instead and pick $\arg\max_a Q(s, a)$.

</v-click>

<v-click>

The TD(0) update then changes one small thing: the state $S_t$ becomes the pair $(S_t, A_t)$.

$$
Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha \big[\, \text{target} - Q(S_t, A_t) \,\big]
$$

**The whole lecture is about one question: what is the target?** There are two sensible answers, and they give two different algorithms.

</v-click>

---
layout: section
color: sky
---

# Part 1: SARSA

---
layout: top-title
color: light
align: lt
title: The update
---

:: title ::

# SARSA: On-policy TD Control

:: content ::

The first answer: take the next action, and use its value.

$$
Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha \big[\, \underbrace{\textcolor{#2a78d6}{R_{t+1} + \gamma\, Q(S_{t+1}, A_{t+1})}}_{\text{SARSA target}} - Q(S_t, A_t) \,\big]
$$

In state $S_t$, **take** action $A_t$, see $R_{t+1}$ and $S_{t+1}$, then **choose** $A_{t+1}$ with the $\epsilon$-greedy policy and use it in the update.

- One update needs five things: $S_t, A_t, R_{t+1}, S_{t+1}, A_{t+1}$. That is the name, SARSA.
- $A_{t+1}$ is chosen before the update and is then really taken in the next step. Nothing is thrown away.
- If $S_{t+1}$ is the end of the episode, the target is only $R_{t+1}$, because $Q$ of the end is 0.

---
layout: top-title-two-cols
color: light
align: l-lt-lt
columns: is-6
title: The algorithm
---

:: title ::

# SARSA

:: left ::

```text
Set Q(s, a) = 0 for every s and a. Q of the end state stays 0

repeat for many episodes:
    S = start state
    A = ε-greedy action from Q in S
    repeat until S is the end:
        take A, see R and S'
        A' = ε-greedy action from Q in S'
        Q(S, A) = Q(S, A) + α [ R + γ Q(S', A') − Q(S, A) ]
        S, A = S', A'
```

- It is **GPI again**: the update improves $Q$ and the $\epsilon$-greedy choice improves the policy, both every step.
- The policy keeps changing while we learn, so $Q$ chases a moving target.

:: right ::

![Flow diagram of the SARSA loop](./images/lec8_flow_sarsa.svg){width=90% .mx-auto}

---
layout: top-title-two-cols
color: light
align: l-lt-lt
columns: is-5
title: Your turn
---

:: title ::

# Activity 1: SARSA by Hand

:: left ::

![A small cliff with four columns and two rows](./images/lec8_minicliff.svg){width=92%}

Every move costs $-1$, the two red cells send the agent back to S, and reaching G ends the walk.

All $Q$ start at 0, $\alpha = 0.5$ and $\gamma = 1$.

:: right ::

**Fill in the five updates of walk 1.** Two minutes, in pairs.

| Step | Target | New $Q$ |
|---|---|---|
| (S, up) | <span v-click="1" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">$-1 + Q(A, \text{right}) = -1$</span> | <span v-click="1" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">$-0.5$</span> |
| (A, right) | <span v-click="2">$-1 + 0 = -1$</span> | <span v-click="2">$-0.5$</span> |
| (B, right), (C, right) | <span v-click="2">$-1$ each</span> | <span v-click="2">$-0.5$ each</span> |
| (D, down) | <span v-click="3" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">$-1$, the walk ends</span> | <span v-click="3" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">$-0.5$</span> |

---
layout: top-title-two-cols
color: light
align: l-lt-lt
columns: is-7
title: Your turn
---

:: title ::

# Activity 1: Walk 2 on the Same Path

:: left ::

Start from the values after walk 1, i.e. $-0.5$ for each of the five pairs and 0 everywhere else.

| Step | Target | New $Q$ |
|---|---|---|
| (S, up) | <span v-click="1" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">$-1 + (-0.5) = -1.5$</span> | <span v-click="1" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">$-1.0$</span> |
| (A, right) | <span v-click="2">$-1.5$</span> | <span v-click="2">$-1.0$</span> |
| (B, right), (C, right) | <span v-click="2">$-1.5$ each</span> | <span v-click="2">$-1.0$ each</span> |
| (D, down) | <span v-click="3">$-1$</span> | <span v-click="3">$-0.75$</span> |

:: right ::

<v-click at="4">

- The values grow toward the true cost of the path, one walk at a time.
- The last step is the only one that sees a real end, so it moves on its own. Every other pair learns from the pair after it.
- **Note the order**: $Q(S, \text{up})$ is updated with the *old* value of $Q(A, \text{right})$, before that pair is updated later in the same walk.

</v-click>

---
layout: section
color: sky
---

# Part 2: Q-learning

---
layout: top-title
color: light
align: lt
title: The update
---

:: title ::

# Q-learning: Off-policy TD Control

:: content ::

The second answer: do not wait for the next action, use the **best** action of the next state.

$$
Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha \big[\, \underbrace{\textcolor{#eb6834}{R_{t+1} + \gamma \max_{a} Q(S_{t+1}, a)}}_{\text{Q-learning target}} - Q(S_t, A_t) \,\big]
$$

In state $S_t$, **take** action $A_t$ with the $\epsilon$-greedy policy, see $R_{t+1}$ and $S_{t+1}$, and update. The next action is not needed.

- The update does not care which action the agent takes next. It may even explore and do something silly.
- The $\max$ is the same $\max$ as in value iteration, but over experience instead of over a model.
- It is the same five-item experience minus the last one: $S_t, A_t, R_{t+1}, S_{t+1}$.

---
layout: top-title-two-cols
color: light
align: l-lt-lt
columns: is-6
title: The algorithm
---

:: title ::

# Q-learning

:: left ::

```text
Set Q(s, a) = 0 for every s and a. Q of the end state stays 0

repeat for many episodes:
    S = start state
    repeat until S is the end:
        A = ε-greedy action from Q in S
        take A, see R and S'
        Q(S, A) = Q(S, A) + α [ R + γ max_a Q(S', a) − Q(S, A) ]
        S = S'
```

Spot the three differences from SARSA:

<v-clicks>

1. The action is chosen inside the loop, not carried over from the step before.
2. The target uses $\max_a Q(S', a)$, not $Q(S', A')$.
3. Nothing is remembered between steps except $S$.

</v-clicks>

:: right ::

![Flow diagram of the Q-learning loop](./images/lec8_flow_q.svg){width=90% .mx-auto}

---
layout: top-title
color: light
align: lt
title: Side by side
---

:: title ::

# One Step, Two Backups

:: content ::

![Backup diagrams of SARSA and Q-learning](./images/lec8_backup.svg){width=78% .mx-auto}

SARSA follows the one branch the policy picked. Q-learning looks at every branch of $s^\prime$ and keeps the best one.

---
layout: top-title
color: light
align: lt
title: Side by side
---

:: title ::

# The Two Loops Side by Side

:: content ::

![Flow diagrams of the SARSA loop and the Q-learning loop](./images/lec8_flow.svg){width=60% .mx-auto}

---
layout: top-title
color: light
align: lt
title: Your turn
class: text-sm
---

:: title ::

# Activity 2: One Experience, Two Updates

:: content ::

The agent is in cell $X$ next to the cliff and moves right: it gets $R = -1$ and lands in $Y$. Its values now, in the middle of training:

$$
Q(X, \text{right}) = -5 \qquad Q(Y, \text{right}) = -4 \qquad Q(Y, \text{up}) = -6 \qquad Q(Y, \text{down}) = -20
$$

In $Y$ the $\epsilon$-greedy policy explores and picks **down**, the step toward the cliff. Take $\alpha = 0.5$ and $\gamma = 1$. **Compute both updates of $Q(X, \text{right})$**, three minutes, in pairs.

| | Target | New $Q(X, \text{right})$ |
|---|---|---|
| **SARSA** | <span v-click="1" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">$-1 + (-20) = -21$</span> | <span v-click="1" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">$-5 + 0.5(-21 + 5) = -13$</span> |
| **Q-learning** | <span v-click="2" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">$-1 + \max(-4, -6, -20) = -5$</span> | <span v-click="2" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">$-5 + 0.5(-5 + 5) = -5$</span> |

<v-click at="3">

Same experience, two different answers. SARSA learned that the cliff is dangerous. Q-learning learned nothing new: it assumes the agent will not step in.

</v-click>

---
layout: statement
color: light
---

## So what does "on-policy" mean? 🤔

<br/>

<v-click>

### You already computed it, in Activity 2.

</v-click>

---
layout: top-title
color: light
align: lt
title: On and off
class: text-sm
---

:: title ::

# Behaviour Policy and Target Policy

:: content ::

![One experience, the SARSA target and the Q-learning target](./images/lec8_onoff.svg){width=74% .mx-auto}

- **On-policy**: behaviour and target are the same policy, so **SARSA** improves the $\epsilon$-greedy policy it plays.
- **Off-policy**: they are different, so **Q-learning** plays $\epsilon$-greedy and learns the value of the greedy policy.

---
layout: top-title
color: light
align: lt
title: Why off-policy helps
---

:: title ::

# Why Would Anyone Want Off-policy?

:: content ::

<v-clicks>

- **Explore and still learn the best policy.** The agent can try anything, and $Q$ still moves toward $q_*$, because the $\max$ ignores the exploring.
- **Learn from other people's data.** Logs of doctors treating patients, drivers driving, old runs of an older agent. The actions were not chosen by our policy, and Q-learning does not mind.
- **Learn from old data again and again.** This is what makes the replay buffer of next week possible.

</v-clicks>

<v-click>

<AdmonitionType type='important'>
This is the reason Q-learning, and not SARSA, is the one that grows into DQN next week.
</AdmonitionType>

</v-click>

---
layout: section
color: sky
---

# Part 3: Cliff Walking

---
layout: top-title
color: light
align: lt
title: The problem
---

:: title ::

# The Cliff

:: content ::

![The cliff walking grid](./images/lec8_cliff_blank.svg){width=72% .mx-auto}

- 4 rows and 12 columns, start at S, end at G, and $\gamma = 1$.
- States: the cell. Actions: up, down, left, right. The model is unknown to the agent.

---
layout: top-title
color: light
align: lt
title: The paths
---

:: title ::

# What Each One Learns

:: content ::

![The cliff walking grid with the safe path and the optimal path](./images/lec8_cliff.svg){width=62% .mx-auto}

- Q-learning learns the **optimal** path, the 13-step one along the edge.
- SARSA learns the 17-step path that keeps a row between the agent and the cliff.
- Neither one is a bug. They are the answers to two different questions.

---
layout: top-title
color: light
align: lt
title: The result
class: text-sm
---

:: title ::

# The Shorter Path Costs More While You Learn

:: content ::

![Reward per episode of SARSA and Q-learning on cliff walking](./images/lec8_cliff_reward.svg){width=52% .mx-auto}

- While $\epsilon > 0$, Q-learning keeps **falling** off the edge, so its reward per episode is worse.
- SARSA stays away from the edge and collects **more reward during learning**.
- SARSA is not wrong: with $\epsilon = 0.1$, the edge really is a bad place to stand.

<v-click>

If we let $\epsilon \to 0$ slowly, both end at the optimal policy.

</v-click>

---
layout: top-title
color: light
align: lt
title: Choosing
class: text-sm
---

:: title ::

# Which One Should I Use?

:: content ::

| Your situation | Use |
|---|---|
| Mistakes during learning are cheap, e.g. a simulator | Q-learning |
| Mistakes during learning are expensive, e.g. a real robot, a real patient, real money | SARSA |
| You only have logged data from somebody else's policy | Q-learning, it is the only one of the two that can |
| You want the value of the policy you will actually run, exploration included | SARSA |
| You are going to add a network and a replay buffer | Q-learning |

<AdmonitionType type='tip'>
A short way to remember it: Q-learning learns the best policy, SARSA learns the best policy <b>that you can safely play while still exploring</b>.
</AdmonitionType>

---
layout: top-title
color: light
align: lt
title: Lab preview
class: text-sm
---

:: title ::

# Both in One Loop

:: content ::

```python
Q = np.zeros((n_states, n_actions))
alpha, gamma, eps = 0.5, 1.0, 0.1

for episode in range(500):
    s, _ = env.reset()
    a = eps_greedy(Q, s, eps)                    # SARSA carries its action in
    done = False
    while not done:
        s2, r, terminated, truncated, _ = env.step(a)
        done = terminated or truncated
        if method == "sarsa":
            a2 = eps_greedy(Q, s2, eps)          # chosen first, then really taken
            target = r if terminated else r + gamma * Q[s2, a2]
        else:
            target = r if terminated else r + gamma * Q[s2].max()
        Q[s, a] += alpha * (target - Q[s, a])    # update, then move on
        s = s2
        a = a2 if method == "sarsa" else eps_greedy(Q, s, eps)
```

Try it: run both on `CliffWalking-v0`, plot the reward per episode, then print the greedy path of each.

---
layout: top-title
color: light
title: Apply it
---

:: title ::

# Questions for the Elevator Paper

:: content ::

Crites and Barto, _Improving Elevator Performance Using Reinforcement Learning_, NeurIPS 8 (1996).

1. Write the state, the action and the reward of the elevator problem in one line each.
2. The reward is built from the waiting time of the passengers. Why not simply $-1$ per step?
3. Why can we not solve this one with DP, even though we could simulate the building?
4. The paper uses Q-learning, not SARSA. Given what the agent is controlling, is that a safe choice here? What made it safe?
5. Several elevator cars learn at the same time. Whose actions are in the experience that each car learns from? Does that make the problem on-policy or off-policy for one car?
6. The state is far too large for a table. What did the authors use instead? Which lecture is that?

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

# Pick the Algorithm

:: content ::

For each problem: **which method** (SARSA, Q-learning, or neither yet), **why**, and **what one bad action costs**. In pairs, two minutes each.

| | Problem |
|---|---|
| **1** | A real robot arm learns to place parts. A bad move hits the frame and breaks a part. No simulator. |
| **2** | An agent learns a board game by playing millions of games against itself on a server. |
| **3** | Ten years of hospital records of what the doctors did and how the patients did. No experimenting on patients. |
| **4** | A delivery drone trains in a good simulator first, then keeps learning on real flights. |
| **5** | The building of the paper you read: several cars, buttons on every floor, passengers all day. |
| **6** | An agent learns an Atari game from the screen images alone. |

---
layout: top-title
color: light
align: lt
title: Reflect
---

:: title ::

# Debrief

:: content ::

- What single word in a problem sent you to SARSA? <span v-click="1" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">"real", i.e. exploring costs something</span>

- What sent you to Q-learning? <span v-click="2" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">a simulator, or data from somebody else's policy</span>

- When do the two updates give the same number? <span v-click="3" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">when the next action is the greedy one, which is most of the time with a small $\epsilon$</span>

- What broke both of them again? <span v-click="4" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">too many states for a table</span>

- Your project: how much does one bad action cost you? <span v-click="5" style="background: #fff3b0; padding: 0.1em 0.5em; border-radius: 0.3em;">that answer picks your algorithm</span>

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

- Using $\max_a Q(S', a)$ and still calling it SARSA. The $\max$ is what makes it off-policy.
- Choosing $A'$ for the SARSA update and then choosing a **new** action for the next step. The action in the update must be the action you take.
- Forgetting that the target is only $R$ when the episode ends. Adding $\gamma Q$ of a state after the end is a common bug.
- Being greedy in the behaviour policy. With $\epsilon = 0$ both algorithms stop exploring and get stuck.
- Reading SARSA's longer path on the cliff as a failure. It is the best policy for an agent that keeps exploring.
- Updating $Q(S', A')$ instead of $Q(S, A)$. We change the pair we **left**.

---
layout: top-title
color: light
align: lt
title: Your turn
---

:: title ::

# Practice Check

:: content ::

1. Write the SARSA target and the Q-learning target for the same transition $(S, A, R, S')$.
2. $Q(S,A) = 2$, $R = 1$, $\gamma = 1$, $\alpha = 0.5$, and in $S'$ the values are $Q(S', a_1) = 4$ and $Q(S', a_2) = 10$. The $\epsilon$-greedy policy picks $a_1$. Compute the new $Q(S,A)$ under each algorithm.
3. In question 2, what would have to change for the two algorithms to give the same answer?
4. Name the behaviour policy and the target policy of each algorithm.
5. On the cliff, why does Q-learning get less reward per episode while learning a better policy?
6. An agent learns from the logs of an older agent. Which of the two can you use, and why?
7. Why does SARSA need one more thing in memory than Q-learning inside the loop?

---
layout: grid-cards
cols: 4
---

# Key Ideas

:: card-1 ::
#### Control needs $Q$
Without a model, $V$ cannot tell you what to do

:: card-2 ::
#### SARSA target
$R + \gamma Q(S', A')$, i.e. the action you will really take

:: card-3 ::
#### Q-learning target
$R + \gamma \max_a Q(S', a)$, i.e. the best action of $S'$

:: card-4 ::
#### On-policy
Behaviour and target are the same policy. SARSA

:: card-5 ::
#### Off-policy
You play one policy and learn about another. Q-learning

:: card-6 ::
#### Cliff walking
Q-learning takes the edge, SARSA walks around it

:: card-7 ::
#### Cost of exploring
Cheap, use Q-learning. Expensive, use SARSA

:: card-8 ::
#### Why it matters
Off-policy is what lets a replay buffer work, and that is DQN

---
layout: top-title
color: sky-light
align: lt
title: Before next week
---

:: title ::

# Before We Meet Again

:: content ::

1. **Read Sutton and Barto, Sections 6.4 and 6.5**.
2. **Write a short response to the elevator paper**, with a focus on the questions on the slide.
3. **Read for next week**: Mnih et al., _Human-Level Control Through Deep Reinforcement Learning_, Nature (2015), and Bellemare et al., _Autonomous Navigation of Stratospheric Balloons Using Reinforcement Learning_, Nature (2020).
4. **Project milestone, due next week**: a working RL agent with training curves and your mentor's check.

Next lecture: why the table fails, and how a network takes its place, i.e. function approximation and DQN.

<AdmonitionType type='tip'>
Run both algorithms on your own project environment this week. If they give you the same policy, your $\epsilon$ is probably doing nothing.
</AdmonitionType>

---
layout: section
title: Questions
class: text-center
---

# Learn More

[Course Homepage](https://github.com/m-fakhry/DSAI-402-RL)
