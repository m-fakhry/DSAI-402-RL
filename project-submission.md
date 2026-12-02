# Project submission: Docker image, demo, and mentor verification

## 1. The project is submitted as a Docker image on Dec 14

Build your project as a Docker image and push it to Docker Hub.

- Name the repository `dsai402-2627-<team-name>` and tag the image `final`.
- Keep the repository **private** and add the three of us as collaborators with read access. The docker usernames will be announced later. In Docker Hub: open the repository, go to Settings, then Collaborators, then add each username.
- The image must contain everything needed to reproduce your result: code, the trained model weights, and a README. IT should also has the project code.
- Running the image must load system and run it. No training at demo time. If it is research, it should load the saved models and evaluate the models on the test data and show these numbers. 
- Give one default command that does this, for example:

  ```bash
  docker run --rm <your-dockerhub-user>/dsai402-2627-<team-name>:final
  ```

- The image must run on CPU only, on a laptop with no GPU.
- Keep the evaluation run under 5 minutes.
- Pin your library versions and fix the random seed so the printed numbers come out the same on our machine as on yours.

Pull and run your own image on a clean machine before you submit. If we cannot pull it and cannot run it, the project is not submitted and grades will be deducted.

## 2. What goes on Moodle by Saturday, December 20

A PDF file that has the following: 

- The Docker Hub repository link.
- The exact `docker pull` and `docker run` commands.
- The final report.
- Your slides.
- The mentor comment.


## 3. Presentation: 15 minutes plus 5 minutes of questions

- Demos run in weeks 14 and 15. Slots will be posted on Moodle.

- State your track on the first slide: Scientist, Engineer or Innovator. The track tells us how to evaluate as each one is evaluated differently (look at the project proposal evaluation document).

- Every talk covers the problem and its domain, your MDP formulation, the environment, the non-RL baseline, the trained agent with its training curves and an honest look at where the agent works and where it fails. Then you run the container live in front of us.
  
- What to spend the rest of the time on depends on the track:

| Track | Spend the time on |
|---|---|
| Scientist | The research question, the ablations, the seeds and the variance |
| Engineer | The running system, its robustness, its reproducibility and the cost of inference |
| Innovator | Who has this problem, what they do about it today, why RL helps and what scaling it would take |

Every member of the team speaks.

## 4. Verifying the output with your mentor

Your mentor has to confirm that the output of your agent makes sense in their field. Any one of these three ways is fine:

- The mentor joins your demo, in person or online, and confirms it there.
- You run the container together with the mentor before the demo and submit a short verification note signed by the mentor.
- The mentor emails me a short comment directly.

In all three cases we need a short written comment from the mentor with the final report, saying that they saw the output and whether it is reasonable for their domain.

Deadlines are firm.
