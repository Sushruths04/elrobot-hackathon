<img src="docs/media/header.webp" width="100%" alt="ElRobot. A desk-tidying robot arm, built in 48 hours in Berlin.">

**Put a pen on the desk and this arm finds it, picks it up and drops it in a box.** Nobody steers it. We gave it one camera, eight motors and a weekend.

[Watch the films](#films) · [Slides](https://htmlpreview.github.io/?https://github.com/Sushruths04/elrobot-hackathon/blob/main/presentation/slides.html) · [Presentation video](https://github.com/Sushruths04/elrobot-hackathon/releases/download/submission-2026-11-22/Autonomous_House_Helper_Presentation_1080p.mp4)

## How it works

<img src="docs/media/how-it-works.webp" width="100%" alt="1. Look: A camera sees the desk. A vision model names the object. 2. Aim: Its position is turned into millimetres on the table. 3. Grab: The arm moves in. The motor tells if it holds something. 4. Check: A new photo shows if it worked. If not, it tries again.">

## What it can do

| Task | What happened on the real arm |
|---|---|
| Pens and markers into a box | Works. The fastest logged run took 23 seconds. |
| Bottle caps | Works. The arm holds a duster with a magnet inside, and the caps jump onto it. |
| Stacking LEGO bricks | Not reliable yet. It placed one brick well, then small position errors got in the way. |

These come from a small number of runs, so they show what is possible, not a success rate. [Every run, including the misses](docs/RESULTS.md)

## A twin in simulation

<img src="docs/twin/twin_vs_real_f0616.png" width="100%" alt="The real arm on the left and its simulated copy on the right, in the same position above a white box">

<sub>Left: the real arm. Right: the same recorded move in MuJoCo. On this move the two stay within 7 mm of each other on average. <a href="docs/MUJOCO_TWIN_REPORT.md">Report</a></sub>

## Films

| Pens and markers | LEGO |
|---|---|
| [Film 1](presentation/videos/pen_real_1.mp4) · [Film 2](presentation/videos/pen_real_2.mp4) · [Film 3](presentation/videos/pen_real_3.mp4) | [Film 1](presentation/videos/lego_real_1.mp4) · [Film 2](presentation/videos/lego_real_2.mp4) |

Also: [bottle caps with the magnet duster](presentation/videos/duster_005058.mp4) · [real arm next to its twin](presentation/videos/twin_sidebyside.mp4)

## Try it without a robot

```bash
git clone https://github.com/Sushruths04/elrobot-hackathon.git
cd elrobot-hackathon
python3 -m venv --system-site-packages .venv
.venv/bin/pip install 'mcp<2' anthropic pybullet pillow numpy ultralytics
git clone https://github.com/norma-core/norma-core vendor/norma-core-src
.venv/bin/python scripts/selftest_sim.py
```

For the real arm, follow the [setup guide](docs/SETUP.md) and the [runbook](docs/REAL_RUNBOOK.md).

---

Team project, NormaCore track, HackLab Berlin, 21 and 22 November 2026.

<sub><a href="docs/README_previous.md">Earlier version of this page</a></sub>
