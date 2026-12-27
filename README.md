<img src="docs/media/header.webp" width="100%" alt="ElRobot. A robot arm that tidies a desk. Built in 48 hours in Berlin.">

ElRobot is a real robot arm that tidies a desk. It uses a camera to find an object, picks it up, and takes a new photo to check that it worked. We built it in 48 hours at HackLab Berlin.

[Watch the films](#films) · [Slides](https://htmlpreview.github.io/?https://github.com/Sushruths04/elrobot-hackathon/blob/main/presentation/slides.html) · [Presentation video](https://github.com/Sushruths04/elrobot-hackathon/releases/download/submission-2026-11-22/Autonomous_House_Helper_Presentation_1080p.mp4)

<img src="docs/media/tissue-and-sweep.webp" width="100%" alt="The arm pulls a tissue out of an open pack, then sweeps coffee beans across the desk with it">

<sub>Real robot, sped up. The film joins two separate runs: pulling out the tissue ([film](presentation/videos/final_032056.mp4)) and sweeping up the beans ([film](presentation/videos/wipe_024526.mp4)). A few beans stayed on the table.</sub>

## How it works

<img src="docs/media/how-it-works.webp" width="100%" alt="Look: A camera sees the desk. A vision model names the object. Aim: Its position is turned into millimetres on the table. Act: The arm moves in. The motor tells if it holds something. Check: A new photo shows if it worked. If not, it tries again.">

## What it can do

| Task | What happened on the real arm |
|---|---|
| Pens and markers into a box | Works. The fastest logged run took 23 seconds. |
| Bottle caps | Works. The arm holds a duster with a magnet inside, and the caps jump onto it. |
| Pulling out a tissue | Works. The camera notices an empty grip and the arm tries again. |
| Sweeping up coffee beans | Mostly works. It moves the pile aside, but a few beans stay behind. |
| Tissue and sweeping in one go | Not solved. In the full run the pack was pushed into the beans. |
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
