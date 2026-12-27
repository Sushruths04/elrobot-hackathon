<p align="center"><img src="../docs/banner.svg" alt="ElRobot House Helper" width="100%"></p>

<p align="center"><img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"> <img src="https://img.shields.io/badge/Claude-D97757?style=for-the-badge&logo=anthropic&logoColor=white" alt="Claude"> <img src="https://img.shields.io/badge/LeRobot-FFD21E?style=for-the-badge&logo=huggingface&logoColor=white" alt="LeRobot"> <img src="https://img.shields.io/badge/MCP-444444?style=for-the-badge" alt="MCP"></p>

<p align="center">
<img src="../docs/media/elrobot-hackathon.webp" width="100%" alt="Three demos on the real arm (48-hour team hackathon, Berlin)" title="Three demos on the real arm (48-hour team hackathon, Berlin)">
<br><sub>Three demos on the real arm (48-hour team hackathon, Berlin)</sub></p>

## At a glance

```mermaid
flowchart LR
n0["Request"] --> n1["AI agent"] --> n2["Robot tools over MCP"]
n3["Cameras"] --> n1
n2 --> n4["Station server"] --> n5["ElRobot arm"]
n5 --> n3
classDef s fill:#eef2ff,stroke:#6366f1,stroke-width:2px,color:#111827
class n0,n1,n2,n3,n4,n5 s
```

# ElRobot hackathon: autonomous house helper

## Demo videos
**Pen and marker pick-and-place**
- [Pen/marker pick-and-place 1](https://github.com/Sushruths04/elrobot-hackathon/raw/main/presentation/videos/pen_marker_pick_place_161329_317.mp4)
- [Pen/marker pick-and-place 2](https://github.com/Sushruths04/elrobot-hackathon/raw/main/presentation/videos/pen_marker_pick_place_161346_001.mp4)
- [Pen/marker pick-and-place 3](https://github.com/Sushruths04/elrobot-hackathon/raw/main/presentation/videos/pen_marker_pick_place_161401_224.mp4)

**LEGO**
- [LEGO 1](https://github.com/Sushruths04/elrobot-hackathon/raw/main/presentation/videos/lego_140915_038.mp4)
- [LEGO 2](https://github.com/Sushruths04/elrobot-hackathon/raw/main/presentation/videos/lego_141350_110.mp4)

**Presentation:** [slides](https://htmlpreview.github.io/?https://github.com/Sushruths04/elrobot-hackathon/blob/main/presentation/slides.html) · [presentation video](https://github.com/Sushruths04/elrobot-hackathon/releases/download/submission-2026-11-22/Autonomous_House_Helper_Presentation_1080p.mp4)

---

# NormaCore hackathon - ElRobot + Claude (HackLab Berlin, 21-22 Nov 2026)

Setup notes: `bin/`, `vendor/` and `.venv` are NOT in git.
- Station binary: https://github.com/norma-core/norma-core/releases/tag/v0.1.0-beta.10 -> `bin/station`
- Upstream source (URDF, protobufs): `git clone https://github.com/norma-core/norma-core vendor/norma-core-src`
- Python: `python3 -m venv --system-site-packages .venv && .venv/bin/pip install 'mcp<2' anthropic pybullet pillow numpy ultralytics`
- Shortcuts for the rig: `./norma help`. Calibration backups: `calibration/`. Findings: `docs/ISSUES.md`.

# HackLab Berlin 21-22 Nov 2026 - NormaCore track starter kit
"AI-Powered Robot Control: integrate the Station API into Codex or Claude so it controls the robot by looking through the cameras."

```
docs/01_STATION_DEEP_DIVE.md   what Station really is (protocol, queues, registers, gotchas)
docs/02_TASK_PREDICTIONS.md    what the challenge probably is, with probabilities
docs/03_WINNING_ANGLES.md      the non-obvious design (action decoder, self-calibration, sensor-verified skills ...)
docs/04_PLAN_48H_AND_PREP.md   prep checklist, hour-by-hour plan, pitch, risks
src/normakit/                  core.py (types+safety) | kin.py (URDF IK) | vision.py | arm.py (skills)
                               sim_backend.py (digital twin) | station_backend.py (real arm)
                               mcp_server.py | agent.py | robotctl.py
scripts/selftest_sim.py        full logic test with zero hardware
scripts/smoke_station.py       first command on site
bin/station                    Station v0.1.0-beta.10 (linux x86_64)
vendor/norma-core-src/         full upstream source + generated Python protobufs
run/station.yaml               Station config (full-res camera frames)
```

## Quick start
```bash
.venv/bin/python scripts/selftest_sim.py                       # no hardware needed
.venv/bin/python -m normakit.mcp_server --backend sim          # MCP over stdio (Claude Code picks up .mcp.json)
ANTHROPIC_API_KEY=... .venv/bin/python -m normakit.agent "put the red block in the blue tray"
# On site:
cd run && ../bin/station --web --tcp --config station.yaml     # http://localhost:8889
.venv/bin/python scripts/smoke_station.py
.venv/bin/python -m normakit.mcp_server --backend station
```

## Status honesty
- Tested (digital twin, `run/selftest.log`, all PASS): IK (0.07 cm), safety guard + e-stop, camera+grid, self-calibration (0.04 cm fit error, 10 points), pixel->table estimate (1.6 cm off on the red block), MCP tool registry (12 tools).
- Known sim issues: the final descent to table height times out in the twin (probably contact with the block/table) - grasping is NOT verified even in sim. The 1.6 cm error is parallax: calibrate with the sticker at the same height as the objects you will pick.
- `agent.py` (Claude loop) and `robotctl.py` were written but not run (no API call made in this session).
- NOT tested: `station_backend.py` against a live Station (running the downloaded binary was not permitted in the dev session). Written from source; expect small fixes.
- Assumptions to verify on the arm: linear map calibrated-range -> URDF limits; `TABLE_Z`; gripper direction (norm 1 = open); sticker colour.
- The task itself is predicted, not known.
