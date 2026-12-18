# SUTURO GPSR: carrying out instructions in simulation

An operator tells the HSR what to do, such as "Bring me the milk." The robot turns each
instruction into a plan and carries it out step by step. `demo.py` simulates the motions
kinematically, which is fast. `mujoco_demo.py` simulates them in MuJoCo and lets the robot
see through RoboKudo.

| File | What it holds |
|---|---|
| `demo.py` | `GpsrDemonstration`: kinematic demo (the scene, the conversation and the order of the steps) |
| `mujoco_demo.py` | `MujocoGpsrDemonstration`: MuJoCo physics and RoboKudo perception variant |
| `step_mapper.py` | `NamedWorld` and `StepMapper`, which turn the steps of a plan into coraplex actions |
| `test_demo.py` | The run in CI: no sound and a stored plan |

## 1. Set up

From the root of the repository:

```
uv sync --extra speech --extra dev
uv tool install piper-tts          # the voice you hear the robot with
```

The plan model uses an NVIDIA graphics card once `llama-cpp-python` is built for it, see
the README of cramspeech. If `nvcc --version` is older than your compiler supports, name the
newer one, such as `CUDACXX=/usr/local/cuda-12.8/bin/nvcc`.

In the shell that runs the demo, source ROS and the packages of your own workspace only:

```
source /opt/ros/jazzy/setup.bash
source ~/suturo_cram_ws/install/local_setup.bash
source .venv/bin/activate
```

> Use `local_setup.bash`, not `setup.bash`, if your workspace was built on top of another
> RoboKudo workspace. `setup.bash` loads that one too, and it hides the RoboKudo of this
> repository.

The plan model [`wijan/better-plan-v2`](https://huggingface.co/wijan/better-plan-v2) (1.9 GB)
is downloaded on the first run. It is based on Qwen2.5-3B, whose licence allows research
only.

## 2. Run

From this folder:

```
python demo.py "Bring me the milk."                  # kinematic, written instructions
python demo.py                                       # kinematic, spoken instructions
python mujoco_demo.py "Bring me the milk."           # MuJoCo + RoboKudo, written instructions
python mujoco_demo.py                                # MuJoCo + RoboKudo, spoken instructions
```

Spoken instructions need a microphone that is the default sound input of this computer. It is open
from the start: when the robot has asked "What can I do for you?", say what it should do. It starts
1.5 s after you stop speaking, comes back when it is done, and asks again, until you press Ctrl+C.
The microphone is muted while the robot speaks and acts. It takes everything it hears in between as
an instruction, so other people should be quiet then.

You hear the robot on the default sound output of the computer that runs the demo, also while
you watch it in cramera. The voice is "Jenny (Dioco)".

To watch the run in cramera, start the viewer with `cramera`, then run:

```
cramera-live demo.py                                 # or mujoco_demo.py, with optional instructions
```

and open <http://127.0.0.1:8711/?live=http://127.0.0.1:8765>. The page waits until the demo has
loaded. MuJoCo and RoboKudo open no windows unless `mujoco_demo.main` is called with `headless=False`.

## 3. What happens

1. **Listening.** `SpeechRecognizer` writes down what the operator says. The names of the
   objects, furniture and rooms are its hotwords.
2. **Planning.** `PlanModel` looks things up in the world and writes a plan.
3. **Ordering.** `RoomVisitPlanner` puts the steps of all plans into as few room visits as
   possible. The robot never carries objects for two commands at the same time.
4. **Acting.** `StepMapper` turns each step into actions once the step before it is done, so
   they fit the world as it is then.

| Plan step | Actions |
|---|---|
| `navigate` to a place or the operator | `GetReadyToDriveAction`, `ParkArmsAction`, `PathPlanningNavigateAction` |
| `find` an object | `SearchRoomAction` or `SearchSurfaceAction` |
| `pick_up` | `MoveAndPickUpAction` |
| `place` | `MoveAndPlaceAction` with a `ForwardReachingPlaceAction` |
| `give` | the drive to the operator and `TalkAction`; the robot keeps the object in its hand |
| `open`, `close` | `MoveAndOpenAction`, `CloseAction` on the first door, or the first drawer of furniture without a door; kinematic `demo.py` only |
| `count` objects | `SearchRoomAction` or `SearchSurfaceAction` on open surfaces, counting matching objects in the world model |
| `say` | `TalkAction`, which logs the sentence, and `Speaker`, which says it on this computer |

The plan model also writes `find_out`, `answer_question`, `guide` and
`follow`, and looks for people. The robot cannot do these yet: it says so and leaves out the
command.

The simulated operator cannot take anything, so after `give` the hand stays full and the robot
refuses to pick up another object. Ask it to bring something last, and only once per run.

A door needs the hand of the robot. If it holds something, it puts it down on open furniture in the
same room, opens or closes the door, and picks it up again. It opens closed furniture by itself
before it puts something inside. The fridge has no shelf: what the robot puts inside hangs in the
middle of it.
