# cramspeech

Speech for CRAM. It listens to a microphone, finds where somebody spoke and paused
with the Silero voice activity model, and transcribes each utterance with
[faster-whisper](https://github.com/SYSTRAN/faster-whisper). The command `nlp-listen` publishes
every heard sentence on ROS, and `PlanModel` turns a heard instruction into a plan.

## Listening on ROS

```bash
source /opt/ros/jazzy/setup.bash   # rclpy and std_msgs come from the ROS installation
nlp-listen --list-devices          # the input devices, the default one starred
nlp-listen --device <name>         # any unique part of a listed name
nlp-listen --echo                  # the robot also says every heard sentence back
```

`nlp-listen` listens from its start until it is stopped with Ctrl+C or SIGTERM. Each utterance
it heard words in goes out as a `std_msgs/String`:

| Topic | For | Published |
|---|---|---|
| `whisper_out` | anyone who acts on what was said | always |
| `/tts_text` | the robot's `tts_node`, which says the sentence back | only with `--echo` |

Options: `--model-size` (`tiny`, `base`, `small`, default `small`), `--compute-type`
(`int8`, `float16`, `float32`, default `int8`) and `--language` (`en`, `de`, default `en`).
`nlp-listen --help` lists them.

## From Python

```python
from cramspeech.microphone import Microphone
from cramspeech.speech_recognizer import SpeechRecognizer
from cramspeech.transcription import WhisperTranscriber

recognizer = SpeechRecognizer(microphone=Microphone(device=6), transcriber=WhisperTranscriber())

print(recognizer.hear(duration=5.0).text)                # records for 5 s
print(recognizer.hear_next_utterance(timeout=10.0).text) # waits for one utterance
for transcript in recognizer.hear_utterances():          # every utterance, until you stop
    print(transcript.text)
```

`hear_next_utterance` raises `NothingHeard` when nobody starts speaking within the timeout. All
listening raises `MicrophoneStopped` when the device stops delivering audio.

## A plan from an instruction

`PlanModel` turns a spoken instruction into a plan with a trained language model in GGUF format,
run by [llama.cpp](https://github.com/ggml-org/llama.cpp). It reads the map from the live world,
with the robot and the operator in the room the robot stands in:

```python
from pathlib import Path

from cramspeech.inference.plan_model import PlanModel
from cramspeech.plan_dataset.state import EpisodeContext

plan_model = PlanModel(model_path=Path("plan-q4.gguf"))

context = EpisodeContext.from_world(world=world, robot_root=robot.root)
transcript = recognizer.hear_next_utterance(timeout=10.0)
plan = plan_model.write_plan(instruction=transcript.text, context=context)
for command in plan.commands:                   # one command plan per spoken command
    print(command.to_python_text())
annotation = context.scene.semantic_annotations["fridge_1"]   # what an identifier stands for
```

- The prompt is the training chat of the plan dataset: the system prompt, the map and the
  instruction.
- The model can only write what `PlanGrammar` allows: the calls of the plan language, with an
  identifier of the map as every location and any words for objects and people.
- Every identifier of the map stands for its annotation of the world, except the room and the
  floor of a world without rooms. Objects found by spoken words have none.
- The model is loaded on the first instruction and then kept.

## Training the plan model

`cramspeech.plan_training.supervised_fine_tuning` fine-tunes a language model with LoRA on
the plan dataset and exports the GGUF file `PlanModel` loads. It needs
[Unsloth](https://github.com/unslothai/unsloth), which is not part of the CRAM workspace,
because it pins versions of `transformers` and `huggingface-hub` older than the workspace's.
Install it into an environment of its own, here `~/.envs/unsloth` (Unsloth, TRL, PEFT,
`datasets`, PyTorch and TensorBoard), and point `PYTHONPATH` at the sources it imports:

```bash
export PYTHONPATH=$PWD/krrood/krrood-core/src:$PWD/krrood/krrood-serialization/src:$PWD/cramspeech/src
HIP_VISIBLE_DEVICES=0 ~/.envs/unsloth/bin/python -m cramspeech.plan_training.supervised_fine_tuning \
    --dataset-directory data/gpsr_plan_dataset_2026-12-04 \
    --run-directory ~/i/gpsr_planner_runs/qwen2.5_3b_1500
```

- `--help` lists every setting with its default. By default the run fine-tunes
  Qwen2.5-3B-Instruct with LoRA rank 32, alpha 64 and dropout 0.05 on the first 1,500
  records for at most `--maximum-step-count` 200 optimizer steps.
- `--maximum-step-count 10` with a short `--evaluation-interval-steps` makes a trial run of
  a few minutes.
- The model learns only the plans: the system prompt, the map and the instruction are masked
  out of the loss. The text it trains on is the chat `PlanModel` prompts with, not the
  chat template of the tokenizer.
- Every `--evaluation-interval-steps` steps the run computes the validation loss and lets the
  model write the plans of drawn validation records. It keeps the checkpoint with the most
  plans exactly right and stops once that share has not improved for
  `--early-stopping-patience` evaluations.
- The run directory must not exist yet. The run writes `checkpoints/`, `tensorboard/`
  (`tensorboard --logdir <run directory>/tensorboard`), `lora_adapter/`, `summary.json` with
  the scores of the best model on the test files, `merged_model/` with the best model merged
  at 16 bits, and `merged_model_gguf/` with the GGUF file for `PlanModel`.
- On an AMD graphics card, `HIP_VISIBLE_DEVICES` selects the card ROCm trains on.

## Setup

- `cramspeech` is not part of a plain `uv sync`. Install it from the repository root with
  `uv sync --extra speech --active --inexact`, where `--inexact` keeps what is already installed.
- `PlanModel` runs on llama-cpp-python, which the CRAM workspace already installs for robokudo.
- The microphone is read through [sounddevice](https://python-sounddevice.readthedocs.io), which
  needs the PortAudio library on Linux: `sudo apt install libportaudio2`.
- `nlp-listen --list-devices` (or `InputDevice.list_available()`) lists the input devices. Pass an
  index or a unique part of a name as `Microphone(device=...)` or `nlp-listen --device ...`.
- The Whisper model is downloaded from Hugging Face on the first transcription, not at install
  time, and cached in `~/.cache/huggingface/hub` (`small` is about 480 MB). To fetch it
  beforehand: `python -c "import faster_whisper; faster_whisper.download_model('small')"`.
- `nlp-listen` needs a sourced ROS 2 installation. The Python API works without ROS.
- As installed, llama-cpp-python runs `PlanModel` on the CPU. On a laptop with an NVIDIA graphics
  card and the CUDA toolkit, rebuild llama-cpp-python once with CUDA switched on, and the model
  runs on the graphics card from then on:

  ```bash
  CMAKE_ARGS="-DGGML_CUDA=on" uv sync --extra speech --active --inexact \
      --reinstall-package llama-cpp-python --no-cache
  ```

  Run it again whenever llama-cpp-python is updated, since a new version is built for the CPU
  again. `PlanModel` needs no setting for either: `ComputeDevice.GPU`, the default, uses the
  graphics card when the build has CUDA and the CPU otherwise.
