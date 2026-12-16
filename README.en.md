<div align="center">

<a href="README.md"><img src="https://img.shields.io/badge/%F0%9F%87%B0%F0%9F%87%B7_%ED%95%9C%EA%B5%AD%EC%96%B4-lightgrey?style=for-the-badge" alt="한국어"></a>
<a href="README.en.md"><img src="https://img.shields.io/badge/%F0%9F%87%BA%F0%9F%87%B8_English-285BA9?style=for-the-badge" alt="English"></a>

<br><br>

<a href="https://www.kangwon.ac.kr">
  <img src="https://upload.wikimedia.org/wikipedia/commons/3/37/Logo_of_kangwon_national_university.svg" alt="Kangwon National University (KNU) logo" height="64">
</a>

<sub><b>KANGWON NATIONAL UNIVERSITY</b> · College of IT</sub>

<br>

# VoRA

### Voice-Operated Robotic Assistant

**Just ask out loud — the robot arm picks it up and moves it.**<br>
An assistive robot arm that understands voice commands and camera images to pick up and move everyday objects

<br>

<img src="https://img.shields.io/badge/%F0%9F%8F%86_2026_College_of_IT_Capstone-Encouragement_Award-F26E20?style=for-the-badge" alt="2026 College of IT Capstone Encouragement Award">
<img src="https://img.shields.io/badge/Kangwon_National_University-KNU-285BA9?style=for-the-badge" alt="Kangwon National University">

<img src="https://img.shields.io/badge/NVIDIA-GR00T_N1.5-76B900?style=for-the-badge&logo=nvidia&logoColor=white" alt="NVIDIA GR00T N1.5">
<img src="https://img.shields.io/badge/Robot-SO--101_%C2%B7_LeRobot-FFB000?style=for-the-badge&logo=huggingface&logoColor=black" alt="SO-101 LeRobot">
<img src="https://img.shields.io/badge/Voice-GPT_Transcribe_%C2%B7_GPT_5.6_Luna-412991?style=for-the-badge&logo=openai&logoColor=white" alt="GPT Transcribe, GPT 5.6 Luna">
<img src="https://img.shields.io/badge/Python-3.10-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.10">
<img src="https://img.shields.io/badge/PyTorch-2.7-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch 2.7">

<br><br>

<img src="assets/vora-demo.gif" alt="The robot arm moving the grape plush toy into the basket" width="720">

<sub>▶ <a href="assets/vora-demo.mp4">Watch the full-quality demo video (no audio)</a></sub>

<br><br>

<table>
  <tr>
    <td align="center" width="25%"><h2>97.22%</h2><b>Full-task success rate</b><br><sub>175 / 180 trials</sub></td>
    <td align="center" width="25%"><h2>180</h2><b>Real-robot trials</b><br><sub>3 objects × 60 trials</sub></td>
    <td align="center" width="25%"><h2>8.16 s</h2><b>Average latency</b><br><sub>voice input → motion start</sub></td>
    <td align="center" width="25%"><h2>KO · EN</h2><b>Voice commands</b><br><sub>Korean and English</sub></td>
  </tr>
</table>

[Background](#-background) · [System Architecture](#-system-architecture) · [How It Works](#-how-it-works) · [Key Features](#-key-features) · [Results](#-results) · [Project Structure](#-project-structure) · [Getting Started](#-getting-started) · [Team](#-team)

</div>

<br>

## 🎯 Background

As populations age and more people live with physical limitations, the need for technology that helps with daily living keeps growing.

<table>
  <tr>
    <td align="center" width="25%"><h3>21.6%</h3><sub>of the total population<br>is <b>aged 65 or older</b> <sup>[1]</sup></sub></td>
    <td align="center" width="25%"><h3>35.3%</h3><sub>of people with disabilities<br><b>need support with daily living</b> <sup>[2]</sup></sub></td>
    <td align="center" width="25%"><h3>48%</h3><sub>of people with tetraplegia want<br><b>object manipulation with a robot arm</b> <sup>[3]</sup></sub></td>
    <td align="center" width="25%"><h3>57.6%</h3><sub>prefer <b>voice commands</b><br>to control a robot arm <sup>[3]</sup></sub></td>
  </tr>
</table>

According to the 2026 Statistics on the Aged from Korea's Ministry of Data and Statistics, people aged 65 or older make up 21.6% of the total population. The 2023 National Survey on Persons with Disabilities found that 35.3% of people with disabilities need support with daily living. [1, 2]
A 2025 study of people with tetraplegia found that 48% of survey participants wanted to manipulate objects with an assistive robot arm, and 57.6% of respondents to the question on control methods preferred voice commands. [3]

> [!NOTE]
> **VoRA's goal** — Connect speech recognition and AI-based natural-language understanding to robot arm control, so that users can **direct object moves with their voice alone**. VoRA analyzes the user's speech and the camera image to identify the target object and its location, then turns that into real robot motion.

<br>

## 🧠 System Architecture

<p align="center">
  <img src="assets/vora-architecture.png" alt="VoRA system architecture connecting voice commands, visual observations and robot state to the GR00T policy" width="900">
</p>

Speech is converted by STT into a **language instruction**, which is fed into the GR00T policy together with the camera image (**Image Observation**) and the robot's joint state (**Robot State**).
The vision-language model (**System 2**) understands the scene and the instruction, and the Diffusion Transformer (**System 1**) denoises action tokens into **motor actions**.

<details>
<summary><b>Show the runtime flow between components</b></summary>

<br>

```mermaid
flowchart TB
    U(["🗣️ User · voice command on iPad"])

    subgraph GW["🎙️ JJR_VOICE_GATEWAY — voice gateway"]
        direction LR
        STT["GPT Transcribe<br/>speech → text"] --> LLM["GPT 5.6 Luna<br/>target · position parsing"] --> V{"Command<br/>validation"}
    end

    subgraph DB["🖥️ JJR_INFERENCE_DASHBOARD — 127.0.0.1:8100"]
        direction LR
        OBS[["📷 Observation<br/>front · wrist cameras + joint state"]] --> P["🤖 GR00T N1.5 policy server<br/>127.0.0.1:5555"] -->|"joint targets (30 Hz target)"| ARM["🦾 SO-101 follower arm"]
    end

    U -->|HTTPS| STT
    OBS -. front camera image .-> LLM
    V -->|"ambiguous · unsupported"| X(["⛔ Blocked · asks the user to repeat"])
    V ==>|"one confirmed object"| DB
```

</details>

<br>

## 🔄 How It Works

<table>
  <tr><th>#</th><th nowrap>Step</th><th>Description</th></tr>
  <tr><td align="center"><b>1</b></td><td nowrap>🎙️ <b>Voice input</b></td><td>The user speaks a command on an iPad.</td></tr>
  <tr><td align="center"><b>2</b></td><td nowrap>🧩 <b>Interpretation</b></td><td>GPT Transcribe converts speech to text, and GPT 5.6 Luna analyzes the sentence and the camera image to identify the target and its location.</td></tr>
  <tr><td align="center"><b>3</b></td><td nowrap>🛡️ <b>Validation</b></td><td>The command is checked against the predefined targets and task scope; ambiguous or unsupported commands are blocked.</td></tr>
  <tr><td align="center"><b>4</b></td><td nowrap>🦾 <b>Robot motion</b></td><td>GR00T N1.5 infers actions from the camera images and the robot's joint state, and controls the SO-101 robot arm.</td></tr>
  <tr><td align="center"><b>5</b></td><td nowrap>📊 <b>Monitoring</b></td><td>The dashboard shows the camera feeds, model and robot status, and action logs.</td></tr>
</table>

In our experiments, the robot moved a specified object — a **grape 🍇, watermelon 🍉 or bungeoppang (fish-shaped bun) 🐟 plush toy** — into a basket, then returned to its starting pose.

<details>
<summary><b>What it understands (command examples)</b></summary>

<br>

| Spoken command | Interpretation |
| :--- | :--- |
| "붕어빵 그릇에 옮겨줘" <sub>(Move the fish to the bowl)</sub> | 🐟 Fish → bowl |
| "포도" <sub>(Grape)</sub> | 🍇 Grape → bowl (the bowl is the default destination) |
| "Move the watermelon" | 🍉 Watermelon → bowl |
| "왼쪽 거 옮겨줘" <sub>(Move the one on the left)</sub> | Reads the left-to-right order of the three objects in the front camera, then moves the left one → bowl |
| "포도랑 수박 옮겨줘" <sub>(Move the grape and the watermelon)</sub> | ⛔ Blocked — only one object at a time |
| "붕어빵을 왼쪽으로 옮겨줘" <sub>(Move the fish to the left)</sub> | ⛔ Blocked — destinations other than the bowl are not supported |

<sub>These rules summarize the command parsing and validation logic in <code>JJR_VOICE_GATEWAY/voice_core.py</code>.</sub>

</details>

<br>

## ✨ Key Features

<table>
  <tr>
    <td width="50%" valign="top">
      <h4>🗣️ Voice- and vision-based command understanding</h4>
      Transcribes Korean or English speech, then analyzes the sentence together with the front camera image to decide the target.
    </td>
    <td width="50%" valign="top">
      <h4>📍 Targeting by relative position</h4>
      Users can pick a target just by its position, e.g. "the one on the left" or "the one in the middle".
    </td>
  </tr>
  <tr>
    <td valign="top">
      <h4>🦾 Validation, then pick · move · place</h4>
      Only validated commands are executed as pick, move and place motions on the SO-101 robot arm.
    </td>
    <td valign="top">
      <h4>🎥 Data collection and policy training</h4>
      Collects demonstrations with front and wrist cameras, labels them as success, failure or retry, and fine-tunes GR00T N1.5 on that data.
    </td>
  </tr>
  <tr>
    <td valign="top">
      <h4>📊 Live monitoring</h4>
      Shows the robot state and both camera feeds on one screen, and records run videos and action logs.
    </td>
    <td valign="top">
      <h4>🛑 Safety controls</h4>
      Provides stop, return-to-start-pose and emergency stop functions.
    </td>
  </tr>
</table>

<details>
<summary><b>🛡️ Safety limits in detail</b></summary>

<br>

- All predicted joint values are clamped to the **joint ranges of the training data**, read from the running checkpoint's metadata.
- The change between consecutive joint commands is limited to **at most 5° per control step**.
- If the starting pose is outside the starting range of the training data, the dashboard and logs show a warning.
- **Stop and return**: stops the policy, returns to the starting pose of the current run, then releases torque.
- **Emergency stop**: cancels all further motion, including the return, and releases torque at the next control point.
- Shutting down the dashboard stops any running inference as an emergency stop and releases the robot connection and torque.

> ⚠️ **Caution** — An emergency stop can take up to 8 seconds while the model is responding. In a real hazard, also use a **physical power cutoff**.

<sub>See <a href="JJR_INFERENCE_DASHBOARD/README.md">JJR_INFERENCE_DASHBOARD/README.md</a> (in Korean) for details.</sub>

</details>

<br>

## 📈 Results

<p align="center">
  <img src="assets/success-rates.png" alt="Success rates of first grasp, retry and full task for the grape, watermelon and bungeoppang" width="820">
</p>

<p align="center"><sub>Chart legend: 첫 집기 = first grasp · 재시도 = retry · 전체 과정 = full task · 포도 = grape · 수박 = watermelon · 붕어빵 = bungeoppang</sub></p>

We evaluated the grape, watermelon and bungeoppang plush toys **60 times each, 180 trials in total**. A **full-task success** means the run completed everything from speech recognition to moving the object and returning to the starting pose, including runs that succeeded after a retry.

<table>
<tr>
<td valign="top" width="55%">

| Object | First grasp | Retry | Full task |
| :--- | :---: | :---: | :---: |
| 🍇 Grape | 96.7% | 66.7% | **96.67%** |
| 🍉 Watermelon | 96.7% | 60.0% | **96.67%** |
| 🐟 Bungeoppang | 96.7% | 50.0% | **98.33%** |
| **Overall** | | **61.54%** | **97.22%** <sub>(175/180)</sub> |

</td>
<td valign="top" width="45%">

| Voice input → motion start | Avg. latency |
| :--- | :---: |
| 🇰🇷 Korean | 7.82 s |
| 🇺🇸 English | 8.50 s |
| **Overall** | **8.16 s** |

</td>
</tr>
</table>

> [!IMPORTANT]
> These results were measured in a **limited experimental setting**.

<br>

## 📁 Project Structure

```text
VoRA/
├── CAMERA/                    # camera check and streaming
├── JJR_DASHBOARD/             # robot teleoperation and data collection dashboard
├── JJR_INFERENCE_DASHBOARD/   # robot inference dashboard
├── JJR_VOICE_GATEWAY/         # voice input and command processing
├── gr00t_so101/
│   ├── runtime/               # policy model runtime
│   ├── scripts/               # dataset preparation, validation and training scripts
│   └── configs/               # example training, inference and hardware configs
└── assets/                    # architecture figure, demo video, result chart
```

| Component | Role | Default address |
| :--- | :--- | :--- |
| [`JJR_VOICE_GATEWAY`](JJR_VOICE_GATEWAY) | iPad voice input → STT → command parsing and validation → calls the inference dashboard | LAN HTTPS |
| [`JJR_INFERENCE_DASHBOARD`](JJR_INFERENCE_DASHBOARD) | GR00T model server management, real-robot inference, camera and joint monitoring, recording | `http://127.0.0.1:8100` |
| [`JJR_DASHBOARD`](JJR_DASHBOARD) | Teleoperated data collection, success / failure / retry labeling | `http://127.0.0.1:8000` |
| [`gr00t_so101`](gr00t_so101) | Dataset conversion and validation, GR00T N1.5 fine-tuning, policy client | — |

<details>
<summary><b>🔧 Hardware and training settings</b></summary>

<br>

**Hardware** <sub>(from <code>gr00t_so101/configs/hardware.yaml</code>)</sub>

| Item | Setup |
| :--- | :--- |
| Robot | SO-101 follower arm + leader arm (teleoperation) |
| Front camera | Logitech C525 (fixed) → `video.front` |
| Wrist camera | HP Webcam 4310 (arm-mounted) → `video.wrist` |

**Policy training** <sub>(from <code>gr00t_so101/scripts/train_named_objects_432_30k.sh</code>; the inference dashboard's default checkpoint)</sub>

| Item | Value |
| :--- | :--- |
| Base model | `nvidia/GR00T-N1.5-3B` |
| Dataset | 3 object instructions, 432 episodes · 126,696 frames |
| Training steps | 30,000 |
| Batch | 8 × gradient accumulation 4 = effective batch 32 |
| Learning rate | 1e-4, warmup 0.05 |
| Trained modules | projector + diffusion model (LLM and vision encoder frozen) |

**Inference** <sub>(<code>JJR_INFERENCE_DASHBOARD</code> defaults)</sub>

| Item | Value |
| :--- | :--- |
| Control target | 30 Hz <sub>(actual average Hz depends on model response and device processing time)</sub> |
| Action horizon | 8 |
| Run duration | 20 s |
| Prefetching · temporal ensembling | on by default |

</details>

<br>

## 🚀 Getting Started

> [!CAUTION]
> The `/path/to/...` and `YOUR_...` values in the code and configs are **placeholders**. Set the Python environments and the project, dataset and checkpoint paths for your own setup.
> Calibrate each robot device, then set the generated **calibration file paths** and the **leader and follower arm device IDs**.

**Not included in this repository** — training datasets · model checkpoints · device calibration files · HTTPS certificates

**1. Run the inference dashboard only**

```bash
cd JJR_INFERENCE_DASHBOARD
./start.sh
# open http://127.0.0.1:8100 in a browser
```

**2. Run the voice gateway together with the inference dashboard**

The voice gateway uses the `OPENAI_API_KEY` environment variable. Set the API key in your runtime environment, never in the code. `ffmpeg` is required.

```bash
export OPENAI_API_KEY=...        # set in your runtime environment
export VOICE_ACCESS_CODE=...     # access password, at least 12 characters
export VOICE_HOST=<LAN IP>

cd JJR_VOICE_GATEWAY
./make_cert.sh <LAN IP>          # create the HTTPS certificate
./start_all.sh
```

**3. Data collection dashboard**

```bash
cd JJR_DASHBOARD
python server.py
# open http://127.0.0.1:8000  (Num 1 start recording · Num 2 stop · Num 3 label)
```

Check each component's scripts and settings against your environment before running them. Shutdown steps and detailed options are in the [inference dashboard guide](JJR_INFERENCE_DASHBOARD/README.md) and the [data collection dashboard guide](JJR_DASHBOARD/README.md) (both in Korean).

<br>

## 🔗 External Dependencies

We fine-tuned a model based on NVIDIA **GR00T N1.5** on SO-101 robot manipulation data and used it for policy inference. Training and inference use the NVIDIA Isaac-GR00T code.

| Item | Details |
| :--- | :--- |
| Repository | [NVIDIA/Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T) |
| Commit used | [`4af2b622892f7dcb5aae5a3fb70bcb02dc217b96`](https://github.com/NVIDIA/Isaac-GR00T/tree/4af2b622892f7dcb5aae5a3fb70bcb02dc217b96) |
| Code license | [Apache License 2.0](https://github.com/NVIDIA/Isaac-GR00T/blob/4af2b622892f7dcb5aae5a3fb70bcb02dc217b96/LICENSE) |
| Model license | [GR00T N1.5 model license](https://huggingface.co/nvidia/GR00T-N1.5-3B/blob/main/LICENSE) |

The base model weights and datasets may be subject to separate terms of use. Please check the model license above.

<br>

## 🔭 Future Work

- [ ] Research on **zero-shot recognition and manipulation** of new objects beyond the predefined set
- [ ] **More robust operation** across environments and **lower motion latency**
- [ ] Receiving voice commands with a **wake word**

<br>

## 👥 Team

<div align="center">

<table>
  <tr>
    <td align="center" width="150"><br><b>김재현</b><br><br></td>
    <td align="center" width="150"><br><b>김종혁</b><br><br></td>
    <td align="center" width="150"><br><b>류원하</b><br><br></td>
    <td align="center" width="150"><br><b>성수한</b><br><br></td>
  </tr>
</table>

<sub>College of IT, Kangwon National University · 2026 Capstone Project</sub>

</div>

<br>

## 📚 References

1. 국가데이터처 [Ministry of Data and Statistics]. (2026). [2026 고령자 통계](https://mods.go.kr/board.es?act=view&bid=10820&list_no=447294&mid=a10301010000) [2026 Statistics on the Aged] (in Korean).
2. 보건복지부 [Ministry of Health and Welfare]. (2024). [2023년 장애인 실태조사 결과 발표](https://nrc.go.kr/education/board/boardView.do?bn=newsView&board_id=NRC_NOTICE_BOARD&fno=39&menu_cd=03_01&no=22598&pageIndex=1) [Results of the 2023 National Survey on Persons with Disabilities] (in Korean).
3. Hutmacher, N., et al. (2025). Identification of needs for an assistive robotic arm in individuals with tetraplegia: a mixed-methods approach. *Journal of NeuroEngineering and Rehabilitation*, 22, 113. [DOI: 10.1186/s12984-025-01642-8](https://doi.org/10.1186/s12984-025-01642-8).

<br>

<div align="center">

<a href="https://www.kangwon.ac.kr">
  <img src="https://upload.wikimedia.org/wikipedia/commons/3/37/Logo_of_kangwon_national_university.svg" alt="Kangwon National University (KNU) logo" height="32">
</a>

<sub>🏆 2026 College of IT Capstone Encouragement Award · <b>VoRA</b> — Voice-Operated Robotic Assistant</sub>

</div>
