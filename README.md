<div align="center">

<a href="README.md"><img src="https://img.shields.io/badge/%F0%9F%87%B0%F0%9F%87%B7_%ED%95%9C%EA%B5%AD%EC%96%B4-285BA9?style=for-the-badge" alt="한국어"></a>
<a href="README.en.md"><img src="https://img.shields.io/badge/%F0%9F%87%BA%F0%9F%87%B8_English-lightgrey?style=for-the-badge" alt="English"></a>

<br><br>

<a href="https://www.kangwon.ac.kr">
  <img src="https://upload.wikimedia.org/wikipedia/commons/3/37/Logo_of_kangwon_national_university.svg" alt="강원대학교 KNU 로고" height="64">
</a>

<sub><b>KANGWON NATIONAL UNIVERSITY</b> · 강원대학교 IT대학</sub>

<br>

# VoRA

### Voice-Operated Robotic Assistant

**말로 부탁하면, 로봇팔이 집어서 옮겨 줍니다.**<br>
음성 명령과 카메라 영상을 이해해 물체를 집어 옮기는 일상생활 보조 로봇팔 시스템

<br>

<img src="https://img.shields.io/badge/%F0%9F%8F%86_2026%ED%95%99%EB%85%84%EB%8F%84_IT%EB%8C%80%ED%95%99_%EC%A1%B8%EC%97%85%EC%9E%91%ED%92%88-%EC%9E%A5%EB%A0%A4%EC%83%81-F26E20?style=for-the-badge" alt="2026학년도 IT대학 졸업작품 장려상">
<img src="https://img.shields.io/badge/Kangwon_National_University-%EA%B0%95%EC%9B%90%EB%8C%80%ED%95%99%EA%B5%90-285BA9?style=for-the-badge" alt="강원대학교">

<img src="https://img.shields.io/badge/NVIDIA-GR00T_N1.5-76B900?style=for-the-badge&logo=nvidia&logoColor=white" alt="NVIDIA GR00T N1.5">
<img src="https://img.shields.io/badge/Robot-SO--101_%C2%B7_LeRobot-FFB000?style=for-the-badge&logo=huggingface&logoColor=black" alt="SO-101 LeRobot">
<img src="https://img.shields.io/badge/Voice-GPT_Transcribe_%C2%B7_GPT_5.6_Luna-412991?style=for-the-badge&logo=openai&logoColor=white" alt="GPT Transcribe, GPT 5.6 Luna">
<img src="https://img.shields.io/badge/Python-3.10-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.10">
<img src="https://img.shields.io/badge/PyTorch-2.7-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch 2.7">

<br><br>

<img src="assets/vora-demo.gif" alt="로봇팔이 포도 인형을 바구니로 옮기는 시연" width="720">

<sub>▶ <a href="assets/vora-demo.mp4">원본 화질 시연 영상 보기 (무음)</a></sub>

<br><br>

<table>
  <tr>
    <td align="center" width="25%"><h2>97.22%</h2><b>전체 과정 성공률</b><br><sub>175 / 180회</sub></td>
    <td align="center" width="25%"><h2>180회</h2><b>실물 평가</b><br><sub>물체 3종 × 60회</sub></td>
    <td align="center" width="25%"><h2>8.16초</h2><b>평균 응답 지연</b><br><sub>음성 입력 → 동작 시작</sub></td>
    <td align="center" width="25%"><h2>한 · 영</h2><b>음성 명령</b><br><sub>한국어 · 영어 모두 지원</sub></td>
  </tr>
</table>

[작품 배경](#-작품-배경) · [시스템 아키텍처](#-시스템-아키텍처) · [작동 과정](#-작동-과정) · [주요 기능](#-주요-기능) · [실험 결과](#-실험-결과) · [프로젝트 구성](#-프로젝트-구성) · [실행 방법](#-실행-방법) · [팀](#-팀)

</div>

<br>

## 🎯 작품 배경

고령화와 신체적 제약이 있는 인구의 증가로 일상생활을 돕는 기술의 필요성이 커지고 있습니다.

<table>
  <tr>
    <td align="center" width="25%"><h3>21.6%</h3><sub>전체 인구 중<br><b>65세 이상</b> 비율 <sup>[1]</sup></sub></td>
    <td align="center" width="25%"><h3>35.3%</h3><sub><b>일상생활 수행에 지원이 필요한</b><br>장애인 비율 <sup>[2]</sup></sub></td>
    <td align="center" width="25%"><h3>48%</h3><sub><b>보조 로봇팔로 물체 조작</b>을<br>원한 사지마비 당사자 <sup>[3]</sup></sub></td>
    <td align="center" width="25%"><h3>57.6%</h3><sub>로봇팔 제어 방식으로<br><b>음성 명령</b>을 선호 <sup>[3]</sup></sub></td>
  </tr>
</table>

국가데이터처의 2026년 고령자 통계에 따르면 65세 이상 인구는 전체 인구의 21.6%를 차지합니다. 또한 2023년 장애인 실태조사에서는 장애인의 35.3%가 일상생활 수행에 지원이 필요한 것으로 나타났습니다. [1, 2]
2025년 사지마비 당사자를 대상으로 한 연구에서는 설문 참여자의 48%가 보조 로봇팔을 활용한 물체 조작을 원했고, 로봇팔 제어 방식에 관한 문항 응답자의 57.6%가 음성 명령을 선호했습니다. [3]

> [!NOTE]
> **VoRA의 목표** — 음성 인식과 AI 기반 자연어 명령 해석을 로봇팔 제어와 연결해, 사용자가 **음성만으로 물체 이동을 지시**할 수 있는 시스템을 구현합니다. 사용자의 음성과 카메라 영상을 분석해 작업 대상과 위치를 파악하고 이를 실제 로봇 동작으로 연결합니다.

<br>

## 🧠 시스템 아키텍처

<p align="center">
  <img src="assets/vora-architecture.png" alt="VoRA 음성 명령, 시각 정보, 로봇 상태와 GR00T 정책을 연결한 시스템 아키텍처" width="900">
</p>

음성은 STT를 거쳐 **언어 지시문**이 되고, 카메라 영상(**Image Observation**)·로봇 관절 상태(**Robot State**)와 함께 GR00T 정책에 입력됩니다.
비전-언어 모델(**System 2**)이 장면과 지시를 이해하고, Diffusion Transformer(**System 1**)가 노이즈를 걷어내며 **모터 액션**을 생성합니다.

<details>
<summary><b>구성 요소 간 실행 흐름 보기</b></summary>

<br>

```mermaid
flowchart TB
    U(["🗣️ 사용자 · iPad 음성 명령"])

    subgraph GW["🎙️ JJR_VOICE_GATEWAY — 음성 게이트웨이"]
        direction LR
        STT["GPT Transcribe<br/>음성 → 텍스트"] --> LLM["GPT 5.6 Luna<br/>대상 · 위치 해석"] --> V{"명령 검증"}
    end

    subgraph DB["🖥️ JJR_INFERENCE_DASHBOARD — 127.0.0.1:8100"]
        direction LR
        OBS[["📷 관측<br/>전면 · 손목 카메라 + 관절 상태"]] --> P["🤖 GR00T N1.5 정책 서버<br/>127.0.0.1:5555"] -->|"관절 목표 (목표 30 Hz)"| ARM["🦾 SO-101 팔로워암"]
    end

    U -->|HTTPS| STT
    OBS -. 전면 카메라 이미지 .-> LLM
    V -->|"모호 · 미지원 명령"| X(["⛔ 실행 차단 · 다시 말해 달라고 안내"])
    V ==>|"확정된 물체 1개"| DB
```

</details>

<br>

## 🔄 작동 과정

<table>
  <tr><th>#</th><th nowrap>단계</th><th>설명</th></tr>
  <tr><td align="center"><b>1</b></td><td nowrap>🎙️ <b>음성 입력</b></td><td>사용자가 iPad에서 음성 명령을 전달합니다.</td></tr>
  <tr><td align="center"><b>2</b></td><td nowrap>🧩 <b>명령 해석</b></td><td>GPT Transcribe가 음성을 텍스트로 변환하고, GPT 5.6 Luna가 문장과 카메라 영상을 분석해 대상과 위치를 파악합니다.</td></tr>
  <tr><td align="center"><b>3</b></td><td nowrap>🛡️ <b>명령 검증</b></td><td>사전에 정의된 대상과 작업 범위를 확인하고, 모호하거나 지원하지 않는 명령의 실행을 차단합니다.</td></tr>
  <tr><td align="center"><b>4</b></td><td nowrap>🦾 <b>로봇 동작</b></td><td>GR00T N1.5가 카메라 영상과 로봇 관절 상태를 바탕으로 동작을 추론하고 SO-101 로봇팔을 제어합니다.</td></tr>
  <tr><td align="center"><b>5</b></td><td nowrap>📊 <b>모니터링</b></td><td>대시보드에서 카메라 영상, 모델과 로봇 상태, 동작 기록을 확인합니다.</td></tr>
</table>

실험에서는 **포도 🍇 · 수박 🍉 · 붕어빵 🐟 인형** 중 지정된 물체를 바구니로 옮기고, 로봇팔이 시작 자세로 복귀하는 작업을 수행했습니다.

<details>
<summary><b>이런 말을 알아듣습니다 (명령 예시)</b></summary>

<br>

| 말한 문장 | 해석 결과 |
| :--- | :--- |
| "붕어빵 그릇에 옮겨줘" | 🐟 붕어빵 → 그릇 |
| "포도" | 🍇 포도 → 그릇 (목적지를 말하지 않으면 그릇으로 처리) |
| "Move the watermelon" | 🍉 수박 → 그릇 |
| "왼쪽 거 옮겨줘" | 전면 카메라에서 세 물체의 좌→우 순서를 확인한 뒤, 왼쪽 물체 → 그릇 |
| "포도랑 수박 옮겨줘" | ⛔ 차단 — 한 번에 한 물체만 지원 |
| "붕어빵을 왼쪽으로 옮겨줘" | ⛔ 차단 — 그릇이 아닌 목적지는 지원하지 않음 |

<sub>위 규칙은 <code>JJR_VOICE_GATEWAY/voice_core.py</code>의 명령 해석·검증 로직을 정리한 것입니다.</sub>

</details>

<br>

## ✨ 주요 기능

<table>
  <tr>
    <td width="50%" valign="top">
      <h4>🗣️ 음성 · 영상 기반 명령 해석</h4>
      한국어·영어 음성을 텍스트로 바꾸고, 문장과 전면 카메라 영상을 함께 분석해 작업 대상을 정합니다.
    </td>
    <td width="50%" valign="top">
      <h4>📍 상대적 위치로 대상 지정</h4>
      "왼쪽 거", "가운데 있는 것"처럼 위치 표현만으로도 작업 대상을 지정할 수 있습니다.
    </td>
  </tr>
  <tr>
    <td valign="top">
      <h4>🦾 명령 검증과 집기·이동·놓기</h4>
      검증을 통과한 명령만 SO-101 로봇팔의 물체 집기·이동·놓기 동작으로 실행합니다.
    </td>
    <td valign="top">
      <h4>🎥 데이터 수집과 정책 모델 학습</h4>
      전면·손목 카메라로 시연 데이터를 수집해 성공·실패·재시도로 분류하고, 이 데이터로 GR00T N1.5를 파인튜닝합니다.
    </td>
  </tr>
  <tr>
    <td valign="top">
      <h4>📊 실시간 모니터링</h4>
      로봇 상태와 두 카메라 영상을 한 화면에서 확인하고, 실행 영상과 동작 로그를 기록합니다.
    </td>
    <td valign="top">
      <h4>🛑 안전 제어</h4>
      작업 중지, 시작 자세 복귀, 비상 정지 기능을 제공합니다.
    </td>
  </tr>
</table>

<details>
<summary><b>🛡️ 안전 제한 자세히 보기</b></summary>

<br>

- 모든 예측 관절값은 실행 중인 체크포인트 metadata의 **학습 데이터 관절 범위**로 제한됩니다.
- 연속 관절 명령의 변화량은 한 제어 단계에 **최대 5°** 로 제한됩니다.
- 평가 시작 자세가 학습 데이터의 시작 범위를 벗어나면 대시보드와 로그에 경고합니다.
- **중지 후 원위치**: 정책 실행을 멈추고 이번 평가의 시작 자세로 복귀한 뒤 토크를 해제합니다.
- **비상 정지**: 복귀를 포함한 이후 동작을 취소하고 다음 제어 지점에서 토크를 해제합니다.
- 대시보드를 종료하면 진행 중인 추론을 비상 정지 방식으로 중단하고 로봇 연결과 토크를 해제합니다.

> ⚠️ **주의** — 비상 정지는 모델 응답 중이면 최대 8초가 걸릴 수 있습니다. 실제 위험 상황에서는 **전원 차단 수단**도 함께 사용하세요.

<sub>자세한 내용은 <a href="JJR_INFERENCE_DASHBOARD/README.md">JJR_INFERENCE_DASHBOARD/README.md</a>를 참고하세요.</sub>

</details>

<br>

## 📈 실험 결과

<p align="center">
  <img src="assets/success-rates.png" alt="포도, 수박, 붕어빵의 첫 집기, 재시도와 전체 과정 성공률 그래프" width="820">
</p>

포도, 수박, 붕어빵 인형을 **각각 60회씩, 총 180회** 평가했습니다. **전체 과정 성공**은 음성 인식부터 물체 이동과 시작 자세 복귀까지 완료한 경우이며, 재시도 후 완료한 경우를 포함합니다.

<table>
<tr>
<td valign="top" width="55%">

| 물체 | 첫 집기 | 재시도 | 전체 과정 |
| :--- | :---: | :---: | :---: |
| 🍇 포도 | 96.7% | 66.7% | **96.67%** |
| 🍉 수박 | 96.7% | 60.0% | **96.67%** |
| 🐟 붕어빵 | 96.7% | 50.0% | **98.33%** |
| **전체** | | **61.54%** | **97.22%** <sub>(175/180)</sub> |

</td>
<td valign="top" width="45%">

| 음성 입력 → 동작 시작 | 평균 지연 |
| :--- | :---: |
| 🇰🇷 한국어 | 7.82초 |
| 🇺🇸 영어 | 8.50초 |
| **전체** | **8.16초** |

</td>
</tr>
</table>

> [!IMPORTANT]
> 이 결과는 **제한된 실험 환경**에서 측정한 값입니다.

<br>

## 📁 프로젝트 구성

```text
VoRA/
├── CAMERA/                    # 카메라 확인 및 스트리밍
├── JJR_DASHBOARD/             # 로봇 조작 및 데이터 수집 대시보드
├── JJR_INFERENCE_DASHBOARD/   # 로봇 추론 대시보드
├── JJR_VOICE_GATEWAY/         # 음성 입력과 명령 처리
├── gr00t_so101/
│   ├── runtime/               # 정책 모델 실행 코드
│   ├── scripts/               # 데이터 준비·검증 및 학습 스크립트
│   └── configs/               # 학습·추론·하드웨어 설정 예시
└── assets/                    # 아키텍처 그림, 시연 영상, 결과 그래프
```

| 구성 요소 | 역할 | 기본 주소 |
| :--- | :--- | :--- |
| [`JJR_VOICE_GATEWAY`](JJR_VOICE_GATEWAY) | iPad 음성 입력 → STT → 명령 해석·검증 → 추론 대시보드 호출 | LAN HTTPS |
| [`JJR_INFERENCE_DASHBOARD`](JJR_INFERENCE_DASHBOARD) | GR00T 모델 서버 관리, 실제 추론, 카메라·관절 모니터링, 녹화 | `http://127.0.0.1:8100` |
| [`JJR_DASHBOARD`](JJR_DASHBOARD) | 텔레옵 데이터 수집, 성공·실패·재시도 분류 | `http://127.0.0.1:8000` |
| [`gr00t_so101`](gr00t_so101) | 데이터셋 변환·검증, GR00T N1.5 파인튜닝, 정책 클라이언트 | — |

<details>
<summary><b>🔧 하드웨어 · 학습 설정 보기</b></summary>

<br>

**하드웨어** <sub>(<code>gr00t_so101/configs/hardware.yaml</code> 기준)</sub>

| 항목 | 구성 |
| :--- | :--- |
| 로봇 | SO-101 팔로워암 + 리더암(텔레옵) |
| 전면 카메라 | Logitech C525 (고정) → `video.front` |
| 손목 카메라 | HP Webcam 4310 (팔 장착) → `video.wrist` |

**정책 모델 학습** <sub>(<code>gr00t_so101/scripts/train_named_objects_432_30k.sh</code> 기준, 추론 대시보드 기본 체크포인트)</sub>

| 항목 | 값 |
| :--- | :--- |
| 기반 모델 | `nvidia/GR00T-N1.5-3B` |
| 데이터셋 | 물체 3종 지시문, 432 에피소드 · 126,696 프레임 |
| 학습 스텝 | 30,000 |
| 배치 | 8 × gradient accumulation 4 = 유효 배치 32 |
| 학습률 | 1e-4, warmup 0.05 |
| 학습 대상 | projector + diffusion model (LLM·비전 인코더 고정) |

**추론** <sub>(<code>JJR_INFERENCE_DASHBOARD</code> 기본값)</sub>

| 항목 | 값 |
| :--- | :--- |
| 제어 목표 | 30 Hz <sub>(실제 평균 Hz는 모델 응답과 장치 처리 시간에 따라 달라짐)</sub> |
| Action horizon | 8 |
| 1회 실행 시간 | 20초 |
| 선계산 · 예측 평균 | 기본 사용 |

</details>

<br>

## 🚀 실행 방법

> [!CAUTION]
> 코드와 설정에 있는 `/path/to/...`와 `YOUR_...` 값은 **예시**입니다. Python 환경, 프로젝트·데이터셋·체크포인트 경로를 사용하는 환경에 맞게 바꾸세요.
> 로봇은 장치별로 보정하고, 생성된 **보정 파일 경로**와 **리더암·팔로워암 장치 ID**를 지정해야 합니다.

**저장소에 포함하지 않는 것** — 학습 데이터셋 · 모델 체크포인트 · 장치 보정 파일 · HTTPS 인증서

**1. 추론 대시보드만 실행**

```bash
cd JJR_INFERENCE_DASHBOARD
./start.sh
# 브라우저에서 http://127.0.0.1:8100
```

**2. 음성 게이트웨이 + 추론 대시보드 함께 실행**

음성 게이트웨이는 `OPENAI_API_KEY` 환경변수를 사용합니다. API 키는 코드에 넣지 말고 실행 환경에서 설정하세요. `ffmpeg`가 필요합니다.

```bash
export OPENAI_API_KEY=...        # 실행 환경에서 설정
export VOICE_ACCESS_CODE=...     # 12자 이상 접속 비밀번호
export VOICE_HOST=<LAN IP>

cd JJR_VOICE_GATEWAY
./make_cert.sh <LAN IP>          # HTTPS 인증서 생성
./start_all.sh
```

**3. 데이터 수집 대시보드**

```bash
cd JJR_DASHBOARD
python server.py
# 브라우저에서 http://127.0.0.1:8000  (Num 1 녹화 시작 · Num 2 중지 · Num 3 분류)
```

구성 요소별 실행 스크립트와 설정을 사용하는 환경에 맞게 확인한 뒤 실행하세요. 종료 방법과 세부 옵션은 [추론 대시보드 안내](JJR_INFERENCE_DASHBOARD/README.md)와 [데이터 수집 대시보드 안내](JJR_DASHBOARD/README.md)에 있습니다.

<br>

## 🔗 외부 의존성

NVIDIA **GR00T N1.5** 기반 모델을 SO-101 로봇 조작 데이터로 파인튜닝해 정책 추론에 사용했습니다. 학습과 추론에는 NVIDIA Isaac-GR00T 코드를 활용했습니다.

| 항목 | 내용 |
| :--- | :--- |
| 저장소 | [NVIDIA/Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T) |
| 사용한 커밋 | [`4af2b622892f7dcb5aae5a3fb70bcb02dc217b96`](https://github.com/NVIDIA/Isaac-GR00T/tree/4af2b622892f7dcb5aae5a3fb70bcb02dc217b96) |
| 코드 라이선스 | [Apache License 2.0](https://github.com/NVIDIA/Isaac-GR00T/blob/4af2b622892f7dcb5aae5a3fb70bcb02dc217b96/LICENSE) |
| 모델 라이선스 | [GR00T N1.5 모델 라이선스](https://huggingface.co/nvidia/GR00T-N1.5-3B/blob/main/LICENSE) |

기반 모델의 가중치와 데이터셋에는 별도의 사용 조건이 적용될 수 있습니다. 위 모델 라이선스를 확인하세요.

<br>

## 🔭 향후 계획

- [ ] 사전에 정의된 물체를 넘어 새로운 물체를 다루는 **제로샷 인식과 로봇 조작** 연구
- [ ] 다양한 환경에서의 **작업 안정성 향상**과 **동작 지연 시간 단축**
- [ ] **호출어**를 이용한 음성 명령 수신 기능

<br>

## 👥 팀

<div align="center">

<table>
  <tr>
    <td align="center" width="150"><br><b>김재현</b><br><br></td>
    <td align="center" width="150"><br><b>김종혁</b><br><br></td>
    <td align="center" width="150"><br><b>류원하</b><br><br></td>
    <td align="center" width="150"><br><b>성수한</b><br><br></td>
  </tr>
</table>

<sub>강원대학교 IT대학 · 2026학년도 졸업작품</sub>

</div>

<br>

## 📚 참고문헌

1. 국가데이터처. (2026). [2026 고령자 통계](https://mods.go.kr/board.es?act=view&bid=10820&list_no=447294&mid=a10301010000).
2. 보건복지부. (2024). [2023년 장애인 실태조사 결과 발표](https://nrc.go.kr/education/board/boardView.do?bn=newsView&board_id=NRC_NOTICE_BOARD&fno=39&menu_cd=03_01&no=22598&pageIndex=1).
3. Hutmacher, N., et al. (2025). Identification of needs for an assistive robotic arm in individuals with tetraplegia: a mixed-methods approach. *Journal of NeuroEngineering and Rehabilitation*, 22, 113. [DOI: 10.1186/s12984-025-01642-8](https://doi.org/10.1186/s12984-025-01642-8).

<br>

<div align="center">

<a href="https://www.kangwon.ac.kr">
  <img src="https://upload.wikimedia.org/wikipedia/commons/3/37/Logo_of_kangwon_national_university.svg" alt="강원대학교 KNU 로고" height="32">
</a>

<sub>🏆 2026학년도 IT대학 졸업작품 장려상 · <b>VoRA</b> — Voice-Operated Robotic Assistant</sub>

</div>
