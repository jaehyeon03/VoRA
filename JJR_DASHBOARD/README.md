# JJR Dataset Studio

SO-101과 GR00T N1.5용 LeRobot 데이터를 수집하고 분류하는 로컬 대시보드입니다. 텔레옵 연결을 유지하면서 녹화 버퍼만 독립적으로 제어합니다.

## 폴더 구조

```text
JJR_DASHBOARD/
├── server.py              # 파일·카메라·녹화 API 서버
├── persistent_session.py  # 지속 텔레옵과 녹화 버퍼 관리
├── static/
│   ├── index.html         # 3열 대시보드 화면
│   ├── styles.css         # 대시보드 디자인
│   └── app.js             # UI와 단축키 동작
└── README.md              # 실행 및 구조 안내

/path/to/datasets/
├── pick_named_objects_to_bowl/
│   ├── success/           # 성공 에피소드
│   ├── failure/           # 실패 에피소드
│   └── retry/             # 실패 후 복구한 에피소드
├── .staging/              # 저장 분류 전 임시 에피소드
├── .trash/                # 삭제 및 폐기 데이터
└── .dashboard-state.json  # 목표량과 누적 횟수
```

## 세 물체 지시 수집

새 원본은 `/path/to/datasets/pick_named_objects_to_bowl`에 저장하며 기존 `pick_to_bowl` 데이터는 수정하지 않습니다.

대시보드의 목표 물체 선택은 다음 세 문장으로 고정됩니다.

- `green_grape`: `Pick up the green grape and place it in the bowl.`
- `red_green_watermelon`: `Pick up the red and green watermelon and place it in the bowl.`
- `brown_fish`: `Pick up the brown fish and place it in the bowl.`

매 episode에 세 물체를 모두 카메라 시야에 놓습니다. 화면에서 실제 목표 물체와 그 물체의 현재 위치(왼쪽·가운데·오른쪽)를 선택한 다음 녹화를 시작합니다. 녹화 시작 시 데이터셋 이름, task, 물체, 위치가 고정되므로 녹화·분류 대기 중에는 선택을 바꿀 수 없습니다.

성공 데이터 목표는 물체별 50개, 총 150개입니다. 위치 편향을 막기 위한 권장 성공 분배는 다음과 같습니다.

| 목표 물체 | 왼쪽 | 가운데 | 오른쪽 | 합계 |
|---|---:|---:|---:|---:|
| Green grape | 17 | 17 | 16 | 50 |
| Red and green watermelon | 16 | 17 | 17 | 50 |
| Brown fish | 17 | 16 | 17 | 50 |

episode 순서는 물체별 묶음으로 촬영하지 말고 섞습니다. 목표가 아닌 두 물체의 위치도 계속 바꿔서 물체 종류와 고정 위치가 연결되지 않게 합니다. 성공 episode에는 선택 물체만 집어 그릇에 놓고, release 후 동일한 중립 자세로 돌아오는 전체 동작을 포함합니다. 잘못 집거나 중간에 멈춘 동작은 성공으로 저장하지 않습니다.

## 실행

```bash
conda activate JJR1.5
cd /path/to/VORA/JJR_DASHBOARD
python server.py
```

`JJR1.5`는 학습 환경을 그대로 유지합니다. `python server.py`를 실행하면
대시보드가 LeRobot 0.6.x와 호환되는 `JJR` 하드웨어 런타임으로 자동 전환합니다.
따라서 `JJR1.5`에 LeRobot을 별도로 설치할 필요가 없습니다.

이 컴퓨터의 브라우저에서 `http://127.0.0.1:8000`으로 접속합니다.

서버는 보안을 위해 외부 장치에서 접근할 수 없는 로컬 주소에만 연결됩니다.

## 단축키

- `Num 1`: 녹화 시작
- `Num 2`: 녹화 중지
- `Num 3`: 성공·실패·재시도 분류 창 열기

오른쪽 최근 데이터의 `삭제` 버튼은 에피소드 전체를 `.trash`로 이동하고 해당 분류 횟수를 1 감소시킵니다.

왼쪽 탐색기의 `▸`와 `▾`를 누르면 폴더 하위 목록을 접거나 펼칠 수 있습니다.

<!-- 장비 의존 로직은 Python 서버에 두고 화면 파일을 분리해 유지보수 범위를 명확히 했다. -->
