# ALFWorld에서 Llama-3-8B 에이전트 평가

`Meta-Llama-3-8B-Instruct`를 텍스트 환경 ALFWorld에서 평가하는 실험 코드입니다. 프롬프트 정책은 zero-shot, few-shot, ReAct, Reflexion을 바탕으로 한 6종입니다. YAI 26-1 NLP 기초연구팀 활동 중 2026년 2월에 작성했습니다.

## 배경

ALFWorld는 "서랍에서 컵을 꺼내 씻은 뒤 선반에 놓아라" 같은 가정 내 과업을 텍스트 명령으로 수행하는 환경입니다. 작은 오픈 LLM이 프롬프트만으로 이런 과업을 얼마나 푸는지, ReAct 형식이나 Reflexion(실패 메모) 같은 프롬프트 기법이 도움이 되는지 확인하려고 만들었습니다.

## 방법

- 매 스텝 환경이 주는 `admissible_commands` 중 하나를 모델이 고릅니다. 모델이 쓴 문장은 admissible command에 맞춰 정규화합니다.
- `policies/`에 정책 6종이 있고 `--method`로 고릅니다.

| `--method` | 내용 |
|---|---|
| `zero_shot` | 예시 없이 프롬프트만 사용 |
| `few_shot` | 과업 유형별 예시 1개를 프롬프트에 포함, 행동만 출력 |
| `few_shot_react` | few-shot + Thought → Action 형식 |
| `few_shot_reflexion` | few_shot에 실패 메모(Reflexion) 추가 |
| `few_shot_react_reflexion` | few_shot_react에 실패 메모 추가 |
| `few_shot_react_scoring` | 후보 액션을 여러 개 뽑아 점수로 고름 (`--scoring-samples`) |

- 과업 유형 6가지(pick_and_place_simple, clean, heat, cool, two_obj, look_at_obj_in_light)마다 few-shot 예시를 따로 둡니다.
- 최근 trajectory는 `Visited / Holding / Opened` 요약으로 프롬프트에 넣습니다.
- Reflexion은 관찰에 "nothing happens", "can't" 같은 실패 신호가 있으면 직전 액션을 반복하지 말라는 메모를 프롬프트에 붙입니다.
- `env_runner.py`는 같은 액션을 반복하고 관찰이 바뀌지 않는 구간(로컬 루프)을 감지합니다. 이 구간에서 정책이 다른 액션을 고르면 `loops_broken`으로 셉니다. 최신 코드에 추가한 필드라 이전 결과 파일에는 없습니다.
- Llama-3는 Hugging Face 모델을 기본값인 4bit 양자화로 돌립니다. GPT-5는 OpenAI API로 같은 루프에 연결합니다(`oepnai/`).

## 결과

표는 `outputs/*.json` 기준입니다. 같은 조건에서 정책 6종을 비교한 표는 만들지 못했습니다. 실행마다 에피소드 수와 split이 달라 정책 간 우열은 이 표로 가릴 수 없습니다.

| 모델 | 설정 | split | 에피소드 | 최대 스텝 | 성공 | 평균 스텝 | 파일(타임스탬프) |
|---|---|---|---|---|---|---|---|
| Llama-3-8B | few_shot_react | eval_ood | 134 | 50 | 19건 (14.2%) | 45.4 | `..._few_shot_react_20260228_093923` |
| Llama-3-8B | few_shot_react | eval_ood | 10 | 50 | 2건 (20.0%) | 44.3 | `..._few_shot_react_20260228_122324` |
| Llama-3-8B | few_shot_react_reflexion | eval_id | 15 | 50 | 0건 | 50.0 | `..._few_shot_react_reflexion_20260228_113746` |
| Llama-3-8B | react + reflexion (초기 버전) | eval_id | 10 | 60 | 0건 | 59.8 | `..._react_reflexion_20260225_052714` |
| Llama-3-8B | 기본 프롬프트 (초기 버전) | eval_id | 20 | 50 | 0건 | 50.0 | `..._20260224_154444` |
| GPT-5 | react + reflexion | eval_id | 10 | 60 | 0건 | 40.0 | `..._gpt-5_react_reflexion_20260225_024030` |

- 가장 큰 실행은 few_shot_react의 eval_ood(valid_unseen) 134에피소드로, 19건(14.2%)이 성공했습니다.
- 나머지 실행은 에피소드 수가 10~20개로 표본이 작고 대부분 성공이 없었습니다.
- 에피소드 1개짜리 디버깅 실행인 `eval_ood_..._few_shot_react_20260228_06*` 파일 9개와 에피소드 2개짜리 스모크 테스트인 `..._Instruct_20260224_145316` 파일은 표에서 뺐습니다.
- 성공률이 낮은 원인(프롬프트, 4bit 양자화, 모델 크기 등)은 분리해서 확인하지 못했습니다.

`aggregate_results.py`는 `outputs/`에서 정책별 가장 최근 파일을 골라 마크다운 표를 만듭니다. 파일 수정 시각을 기준으로 고르므로 클론한 레포에서는 위 표와 다른 파일이 선택될 수 있습니다.

```bash
python aggregate_results.py --show-source
```

## 내 역할

실험 코드를 작성하고 실행했습니다.

- 정책 6종 구현 (`policies/`, `model_client.py`)
- Llama-3 4bit 실행 코드와 GPT-5 API 러너 (`run_alfworld_llama3_zeroshot.py`, `oepnai/`)
- 로컬 루프 감지, 결과 집계 스크립트 (`env_runner.py`, `aggregate_results.py`)

## 실행

8B 모델을 추론하므로 CUDA GPU를 권장합니다. Llama-3는 Hugging Face에서 접근 권한 승인이 필요합니다.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt

export ALFWORLD_DATA=/path/to/alfworld/data   # ALFWorld 공식 데이터
export HF_TOKEN=<본인 Hugging Face 토큰>

# 스모크 테스트
python run_alfworld_llama3_zeroshot.py --split eval_id --episodes 2 --max-steps 30

# few-shot ReAct, unseen split
python run_alfworld_llama3_zeroshot.py --split eval_ood --episodes 134 --max-steps 50 \
  --method few_shot_react

# GPT-5 (OPENAI_API_KEY 환경변수 필요, 기본 모델은 gpt-5-mini)
python oepnai/run_alfworld_gpt5_api.py --model-id gpt-5 --split eval_id --episodes 10 --max-steps 60
```

주요 인자: `--split`(`eval_id` = valid_seen, `eval_ood` = valid_unseen), `--episodes`, `--max-steps`, `--method`, `--model-id`, `--load-in-4bit / --no-load-in-4bit`, `--scoring-samples`, `--output-dir`. 결과 파일 `outputs/*.json`에는 성공률, 평균 점수, 평균 스텝, 에피소드별 기록이 저장됩니다.

## 구조

```
run_alfworld_llama3_zeroshot.py   # Llama-3 CLI 진입점
env_runner.py                     # 환경 생성, 에피소드 루프, 로컬 루프 감지
model_client.py                   # 모델 로딩, 프롬프트 구성, 출력 파싱과 정규화
policies/                         # 정책 6종 (zero_shot, few_shot, react, reflexion, scoring, factory)
aggregate_results.py              # outputs/ 결과를 마크다운 표로 집계
alfworld_utils.py                 # 시드, 설정 로딩, 경로 검증
oepnai/                           # GPT-5 API 러너 (폴더명은 openai의 오타)
zero_shot/                        # 대화형(chat) 방식 배치 실행 스크립트
configs/                          # ALFWorld 설정 YAML
outputs/                          # 실행 결과 JSON
```

참고: [ALFWorld](https://github.com/alfworld/alfworld)
