# OpenArm 양팔 Pick & Place 페널티 커리큘럼 비교 실험 재설계안

> **목적**: 본 문서는 첨부된 연구 복기·발표 자료(Part A: 종합설계 양팔 로봇 RL 페널티 스케줄 실험)와 현재 저장소([openarm_isaac_lab_develop](file:///home/skyautonet/hw/openarm_isaac_lab_develop))의 실제 구현 코드를 교차 검증하여, **페널티 스케줄 함수별(No-Penalty · Fixed · Step · Linear · Exponential) 결과 비교가 통계적·물리적으로 유의미해지도록** 실험 조건·평가지표·코드 구조를 재설계하기 위한 설계서입니다.

---

## 1. 연구 목표와 기존 실험의 한계 진단 (발표자료 복기 + 저장소 코드 교차검증)

### 1.1 핵심 연구 질문
양팔 OpenArm 큐브 파지·이동·투하 태스크(`Lift`, `skrl` IPPO 양팔 분리 정책 + 하이브리드 투하)에서:
- 양의 태스크 보상만 주면 관절이 급격하게 움직이며 **떨림(jitter)**이 발생하고,
- 처음부터 강한 action-rate 페널티를 주면 **초반 탐색이 억제되어 학습 속도가 저하**됩니다.

따라서 본 연구가 답하고자 하는 질문은 다음과 같습니다.
> **"동일한 최종 페널티 강도와 도달 기간을 통제했을 때, 시간 가변 페널티 스케줄 $w(t)$의 형태(Step / Linear / Exponential)가 고정 페널티(Fixed) 및 무페널티(No-Penalty) 대비 학습 속도와 최종 동작 평활성 사이의 파레토 프론티어(Pareto frontier)를 유의미하게 개선하는가?"**

---

### 1.2 기존 결과 비교가 유의미하지 못했던 근본 원인 (2계층 분석)

#### (1) 실험 설계 및 지표 해석 계층 (발표자료 Part A 진단)
1. **학습 신호(`Total Reward`)와 평가 지표의 혼동**
   - 현재 환경의 총 보상 구조는 다음과 같습니다.
     $$R_{\text{total}}(t) = R_{\text{task}}(t) - w(t)\|a_t - a_{t-1}\|_2^2 - w_{\text{vel}}(t)\|\dot{q}_t\|_2^2$$
   - 기존 실험에서는 `Step`($w_T \in \{5, 10\}$), `Linear`($w_T = 1$), `Exponential`($w_T = 0.1$)처럼 **가중치 $w(t)$가 학습 도중 변하고 최종값도 최대 100배 차이**났습니다.
   - 행동($\|a_t - a_{t-1}\|^2$)이 완전히 동일해도 $w(t)$가 $0.4 \to 4 \to 10$으로 뛰면 `Total reward`는 즉각 급락합니다. 즉, `Total reward` 비교는 **정책의 실력 변화가 아니라 채점표($w(t)$) 변경이 섞인 값**입니다.
2. **가중치가 제거된 원시 떨림(Raw Action-Rate) 로그 부재**
   - Isaac Lab `RewardManager.reset()`은 매 에피소드 종료 시 `weight`가 이미 곱해진 누적합 평균(`Episode_Reward/left_action_rate` $= -\frac{1}{T_{\text{ep}}}\int w(t)\|a_t - a_{t-1}\|^2 dt$)만 기록합니다.
   - 따라서 `w(t)`가 바뀌는 스케줄 간에 **실제 떨림이 줄었는지**를 정량적으로 분리 판정할 수 없었습니다(발표자료 4.4절에서 CV의 `57% / 24% 감소` 지표를 제외한 이유).
3. **다중 변인 동시 변경, 기준선 부재, 단일 시드**
   - 스케줄 형태(Step / Linear / Exp)뿐 아니라 최종 가중치 $w_T$, 시작 스텝 $T_0$, 도달 스텝 $T_{\text{end}}$가 전부 달랐습니다.
   - 비교 기준선인 **무페널티(`w = 0`)**와 **고정 페널티(`w = w_T`)**가 실험 표에 빠졌고, `seed=42` 단일 실행(`N=1`)이라 우연적 분산과 스케줄 효과를 구분할 수 없었습니다.

#### (2) 저장소 코드(`openarm_isaac_lab_develop`) 교차검증으로 추가 확인된 5가지 코드 레벨 교란 요인

| 코드 교란 요인 | 현재 코드 위치 및 구현 상태 | 실험 비교를 왜곡하는 방식 | 필수 수정 방향 |
| :--- | :--- | :--- | :--- |
| **교란 A: 비대상 커리큘럼 동시 작동** | [lift_env_cfg.py](file:///home/skyautonet/hw/openarm_isaac_lab_develop/source/openarm/openarm/tasks/manager_based/openarm_manipulation/bimanual/reach/lift_env_cfg.py#L455-L511) | `CurriculumCfg`에 `action_rate`뿐 아니라 `joint_vel`(`20k` 스텝에 `-1e-4 → -0.5` 계단 점프)과 `gripper_grasped_bonus`(`500k`까지 `1.0 → 5.0` 선형 증가)가 동시에 걸려 있어 순수 `action_rate` 스케줄 효과가 오염됨. | `joint_vel`은 상수(`-1e-4` 또는 고정값)로 고정하고, `gripper_grasped_bonus` 커리큘럼도 모든 실험 조건에서 동일 고정(또는 제거)하여 **단일 독립변인($w_{\text{action\_rate}}(t)$)**만 변화시킴. |
| **교란 B: 연속 팔(7D)과 이진 그리퍼(1D) 페널티 혼합** | [lift_env_cfg.py](file:///home/skyautonet/hw/openarm_isaac_lab_develop/source/openarm/openarm/tasks/manager_based/openarm_manipulation/bimanual/reach/lift_env_cfg.py#L403-L423), [rewards.py](file:///home/skyautonet/hw/openarm_isaac_lab_develop/source/openarm/openarm/tasks/manager_based/openarm_manipulation/bimanual/reach/mdp/rewards.py#L97-L112) | `action_terms_rate_l2`가 `("left_arm_action", "left_gripper_action")` 8차원을 합산 중인데, `gripper_action`은 `BinaryJointPositionActionCfg`(부호 임계값 이진 개폐)임. 그리퍼를 닫는 필수 동작의 raw logit 변화까지 팔 떨림 페널티에 합산되어 왜곡 발생. | 떨림 제어 대상 `action_rate`는 연속 관절 명령인 **7차원 팔 액션(`left_arm_action`, `right_arm_action`)만으로 분리** 계산. |
| **교란 C: 에피소드 길이(`6.0s → 8.0s`) 변경 및 dense 기준 `11.25`의 한계** | [lift_env_cfg.py](file:///home/skyautonet/hw/openarm_isaac_lab_develop/source/openarm/openarm/tasks/manager_based/openarm_manipulation/bimanual/reach/lift_env_cfg.py#L538), `RewardManager.reset()` | 보고서의 `11.25 = 15 × (4.5/6.0)`은 6초 에피소드 기준이나 현재 코드는 `episode_length_s = 8.0`임. 또한 `RewardManager.reset()`은 에피소드 합을 `max_episode_length_s`로 나눈 **초당 평균률**을 출력하므로, 8초 중 1.5초 만에 도달해 6.5초 유지 시 기대값은 $15 \times 6.5/8.0 = 12.19$(75% 유지 기준 시 `11.25`). 게다가 dense 보상은 실제 파지·투하 성공을 직접 세지 못함. | `goal_tracking` 기대값 기준과 별도로 **물리적 성공률(`Metrics/goal_reach_success_rate`, 바구니 안착률)**을 직접 측정·로깅. |
| **교란 D: 바구니(`Container`)와 큐브 스폰 영역 중첩** | [lift_env_cfg.py](file:///home/skyautonet/hw/openarm_isaac_lab_develop/source/openarm/openarm/tasks/manager_based/openarm_manipulation/bimanual/reach/lift_env_cfg.py#L86-L102), [L260-L291](file:///home/skyautonet/hw/openarm_isaac_lab_develop/source/openarm/openarm/tasks/manager_based/openarm_manipulation/bimanual/reach/lift_env_cfg.py#L260-L291) | `Container` 월드 AABB는 $x \in [0.068, 0.232], y \in [-0.459, 0.459]$인데 큐브 스폰 범위가 $x \in (0.2, 0.4)$라 약 **16%**의 에피소드에서 큐브가 바구니 벽/내부와 겹쳐 스폰되어 초기 자세 분산이 커짐. | 큐브 스폰 범위를 바구니 앞쪽 테이블 평면인 **`x: (0.30, 0.48)`** 등으로 조정해 스폰 충돌 노이즈 제거. |
| **교란 E: SKRL TensorBoard 커리큘럼 로그 누락 & 리셋 시점 의존 업데이트** | [curriculums.py](file:///home/skyautonet/hw/openarm_isaac_lab_develop/source/openarm/openarm/tasks/manager_based/openarm_manipulation/bimanual/reach/mdp/curriculums.py), `SequentialTrainer.train()`, `ManagerBasedRLEnv._reset_idx()` | 1) `skrl`의 `SequentialTrainer`는 `infos["log"]` 중 `isinstance(v, torch.Tensor) and v.numel() == 1`인 값만 기록하는데 `curriculums.py`가 `float`를 반환해 `Curriculum/*` 로그가 전부 버려짐.<br>2) `ManagerBasedRLEnv`는 리셋이 발생한 스텝에서만 `curriculum_manager.compute()`를 호출하고 리셋 없는 스텝에서는 이전 `extras["log"]`를 덮어쓰지 않아 동일 로그가 중복 기록될 수 있음. | 1) 커리큘럼 및 지표 반환값을 **0-dim `torch.Tensor`**로 변환.<br>2) `BimanualLiftIPPOEnv.step()`에서 매 스텝 `curriculum_manager.compute()`를 호출하고, 리셋 없는 스텝은 `extras["log"] = {}`로 초기화. |

---

## 2. 변인 통제 기반 실험 재설계 (Experimental Matrix)

### 2.1 통일된 스케줄 수식 정의
모든 커리큘럼 조건은 글로벌 환경 스텝 $t$ (`env.common_step_counter`, 현재 `num_envs=2048` 기준 `1 iteration = 24 steps`)에 대해 동일한 정규화 진행률 $p(t)$를 공유합니다.

$$p(t) = \text{clip}\!\left(\frac{t - T_0}{T_{\text{end}} - T_0},\; 0,\; 1\right)$$

- $w_0$: 시작 가중치 (`-1e-4`, 탐색 초기 거의 무제약)
- $w_T$: 최종 목표 가중치 (Phase 1 파일럿에서 캘리브레이션된 단일 값 $w_T^*$ 고정)
- $T_0$: 페널티 램프업 시작 스텝 (예: `5,000` 또는 `0`)
- $T_{\text{end}}$: 최종 가중치 $w_T^*$ 도달 스텝 (모든 가변 스케줄에서 **동일 값**으로 고정)

| 조건 ID | 스케줄 유형 | 수식 $w(t)$ | 실험적 역할 |
| :--- | :--- | :--- | :--- |
| **`B0_NoPenalty`** | 무페널티 기준선 | $w(t) = 0 \quad (\forall t \ge 0)$ | 최대 학습 속도 상한 & 페널티 없을 때의 원시 떨림 상한 측정 |
| **`B1_Fixed`** | 고정 페널티 기준선 | $w(t) = w_T^* \quad (\forall t \ge 0)$ | 커리큘럼 없이 처음부터 강한 페널티를 줄 때의 탐색 저하 및 최종 떨림 기준 |
| **`S1_Step`** | 계단형 커리큘럼 | 구간 $[T_0, T_{\text{end}}]$를 $K=3$ 등분:<br>$p \in [0,\frac{1}{3}) \Rightarrow w_0$, $[\frac{1}{3},\frac{2}{3}) \Rightarrow w_0 + \frac{1}{3}\Delta w$, $[\frac{2}{3},1) \Rightarrow w_0 + \frac{2}{3}\Delta w$, $p \ge 1 \Rightarrow w_T^*$ | 불연속 가중치 점프가 Critic value-loss 스파이크 및 정책 불안정에 미치는 영향 검증 |
| **`S2_Linear`** | 선형 커리큘럼 | $w(t) = w_0 + (w_T^* - w_0)\,p(t)$ | 일정한 기울기로 페널티를 증가시키는 연속 기준 커리큘럼 |
| **`S3_Exponential`** | 볼록 지수형 커리큘럼 | $w(t) = w_0 + (w_T^* - w_0)\,\dfrac{r^{p(t)} - 1}{r - 1}\quad (r = 20)$ | 초반($p < 0.5$)에는 극소 페널티로 탐색을 최대한 보호하고 후반에 집중적으로 동작을 다듬는 곡선 |

> **왜 `S1_Step` / `S2_Linear` / `S3_Exponential` 모두 같은 $(w_0, w_T^*, T_0, T_{\text{end}})$를 써야 하는가?**
> 기존처럼 Step은 `15k`에 `10`, Linear는 `200k`에 `1`, Exp는 `500k`에 `0.1`이면 **함수 모양 효과**와 **가중치 크기 효과**와 **적용 기간 효과**가 3중으로 얽힙니다. $(w_0, w_T^*, T_0, T_{\text{end}})$를 묶어야 비로소 "스케줄 함수 모양의 순수 효과"를 비교할 수 있습니다. (도달 기간 민감도를 보고 싶다면 2단계로 $T_{\text{end}} \in \{T_{\text{fast}}, T_{\text{med}}, T_{\text{slow}}\}$ 축을 직교(2-way)로 추가합니다.)

### 2.2 통제 변인(Fixed Controls) 명세

| 항목 | 통제값 | 비고 |
| :--- | :--- | :--- |
| 병렬 환경 수 / 시뮬레이션 | `num_envs = 2048`, `dt = 0.01`, `decimation = 2` (50 Hz) | RTX 2080 Ti 11GB에서 정상 구동 검증 완료 |
| 에피소드 길이 | `episode_length_s = 8.0` (400 env steps) | `resampling_time_range = (8.0, 8.0)` 유지 |
| 총 학습 스텝 | `timesteps = 250,000` (또는 `300,000`) per run | `num_envs=2048`에서 `250k` 스텝은 약 10,416 PPO updates |
| 비대상 보상·커리큘럼 | `joint_vel = -1e-4` 고정, `gripper_grasped_bonus = 2.0` 고정 | `action_rate` 외 커리큘럼 전부 비활성화 |
| 액션 페널티 범위 | `("left_arm_action",)` / `("right_arm_action",)` (각 7D) | 이진 그리퍼 액션 제외 |
| 초기 스폰 범위 | 큐브 `x: (0.30, 0.48)`, `y_L: (0.12, 0.36)`, `y_R: (-0.36, -0.12)` | 바구니(`x <= 0.232`)와 물리적 간섭 제거 |
| 알고리즘 하이퍼파라미터 | `skrl_ippo_cfg.yaml` 동일 (`rollouts=24`, `epochs=5`, `lr=3e-4`, MLP `[256,128,64]`) | 탐색 표준편차 `initial_log_std=0.0` 등 전 조건 동일 |

### 2.3 2단계 실행 프로토콜 (Calibration → Main Comparison)

1. **Phase 1 — 스케일 캘리브레이션 파일럿 (`B1_Fixed`, 1 seed)**
   - 목적: 태스크 수행은 가능하되 `B0_NoPenalty` 대비 **초반 탐색 지연과 떨림 감소가 동시에 관찰되는 기준 가중치 $w_T^*$**를 찾습니다.
   - 스윕 후보: $w_T \in \{0.05,\; 0.2,\; 0.5,\; 1.0,\; 2.0\}$ (`fixed`, `seed=42`, `100,000` steps).
   - 선정 기준:
     - `B0_NoPenalty`에서의 정상 상태 원시 `raw_arm_action_rate`($\bar{R}_{\text{raw}}^{(0)}$)를 측정한 뒤,
     - 페널티 에너지 $w_T^* \cdot \bar{R}_{\text{raw}}$가 양의 태스크 보상 기대치의 약 **15~25%** 수준에 위치하면서, `Fixed`가 `NoPenalty`보다 **초반 수렴은 느리지만 최종 떨림은 뚜렷하게(>30%) 낮아지는 지점**을 $w_T^*$로 확정합니다.
   - 동시에 `B0_NoPenalty`가 기준 성공률(예: 50% 또는 `goal_tracking=11.25`)에 도달하는 스텝 $T_{\text{reach}}^{(0)}$를 기준으로 $T_{\text{end}}^* \approx 1.5 \sim 2.0 \times T_{\text{reach}}^{(0)}$(예: `150,000` steps)로 확정합니다.

2. **Phase 2 — 본 비교 실험 (5 conditions × 3 seeds = 15 runs)**
   - 조건: `B0_NoPenalty`, `B1_Fixed`, `S1_Step`, `S2_Linear`, `S3_Exponential`
   - 시드: `seed ∈ {42, 100, 2026}` (평균 ± 표준편차 및 95% 신뢰구간 보고)
   - 체크포인트 저장 주기: `checkpoint_interval: 1000` (또는 매 `25,000` 스텝마다 결정론적 평가 가능하도록 저장)

---

## 3. 목표별 분리 평가 지표 및 판정 프로토콜

**핵심 원칙**: `Total reward`는 오직 PPO/IPPO 그래디언트 계산용 학습 신호로만 취급하고, 스케줄 간 성능 판정은 **아래 4개 축의 분리 지표**로 수행합니다.

### 3.1 축 1 — 태스크 성과 & 학습 속도 (Learning Speed & Task Performance)
| 지표명 (TensorBoard / Eval Tag) | 정의 및 수식 | 판정 의미 |
| :--- | :--- | :--- |
| `Metrics/task_reward_unpenalized` | $\frac{1}{T_{\text{ep}}}\sum_t \big(r_{\text{reach}} + r_{\text{grasp}} + r_{\text{goal}} + r_{\text{fine}}\big)$ | 가중치 $w(t)$가 완전히 배제된 순수 태스크 수행 점수 |
| `Metrics/goal_reach_success_rate` | 에피소드 중 양팔 큐브 모두 목표 위치 오차 $< 0.03\text{ m}$ 달성 비율 (또는 한팔별 성공률) | dense 보상 기대값이 아닌 **실제 과업 성공률** |
| **수렴 속도 $T_{\text{speed}}$** | `Metrics/task_reward_unpenalized`가 기준치(예: `11.25` / `12.19`) 또는 성공률 `80%`에 **최초 도달한 스텝** | 초반 탐색 저하 여부(학습 속도) 정량 비교 |
| **샘플 효율 AUC** | $\frac{1}{T_{\text{total}}}\int_0^{T_{\text{total}}} \text{SuccessRate}(t)\,dt$ | 전체 학습 기간에 걸친 누적 학습 효율 |

### 3.2 축 2 — 동작 평활성 / 원시 떨림 (Unweighted Smoothness)
| 지표명 (TensorBoard / Eval Tag) | 정의 및 수식 | 판정 의미 |
| :--- | :--- | :--- |
| `Metrics/raw_left_arm_action_rate`<br>`Metrics/raw_right_arm_action_rate` | $\frac{1}{N_{\text{step}}}\sum_t \|a_{t,\text{arm}} - a_{t-1,\text{arm}}\|_2^2$ (**가중치 $w(t)$ 곱하기 전**) | 정책이 출력하는 명령 진동(command jitter)의 직접 측정치 |
| `Metrics/raw_left_arm_joint_acc_l2`<br>`Metrics/raw_right_arm_joint_acc_l2` | $\frac{1}{N_{\text{step}}}\sum_t \left\|\frac{\dot{q}_t - \dot{q}_{t-1}}{\Delta t_{\text{env}}}\right\|_2^2$ | 실제 물리 시뮬레이션 관절 가속도(기계적 떨림·토크 충격) |
| `Metrics/raw_left_arm_joint_vel_l2`<br>`Metrics/raw_right_arm_joint_vel_l2` | $\frac{1}{N_{\text{step}}}\sum_t \|\dot{q}_t\|_2^2$ | 불필요한 고속 관절 움직임 에너지 |

### 3.3 축 3 — 커리큘럼 전환 충격 및 안정성 (Non-Stationarity Diagnostics)
| 지표명 | 정의 및 의미 |
| :--- | :--- |
| `Curriculum/left_action_rate_weight`<br>`Curriculum/right_action_rate_weight` | 매 스텝 실제 적용된 $w(t)$ 검증용(0-dim tensor로 로깅) |
| **Value Loss Spike Ratio** | `Step` 점프 구간($t_k \pm 2,000$ steps)에서 `Loss / Value loss`가 직전 구간 평균 대비 상승한 비율 → 보상 함수 비정상성(non-stationarity)이 Critic을 얼마나 흔드는지 검증 |
| **Post-Transition Drawdown** | 가중치 증가 직후 `Metrics/task_reward_unpenalized`의 최대 하락폭 → `Step` 급락이 단순 지표 효과인지 실제 정책 붕괴인지 구분 |

### 3.4 축 4 — 주기적 결정론적 오프라인 평가 (Deterministic Checkpoint Evaluation)
학습 중 TensorBoard 수치는 탐색 표준편차 $\sigma(t)$가 포함되어 있고 스케줄마다 $\sigma$ 감소 속도가 다를 수 있으므로, **저장된 체크포인트(`25k, 50k, ..., 250k`)를 동일한 고정 시드(`N = 100` episodes, `mean_actions` 결정론적 추론, 노이즈 없음)로 재평가**합니다.
- 이 평가에서는 [deploy.py](file:///home/skyautonet/hw/openarm_isaac_lab_develop/scripts/reinforcement_learning/skrl/deploy.py)의 하이브리드 놓기 로직까지 포함해 **실제 바구니 안착 성공률(Drop-in-Container Success Rate)**과 **원시 관절 가속도 떨림**을 측정합니다.
- 최종 비교 그래프는 **(X축: 원시 관절 가속도 또는 원시 action-rate, Y축: 바구니 안착 성공률 / $T_{\text{speed}}$)**의 **2D 트레이드오프(Pareto) 플롯**으로 제시합니다.

---

## 4. 현재 저장소(`openarm_isaac_lab_develop`) 구체적 코드 수정 설계안

> 아래 4개 항목은 본 실험 전환 시 실제 코드에 반영해야 할 구체적 변경 명세입니다. (현재 작업 디렉토리의 코드에는 아직 적용하지 않은 설계안입니다.)

### 4.1 [curriculums.py](file:///home/skyautonet/hw/openarm_isaac_lab_develop/source/openarm/openarm/tasks/manager_based/openarm_manipulation/bimanual/reach/mdp/curriculums.py) — 통합 스케줄러 & Tensor 반환 수정
`fixed`, `step`, `linear`, `exponential` 4종을 동일한 정규화 진행률 $p(t)$ 위에서 계산하고, `skrl` `SequentialTrainer`가 TensorBoard에 기록할 수 있도록 **0-dim `torch.Tensor`**를 반환하도록 통일합니다.

```python
from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal

import torch
from isaaclab.managers import CurriculumTermCfg, ManagerTermBase

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class scheduled_modify_reward_weight(ManagerTermBase):
    """Unified penalty weight scheduler over global environment steps.

    Supports: 'fixed', 'step', 'linear', 'exponential'.
    Returns a 0-dim torch.Tensor so SKRL logs Curriculum/* scalars to TensorBoard.
    """

    def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        term_name = cfg.params["term_name"]
        self._term_cfg = env.reward_manager.get_term_cfg(term_name)
        self._current_weight = float(self._term_cfg.weight)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: Sequence[int],
        term_name: str,
        schedule_type: Literal["fixed", "step", "linear", "exponential"],
        start_weight: float,
        end_weight: float,
        start_step: int,
        end_step: int,
        num_stages: int = 3,
        exp_base: float = 20.0,
    ) -> torch.Tensor:
        step = int(env.common_step_counter)

        if schedule_type == "fixed":
            weight = end_weight
        else:
            duration = max(1, end_step - start_step)
            progress = min(max((step - start_step) / duration, 0.0), 1.0)

            if schedule_type == "linear":
                shaped = progress
            elif schedule_type == "step":
                # Discrete stages over [start_step, end_step]: 0, 1/K, ..., 1.0
                stage_idx = int(progress * num_stages)
                shaped = min(stage_idx / max(1, num_stages), 1.0)
            elif schedule_type == "exponential":
                if exp_base == 1.0:
                    shaped = progress
                else:
                    shaped = (exp_base**progress - 1.0) / (exp_base - 1.0)
            else:
                raise ValueError(f"Unknown schedule_type: {schedule_type}")

            weight = start_weight + (end_weight - start_weight) * shaped

        self._term_cfg.weight = float(weight)
        env.reward_manager.set_term_cfg(term_name, self._term_cfg)
        self._current_weight = float(weight)
        return torch.tensor(self._current_weight, dtype=torch.float32, device=env.device)
```

### 4.2 [lift_env.py](file:///home/skyautonet/hw/openarm_isaac_lab_develop/source/openarm/openarm/tasks/manager_based/openarm_manipulation/bimanual/reach/lift_env.py) — 매 스텝 원시 물리량·순수 태스크 보상·성공률 분리 로깅
`BimanualLiftIPPOEnv`에 다음 3가지를 추가합니다.
1. **매 스텝 `extras["log"]` 초기화 및 커리큘럼 업데이트**:
   - 리셋이 없는 스텝에서도 이전 `extras["log"]`가 남아 `skrl`에 중복 로깅되지 않도록 매 `step()` 시작 시 `self.extras["log"] = {}` 초기화.
   - `self.curriculum_manager.compute()`를 매 스텝(리셋과 무관하게) 호출해 `common_step_counter` 기준으로 $w(t)$가 정확히 갱신되도록 보장.
2. **원시 떨림(가중치 미적용) 및 관절 가속도 버퍼 누적**:
   - 매 스텝 `arm_action` 차분 제곱합($\|a_t - a_{t-1}\|_2^2$), 관절 각가속도 제곱합($\|(\dot{q}_t - \dot{q}_{t-1})/\Delta t\|_2^2$), 순수 태스크 보상 합(Reach + Grasp + Goal + Fine)을 환경별 버퍼에 누적.
3. **에피소드 종료(리셋) 시 `Metrics/*` 0-dim Tensor 기록**:
   - `Metrics/task_reward_unpenalized`
   - `Metrics/raw_left_arm_action_rate`, `Metrics/raw_right_arm_action_rate`
   - `Metrics/raw_left_arm_joint_acc_l2`, `Metrics/raw_right_arm_joint_acc_l2`
   - `Metrics/left_goal_reach_success_rate`, `Metrics/right_goal_reach_success_rate`, `Metrics/bimanual_goal_reach_success_rate` (에피소드 중 목표 위치 오차 `< 0.03 m` 및 최소 들어올림 높이 충족 여부)

```python
# BimanualLiftIPPOEnv 내부 추가/수정 핵심 로직 개요
def _update_unweighted_metrics(self):
    # 1) 7D 팔 액션 차분 제곱합 (가중치 없음)
    # left_arm_action, right_arm_action 슬라이스만 사용
    for side, slice_obj in (("left", self._arm_action_slices["left"]), ("right", self._arm_action_slices["right"])):
        delta = self.action_manager.action[:, slice_obj] - self.action_manager.prev_action[:, slice_obj]
        self._ep_raw_action_rate[side] += torch.sum(delta * delta, dim=-1)

    # 2) 실제 관절 가속도 L2 (joint_vel 차분 / step_dt)
    robot = self.scene["robot"]
    curr_vel = _as_torch(robot.data.joint_vel)
    if self._prev_joint_vel is not None:
        acc = (curr_vel - self._prev_joint_vel) / self.step_dt
        for side, j_ids in self._arm_joint_ids.items():
            self._ep_raw_joint_acc[side] += torch.sum(acc[:, j_ids] ** 2, dim=-1)
    self._prev_joint_vel = curr_vel.clone()

    # 3) 순수 태스크 보상 합 (원시 step_reward에서 태스크 항만 합산, 초당 보상률 환산용)
    # ...
```

### 4.3 [lift_env_cfg.py](file:///home/skyautonet/hw/openarm_isaac_lab_develop/source/openarm/openarm/tasks/manager_based/openarm_manipulation/bimanual/reach/lift_env_cfg.py) — 교란 제거 및 CLI/환경변수 실험 스위칭
1. **팔 7D 전용 `action_rate` 페널티 분리**:
   ```python
   left_action_rate = RewTerm(
       func=mdp.action_terms_rate_l2,
       weight=-1e-4,
       params={"action_names": ("left_arm_action",)},  # left_gripper_action 제외
   )
   right_action_rate = RewTerm(
       func=mdp.action_terms_rate_l2,
       weight=-1e-4,
       params={"action_names": ("right_arm_action",)},  # right_gripper_action 제외
   )
   ```
2. **비대상 커리큘럼 제거 / 고정**:
   - `CurriculumCfg`에서 `left_joint_vel`, `right_joint_vel`, `left_gripper_grasped_bonus`, `right_gripper_grasped_bonus` 커리큘럼을 제거하고 보상 가중치를 상수로 고정 (`joint_vel = -1e-4`, `gripper_grasped_bonus = 2.0`).
3. **큐브 초기 스폰 충돌 제거**:
   ```python
   # Container AABB x in [0.068, 0.232]와 겹치지 않도록 x >= 0.30으로 분리
   "x": (0.30, 0.48),
   "y": (0.12, 0.36),   # left  / right: (-0.36, -0.12)
   ```
4. **실험 조건 스위칭**:
   - 환경변수(예: `PENALTY_SCHEDULE=linear`, `PENALTY_END_WEIGHT=-0.5`, `PENALTY_START_STEP=5000`, `PENALTY_END_STEP=150000`) 또는 전용 Task ID/Hydra 설정으로 코드 수정 없이 5종 × 3시드 배치 실행이 가능하게 구성합니다.
   - `No-Penalty`는 `start_weight = 0.0`, `end_weight = 0.0`, `schedule_type = "fixed"`로 설정합니다.

### 4.4 결정론적 오프라인 평가 스크립트 (`scripts/reinforcement_learning/skrl/eval_schedule.py` 신설)
기존 `play.py`/`deploy.py`는 무한 루프 GUI 재생 전용이므로, 학습 완료 후 각 run의 체크포인트(`25k`~`250k`)를 헤드리스로 자동 순회하며:
- 고정 평가 시드에서 `N = 100` 에피소드 실행 (`mean_actions` 사용 + `deploy.py` 하이브리드 놓기 포함)
- 기록 항목:
  1. `drop_success_rate` (실제 바구니 내부 안착 비율)
  2. `goal_reach_success_rate` (목표 좌표 `< 0.03 m` 도달 비율)
  3. `task_reward_unpenalized`
  4. `raw_arm_action_rate_mean` (7D)
  5. `raw_arm_joint_acc_mean`
  6. `episode_completion_time_s`
- 결과를 `outputs/benchmark_summary.csv`로 저장해 즉시 통계(평균 ± 표준편차, 파레토 그래프)를 산출합니다.

---

## 5. 실행 배치 및 가설 검증 기준

### 5.1 권장 실행 순서 (RTX 2080 Ti 11GB 기준)
- 현재 PC 성능 기준(`num_envs=2048`, ~12 env steps/s → `100,000` steps 당 약 2.3시간, `250,000` steps 당 약 5.8시간; `num_envs=2048`에서 `200,000` steps 설정 시 약 4.6시간 소요):
  1. **Step A**: 위 4절의 로깅·커리큘럼·스폰 수정 반영 및 100스텝 스모크 테스트로 TensorBoard에 `Curriculum/*`와 `Metrics/raw_*`가 정상 기록되는지 확인.
  2. **Step B (Phase 1 Pilot)**: `Fixed` 조건으로 $w_T \in \{-0.05, -0.2, -0.5, -1.0\}$를 각 `50k~80k` 스텝씩 실행해 $w_T^*$ 확정.
  3. **Step C (Phase 2 Main)**: `B0_NoPenalty`, `B1_Fixed`, `S1_Step`, `S2_Linear`, `S3_Exponential` × `seed ∈ {42, 100, 2026}` 순차 실행 후 `eval_schedule.py`로 파레토 프론티어 생성.

### 5.2 예상 가설 및 판정 기준표

| 비교 쌍 | 검증하려는 가설 | 유의미한 판정 기준 |
| :--- | :--- | :--- |
| **`B0_NoPenalty` vs `B1_Fixed`** | 페널티 트레이드오프가 실제로 존재하는가? | `B1_Fixed`가 `B0` 대비 원시 떨림(`raw_arm_action_rate`, `joint_acc`)은 낮지만, 목표 성공률 도달 스텝 $T_{\text{speed}}$가 유의하게 늦어져야 함(그렇지 않으면 커리큘럼 자체가 불필요). |
| **`S1_Step` vs `S2_Linear` / `S3_Exp`** | 불연속 계단 점프가 학습 안정성을 해치는가? | `S1_Step` 전환 직후 `Loss / Value loss` 스파이크가 연속 스케줄 대비 크게 관측되고, 동일 최종 $w_T^*$에서의 최종 성공률 또는 분산이 불리한지 확인. |
| **`S2_Linear` vs `S3_Exponential`** | 초반 탐색 보호 vs 후반 다듬기 균형은 어느 쪽이 최적인가? | **파레토 우위 판정**: (1) $T_{\text{speed}}$가 `B0_NoPenalty`에 가깝게 빠르면서도, (2) 최종 결정론적 평가의 `drop_success_rate`와 `raw_arm_joint_acc_l2`가 `B1_Fixed` 이상으로 우수한 스케줄 채택. |

### 5.3 발표자료(Part A 슬라이드 3 · 공부자료 4.6절) 연동 포인트
새 실험 로그가 확보되면 다음 항목을 사실표 기반으로 바로 교체할 수 있습니다.
1. `Total reward` 대신 **`Metrics/task_reward_unpenalized` 및 `drop_success_rate` 곡선**을 학습 속도 판정 그래프로 배치.
2. **`Metrics/raw_arm_action_rate` / `raw_arm_joint_acc_l2` 곡선**을 떨림 감소 판정 그래프로 나란히 배치.
3. `B0_NoPenalty`, `B1_Fixed`, `S1_Step`, `S2_Linear`, `S3_Exponential` 3-seed 평균 ± 표준편차 **파레토 산점도(X: 원시 떨림, Y: 바구니 안착 성공률)** 추가.
4. 후속 비교 대안으로 언급된 **Action Low-Pass Filter**, **CAPS(시간·공간 출력 평활성 정규화)**, **IPPO vs MAPPO(중앙 Critic)**를 동일 평가 지표 위에서 비교하는 확장 실험으로 연결.
