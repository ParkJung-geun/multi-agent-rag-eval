# v1 → v2 비교

| 지표 | v1 | v2 | 변화 | 판정 |
|---|---|---|---|---|
| coverage | 0.861 | 0.75 | -0.111 | 악화 |
| faithfulness | 0.986 | 1.0 | +0.014 | 개선 |
| citation_rate | 0.366 | 0.874 | +0.508 | 개선 |
| critic_pass_at_1 | 0.167 | 0.0 | -0.167 | 악화 |
| critic_final_pass | 0.167 | 0.0 | -0.167 | 악화 |
| critic_avg | 3.958 | 3.542 | -0.416 | 악화 |
| latency_s | 61.297 | 142.073 | +80.776 | 악화 |
| total_tokens | 192448.167 | 302163.333 | +109715.166 | 악화 |
| cost_usd | 0.272 | 0.516 | +0.244 | 악화 |
| revisions | 0.0 | 1.0 | +1.0 | 악화 |
| invalid_citations | 0.0 | 0.0 | +0.0 | 동일 |
| total_cost_usd | 1.631 | 3.0966 | +1.466 | 악화 |

> critic_* 지표는 버전마다 Critic 프롬프트가 달라(v2가 더 엄격) 버전 간 직접 비교용이 아니라 참고용입니다.
> 버전 간 비교는 같은 judge로 채점한 coverage·faithfulness·citation_rate와 운영 지표를 기준으로 합니다.
