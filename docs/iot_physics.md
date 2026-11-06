# Multi-Tier IoT Resource Allocation Physics

## 1. M/M/1 Queuing Model
Edge queue delay is governed by classical queueing theory:
$$W_q = \frac{\lambda}{\mu(\mu - \lambda)}$$
where $\lambda$ is arrival rate and $\mu$ is edge service rate.

## 2. Cross-Tier Coupling
Resource allocation percentage $Y \in [0, 100]$ accounts for:
1. Local device battery depletion penalty.
2. Edge queuing congestion.
3. Fog server compute pressure.
4. Cloud network round-trip time latency.
