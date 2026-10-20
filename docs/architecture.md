# Архитектура системы Industrial Vision

```mermaid
flowchart LR
    A[Capture<br/>src/capture] --> B[Inference<br/>src/inference]
    B --> C[Tracking<br/>src/tracking]
    C --> D[Zones & Analytics<br/>src/zones, src/analytics]
    D --> E[Event Engine<br/>src/events]
    E --> F[(Evidence & Logging<br/>events/, src/logging)]
    E --> G[REST API<br/>src/api]
    H[Monitoring<br/>src/monitoring] -.-> G