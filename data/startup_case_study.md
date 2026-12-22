# NovaBridge: Building a Developer Platform from Zero to Series B

## Company Background

NovaBridge is a developer tools company founded in San Francisco in 2021 by Clara Mendes and Rajiv Patel. Clara previously led platform engineering at Stripe, and Rajiv was a senior engineer at Datadog. The company builds an observability platform that unifies logs, metrics, and traces into a single query language called NQL.

## Product

The NovaBridge platform targets mid-market engineering teams with 20 to 200 developers. The core product consists of three modules. The Collector agent runs as a sidecar container in Kubernetes clusters, capturing telemetry data with minimal performance overhead measured at under 2% CPU utilization. The Query Engine processes NQL queries against a columnar storage backend built on Apache ClickHouse, delivering sub-second query times across terabytes of telemetry data. The Dashboard module provides a real-time visualization layer built with React and D3.js, supporting custom alert rules that integrate with PagerDuty and Slack.

NQL is the key differentiator. Unlike competing products that force users to switch between separate log search, metric exploration, and trace analysis interfaces, NQL lets engineers write unified queries that correlate across all three data types. For example, a single query can find all HTTP 500 errors in the payment service, join them with the corresponding distributed traces, and overlay the CPU and memory metrics for the affected pods during that time window.

## Funding and Growth

NovaBridge raised a 4 million dollar seed round in early 2022 led by Sequoia Capital, with participation from angel investors including the former CTO of Honeycomb. The seed funded the initial engineering team of eight people and the development of the Collector and Query Engine.

The company reached 50 paying customers by the end of 2023, generating 2.8 million dollars in annual recurring revenue. Notable customers include Plaid, Notion, and Linear. The engineering team grew to 24 people across San Francisco and a remote hub in Bangalore.

In March 2024, NovaBridge closed a 28 million dollar Series B round led by Andreessen Horowitz, with follow-on from Sequoia Capital. The funding is being used to expand the platform with AI-powered anomaly detection built on a proprietary model trained on aggregated telemetry patterns across their customer base. The model uses a transformer architecture fine-tuned on time-series data, running inference on dedicated GPU instances on Amazon Web Services.

## Technical Challenges

Scaling ClickHouse to handle the ingestion volume from larger customers proved difficult. One enterprise customer generating 800 gigabytes of telemetry per day caused cluster instability until the team implemented a tiered storage strategy, automatically migrating older data from NVMe SSD to Amazon S3 with a transparent query layer that handles cross-tier lookups.

The NQL parser went through three rewrites. The first version used a hand-written recursive descent parser, which became unmaintainable as the language grew. The second attempt with ANTLR generated a correct parser but produced poor error messages. The current version uses a Pratt parser written in Rust, compiled to WebAssembly for the browser-based editor and running natively in the backend query planner.

## Competition

NovaBridge competes primarily with Datadog in the enterprise observability market. Datadog offers a broader product suite including APM, security monitoring, and CI visibility. NovaBridge differentiates on query power through NQL, lower price point at roughly 40% of Datadog's per-host pricing, and faster time to value with a self-serve onboarding flow that gets teams ingesting data within 15 minutes.

Other competitors include Grafana Labs, which offers an open-source stack of Loki, Mimir, and Tempo, and New Relic, which repositioned to a consumption-based pricing model in 2023. The observability market is projected to reach 64 billion dollars by 2028 according to analyst estimates from Gartner.