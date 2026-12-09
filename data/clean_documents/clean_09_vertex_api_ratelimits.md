# Vertex Telemetry - API Rate Limiting Specification

Vertex Telemetry enforces token-bucket rate limits at the edge gateway. Enterprise tier tenants are allocated a sustained throughput of 600 requests per minute with a short burst allowance of 120 requests per 5-second interval.
