# Waypoint documentation

Task-first guides for running and operating Waypoint, the predictive LLM
load balancer. Every page applies to the code and Docker image tagged
v0.7.0 unless stated otherwise.

| Page | What it covers |
| --- | --- |
| [overview.md](overview.md) | What Waypoint is, what it does and does not do |
| [quickstart.md](quickstart.md) | First gateway in five minutes with Docker Compose |
| [concepts.md](concepts.md) | How routing decisions, learning and queues work |
| [config-reference.md](config-reference.md) | Every config key, env var and default |
| [dashboard.md](dashboard.md) | Reading the dashboard and making live edits |
| [api.md](api.md) | Endpoints, auth, headers and error shapes |
| [backends.md](backends.md) | Adding GPU boxes, auto-discovery and manual overrides |
| [compatibility.md](compatibility.md) | Which engines are verified to work, how and when |
| [operations.md](operations.md) | Deploying, backing up, upgrading, monitoring |
| [troubleshooting.md](troubleshooting.md) | Common failures and how to fix them |
| [architecture.md](architecture.md) | Module map, data flow and contributing basics |
| [glossary.md](glossary.md) | Terms used across these pages |

Suggested reading order: overview, quickstart, then whichever page matches
your task. The [glossary](glossary.md) defines jargon such as *ETA*, *cold
load* and *shed* the first time it matters.

Found a page that disagrees with the code? The code wins; please file an
issue or a pull request (see [architecture.md](architecture.md#contributing)).
