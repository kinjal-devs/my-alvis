# Action Orchestration

The final Layer 2 component coordinates calls to explicitly registered capabilities. It validates requests, enforces declared permissions and approval gates, tracks execution state, and records a privacy-conscious audit trail.

## Capabilities
- Only explicitly registered handlers can run; names are never imported, evaluated, or mapped to shell commands.
- Required and optional argument names are validated exactly. Arguments and results must be bounded JSON-compatible data.
- Declared permissions are checked before a request is accepted.
- Actions requiring approval wait for an explicit approval call before execution.
- Lifecycle: pending, waiting approval, approved, running, succeeded, failed, cancelled.
- Terminal executions cannot be replayed. There are no automatic retries.
- Handler exception messages and raw arguments/results are excluded from audit events.
- Registry and execution count have explicit upper bounds.

## Basic integration
Create an ActionOrchestrator, register an ActionDefinition with a narrowly scoped Python handler, request it with an actor and granted permissions, approve it when required, and then call execute. Use requires_approval=True for any operation with external or meaningful side effects.

## Boundaries and operational notes
This is an in-process synchronous coordinator, not a durable job queue or sandbox. Registered handlers run with the Python process's privileges. Integrators must keep handlers narrow, validate their own domain inputs, enforce authorization again at the resource boundary, and avoid registering dangerous capabilities casually. Approval is a software gate; a real application must connect it to a trusted human-approval interface. This component does not implement authentication, permission provisioning, network policy, process isolation, rollback, hard timeouts, or persistent audit storage. A running synchronous handler cannot be forcibly cancelled by this coordinator.
