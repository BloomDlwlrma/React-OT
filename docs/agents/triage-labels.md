# Triage Labels

The skills speak in terms of five canonical triage roles. This file maps those roles to the actual label strings used in this repo's issue tracker (`BloomDlwlrma/React-OT`). All ten labels below already exist in the tracker.

## Canonical triage labels

| Label in mattpocock/skills | Label in our tracker | Meaning                                  |
| -------------------------- | -------------------- | ---------------------------------------- |
| `needs-triage`             | `needs-triage`       | Maintainer needs to evaluate this issue  |
| `needs-info`               | `needs-info`         | Waiting on reporter for more information |
| `ready-for-agent`          | `ready-for-agent`    | Fully specified, ready for an AFK agent  |
| `ready-for-human`          | `ready-for-human`    | Requires human implementation            |
| `wontfix`                  | `wontfix`            | Will not be actioned                     |

When a skill mentions a role (e.g. "apply the AFK-ready triage label"), use the corresponding label string from this table.

## Wayfinder labels

Wayfinder maps and tickets use these five labels:

| Label                | Meaning                                  |
| -------------------- | ---------------------------------------- |
| `wayfinder:map`      | Wayfinder map issue                      |
| `wayfinder:research` | Wayfinder research ticket (AFK)          |
| `wayfinder:prototype`| Wayfinder prototype ticket (HITL)        |
| `wayfinder:grilling` | Wayfinder grilling ticket (HITL)         |
| `wayfinder:task`     | Wayfinder task ticket                    |

Wayfinder tickets carry **only** `wayfinder:*` labels, never a triage label such as `ready-for-agent`: they are decisions, not implementation work.
