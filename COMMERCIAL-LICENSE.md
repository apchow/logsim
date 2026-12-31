# Licensing: AGPL-3.0 or a commercial license

logsim is **dual-licensed**. You can use it under either option.

## 1. GNU Affero General Public License v3.0 or later (free)

The full text is in [`LICENSE`](LICENSE). In short:

- You may use, study, modify and redistribute logsim at no cost.
- If you distribute logsim, or a work based on it, you must release your source code under the AGPL.
- **If you let people interact with a modified logsim over a network, you must offer them its source code.** This is the AGPL's network clause (section 13). Running a hosted service counts.

Research, teaching, personal projects and internal evaluation without modification fit comfortably within the AGPL.

## 2. Commercial license (paid)

Choose the commercial license if the AGPL's obligations don't work for you. Typical cases:

| You want to… | Under AGPL | Under commercial license |
|---|---|---|
| Embed logsim in a closed-source product | not allowed | allowed |
| Offer a modified logsim as a hosted service without releasing your changes | not allowed | allowed |
| Keep your policy code, adapters or data connectors private | only if they are separate from logsim | allowed |
| Get a warranty and indemnity | none ("as is") | included, as written in the agreement |
| Get support and fixes with a response time | best effort, community | per agreement |

A commercial license is a written agreement between your organization and the copyright holder of logsim. This page explains the options; it is not that agreement. Terms are agreed case by case. **Prices are on request.**

### How to ask

Open a **"Commercial license inquiry"** issue on this repository using the issue template. Give your organization type and intended use. Leave out confidential details: issues are public, and we'll move to a private channel once we reply.

Related paid services:

- **Pilot evaluation**: we run your own data through logsim and compare dispatch policies. See [`docs/business/PILOT.md`](docs/business/PILOT.md).
- **Support retainer**: priority fixes, upgrade help, and custom policies or adapters.

## Contributions

Dual licensing only works if the copyright holder may license every line both ways. Contributors therefore agree to the [Contributor License Agreement](CLA.md). You keep your copyright, and your contribution stays available under the AGPL. See [`CONTRIBUTING.md`](CONTRIBUTING.md).

## Third-party components

Third-party code and data are covered by their own licenses, not by this dual license. Examples are the TSPLIB instance in `app/validation/data/`, and every dependency in `pyproject.toml`. See the provenance notes beside each one.
