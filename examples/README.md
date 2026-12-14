# Examples

| Folder | What it is | Use it for |
|---|---|---|
| [`byod_template/`](byod_template/) | A **returns** network (customers → return hubs) in the bring-your-own-data format, with blank CSV templates and a committed example report | Trying `logisticsbt evaluate`, and as the starting point for your own data ([format](../docs/bring-your-own-data.md)) |
| [`india_cod_rto/`](india_cod_rto/) | Three synthetic INR bundles (normal week, festive sale, COD-heavy seller) with return-to-origin parcels from courier delivery centres and customer returns, a courier-export template and committed reports | Trying logsim on Indian COD and RTO returns ([guide](../docs/india-cod-rto.md)) |
| [`demo/`](demo/) | A synthetic **outbound** delivery network (depot → customers, 2-hour windows) in the older multi-file ingestion format, with SHA-256 snapshots | Tests of the ingestion and snapshot code only |

**Don't judge the policies on `demo/`.** logsim simulates reverse logistics (pickups going back to a return hub), and every policy scores 0 % on time on this outbound network, because the orders don't match what the simulator models. For any evaluation, use `byod_template/` or your own returns data.
