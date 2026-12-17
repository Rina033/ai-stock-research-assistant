# AI Stock Research Assistant

**Explore company research through market data, searchable news, watchlists, and research notes.**

Built independently by **Rina** as a DataExpert.io bootcamp project. This Python project demonstrates data engineering and AI application patterns for stock research.

**Python · Databricks · PySpark · PostgreSQL / Lakebase · pgvector · sentence-transformers · FastMCP · Flask**

## At a glance

| Recruiter question | Answer |
| --- | --- |
| What problem does it explore? | Bringing market data, company news, watchlists, and research notes into a single research workflow. |
| How does the news path work? | Massive API → ingestion → PostgreSQL/Lakebase → article and chunk embeddings → pgvector retrieval → MCP research tools. |
| What can a user explore? | Quotes, performance, fundamentals, comparisons, news, watchlists, research notes, and paper-trading flows. |
| Where is the interface? | A Flask dashboard with Python intent handlers, plus a separate FastMCP server for MCP clients. |
| Can I run it locally in minutes? | Not yet verified end to end. It requires Databricks, database, and service credentials; see setup notes below. |

## Architecture

```mermaid
flowchart LR
    A[Massive API] --> B[Ingestion]
    B --> C[Lakebase / PostgreSQL]
    C --> D[Embedding pipeline]
    D --> E[pgvector document and chunk search]
    E --> F[MCP research tools]
    G[Market data and broker APIs] --> F
    G --> H[Flask dashboard]
    H --> I[Dashboard database and optional LLM summaries]
```

There are two related application paths: the Flask dashboard routes requests to Python intent handlers and can use an LLM for summaries; the separate MCP server exposes research tools to an MCP client. The dashboard is not presented as an autonomous agent or an MCP client.

## What the code demonstrates

| Capability | Where to look |
| --- | --- |
| Market news ingestion | [Massive API client](src/ingestion/massive_client.py), [ingestion app](app/ingestion_app.py), [Databricks notebooks](notebooks/) |
| Embeddings and chunking | [Embedding pipeline](src/embeddings/ingest_ticker_news_embeddings.py) |
| Vector retrieval and research tools | [FastMCP server](src/agent/alpaca_mcp_server.py) |
| Dashboard and request handling | [Flask app](app/app.py), [intent handlers](app/agent.py) |
| Database schemas and queries | [Dashboard database code](app/db.py), [SQL schemas](sql/) |
| Paper trading simulation | [Paper broker](src/agent/paper_broker.py) |

### Engineering details

- News articles are represented with document and overlapping content-chunk embeddings. The pipeline defaults to 800-character chunks with 100-character overlap.
- The MCP retrieval path stores 384-dimensional MiniLM embeddings in PostgreSQL pgvector and queries by cosine distance; HNSW indexes are defined in SQL.
- Repeat inserts use stable IDs and `ON CONFLICT DO NOTHING`. This skips existing records; it does not refresh changed article content.
- The Flask dashboard uses a Databricks embedding endpoint and computes cosine similarity in Python. If that endpoint is unavailable, it has a deterministic hash-vector fallback; those vectors are not semantic embeddings.
- Dashboard and MCP workflows use different schemas and embedding paths. Check the selected entry point before configuring tables or deployment.

## Run and configure

This is a Databricks-oriented project. A clean-machine, end-to-end setup has not been verified.

```bash
git clone https://github.com/Rina033/ai-stock-research-assistant.git
cd ai-stock-research-assistant
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The root requirements cover core packages, not a verified lockfile for every notebook or model-serving runtime. Select a workflow and prepare its required Databricks workspace, PostgreSQL/Lakebase database, API credentials, and (where applicable) model endpoints.

1. Review [.env.example](.env.example), [secret setup](src/ingestion/setup_secrets.py), and the connection helper. The example API hostname is a placeholder. Keep credentials out of Git; a local `.env` does not replace Databricks authentication or secret-scope access.
2. For news/vector retrieval, review [sql/schema.sql](sql/schema.sql). Research-note tools also use [sql/05_setup_research_notes.sql](sql/05_setup_research_notes.sql). The dashboard schema is separately defined in [app/db.py](app/db.py).
3. Choose the relevant entry point:

| Workflow | Entry point | Note |
| --- | --- | --- |
| News ingestion | [app/ingestion_app.py](app/ingestion_app.py) | Requires API and database access |
| Embedding generation | [embedding notebook export](src/embeddings/ingest_ticker_news_embeddings.py) | Runs in Databricks; uses `dbutils.widgets` and notebook display functions |
| Research dashboard | [app/app.py](app/app.py) | [app/app.yaml](app/app.yaml) launches it from the app source directory |
| MCP tools | [src/agent/alpaca_mcp_server.py](src/agent/alpaca_mcp_server.py) | Needs sibling broker modules, database configuration, and an MCP client |

The MCP deployment configuration at [app/mcp_app.yaml](app/mcp_app.yaml) points to a server located under `src/agent/`; deploying `app/` alone will not include that entry point.

Example dashboard requests (responses depend on configured services and data):

- `Add AAPL to my watchlist`
- `Compare AAPL and MSFT`
- `Show news for AAPL`
- `What changed since last visit?`

## Reproducible research-flow demo

Run the dashboard agent's actual intent routing and price-summary handler with deterministic fixture data:

```bash
python examples/demo_research_flow.py
```

The demo sends `Summarize AAPL performance` through `run_agent`. It stubs the market-data API, database writes, and LLM boundary, so it needs no credentials or network access. **The printed prices are sample fixtures, not live or historical market data.** The agent code formats the fixture quote and history as it would format service results.

Example output:

```text
DEMO ONLY: deterministic sample data; market API, database, and LLM are mocked.
Request: Summarize AAPL performance
Response:
**AAPL** — $193.25
Change: +1.25 (+0.65%)
Day Range: $191.50 - $194.10
Volume: 42,100,000

3-Month Performance:
  Return: +7.36%
  Range: $180.00 - $193.25
```

## Validation and limitations

Run the isolated, standard-library unit tests with:

```bash
python -m unittest discover -s tests -v
```

The tests in [tests/test_watchlist.py](tests/test_watchlist.py) cover watchlist intent routing, ticker extraction, and execution of the deterministic research-flow demo. Service boundaries are stubbed; tests make no network calls or database writes. They do not validate live API, database, embedding, MCP, or deployment behavior.

- No live hosted demo, retrieval relevance benchmark, latency result, or production-scale throughput is claimed.
- Some MCP functions include demo email defaults, and the dashboard supports a default user. Review identity handling before multi-user use.
- Notebook dependencies and deployment packaging need verification for the selected runtime.

## Repository guide

- [src/ingestion/](src/ingestion/) — API client, database connection, and secret setup
- [src/transformations/](src/transformations/) — transformation application and supporting clients
- [src/embeddings/](src/embeddings/) — Databricks notebook export for embeddings
- [src/agent/](src/agent/) — FastMCP server, market data adapters, and broker modules
- [app/](app/) — Flask dashboard, handlers, database queries, deployment configs
- [examples/](examples/) — deterministic research-flow demonstration
- [notebooks/](notebooks/) — exported Databricks workflows
- [sql/](sql/) — news/vector, watchlist, and research-note schemas

## Further reading

[Ingestion walkthrough](docs/day-1-ingestion.md) · [Embedding walkthrough](docs/day-2-embeddings.md) · [Dashboard and MCP walkthrough](docs/day-3-dashboard.md) · [SQL guide](docs/sql-readme.md)

See [LICENSE](LICENSE).
