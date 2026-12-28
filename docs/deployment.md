# Deployment: Docker, Compose, CI

## Docker

The image installs the wheel with the `api`, `mcp` and `pdf` extras. It runs as a non-root user (`refract`, uid 1000) and keeps the LLM cache and call log in the volume `/var/lib/refract`. By default it starts the REST API in demo mode, which needs no model and no key.

Docker and Compose publish the API on host port `15342` and forward it to port `8000` in the container. Open `http://localhost:15342/docs` for the interactive API docs. For access limited to this machine, use `-p 127.0.0.1:15342:8000` or set the same mapping under `ports` in Compose. A direct `refract serve` still defaults to `127.0.0.1:8000` and accepts `--port 15342`.

```powershell
# Demo mode (PowerShell 7). It replays recorded model answers.
docker build -t refract . && docker run --rm -p 15342:8000 refract

# In a second terminal, check that demo is True.
Invoke-RestMethod 'http://localhost:15342/health'

# with a model: the same variables as .env (LLM_BASE_URL, LLM_API_KEY, REFRACT_MODEL, …)
docker run --rm -p 15342:8000 --env-file .env refract refract serve --host 0.0.0.0

# your own data folder (profiles/, events/, knowledge/)
docker run --rm -p 15342:8000 --env-file .env -v "${PWD}/my_data:/data:ro" -e REFRACT_DATA_DIR=/data refract refract serve --host 0.0.0.0

# a config file
docker run --rm -p 15342:8000 --env-file .env -v "${PWD}/refract.toml:/config/refract.toml:ro" -e REFRACT_CONFIG=/config/refract.toml refract refract serve --host 0.0.0.0

# any other command: the interactive console, one analysis, the MCP server over stdio
docker run --rm -it --env-file .env refract refract shell
docker run --rm --env-file .env refract refract analyze --profile demo_coffee_ip --event ev_usn_vat_ru
docker run --rm -i refract refract mcp --demo
```

A model on the host (for example Ollama) is reachable from the container at `http://host.docker.internal:11434/v1`. On Linux, add `--add-host=host.docker.internal:host-gateway`.

Set `REFRACT_API_TOKEN` to require `Authorization: Bearer <token>` on application routes. `/health` and the FastAPI documentation routes stay public. Restrict access to those routes at the proxy if you expose the service beyond a trusted network. The container health check calls `/health` on port `8000` every 30 seconds.

## API capacity

Use one API worker per deployment while runs and jobs live in memory. Configure these positive integers (up to nine decimal digits) before the app starts. Invalid values stop startup.

| Environment variable | Default | Scope |
| --- | --- | --- |
| `REFRACT_API_MAX_CONCURRENT` | 4, or 1 in Compose | Active HTTP requests that can call the model, including asynchronous work after the HTTP response |
| `REFRACT_API_KEEP_JOBS` | 1000 | Completed jobs in completion order, including failed jobs |
| `REFRACT_API_MAX_EVENTS` | 1000 | Distinct new articles added with `POST /events` since startup |

Compose starts with one slot for local inference. Size this limit for the model server and available memory. Each app has its own limits. For a full event store, use inline news for single requests or load persistent events from a data directory before restarting. A restart discards in-memory events, jobs and insights. See [client retry behaviour](integrations.md#capacity-and-retention).

## Docker Compose with local models

`docker-compose.yml` runs three services:

- `ollama` is the model server. It sets `OLLAMA_CONTEXT_LENGTH=16384` because agent prompts are 6–12k tokens.
- `pull` runs once to download the models, then exits.
- `refract` is the API. It uses `examples/config/ollama-local.toml`, with endpoints and models taken from the environment.

```powershell
docker compose up -d                              # the first start downloads ≈ 9 GB of models
docker compose run --rm refract refract check     # structured output, context window, reasoning
docker compose run --rm refract refract shell

# To start with smaller models, set these before running Compose.
$env:MAIN_MODEL = 'qwen3.5:4b'
$env:VERIFIER_MODEL = 'gemma4:e4b'
docker compose up -d
```

For an NVIDIA GPU, uncomment the `deploy` block of `ollama` (this needs the NVIDIA Container Toolkit). Without a GPU the models run on the CPU, which is slow: expect minutes per analysis. The comments in `examples/config/ollama-local.toml` list model sizes by VRAM.

## CI

`.github/workflows/ci.yml` runs on every push to `main` and every pull request:

| Job | What it checks |
| --- | --- |
| `lint` | Ruff checks and formatting, Pyright for Linux and Windows |
| `test` | `pytest` on Linux (Python 3.10–3.13), Windows and macOS (3.10, 3.13); then the CLI without a model: `refract demo`, `analyze --demo`, `brief --demo`, a scripted `refract shell` session |
| `package` | Builds and installs the base wheel in isolation on Linux, Windows and macOS. Tests schema export and the packaged recordings outside the repository. |
| `docker` | Builds the image, checks Compose, exercises synchronous and background analysis, resumes the SSE stream and uploads `openapi.json`. |

None of the jobs needs a key or a model.
