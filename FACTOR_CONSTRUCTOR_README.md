# Factor Constructor

Web UI to build and preview a factor pipeline: drag factors from the bank, reorder them, edit parameters, and see the resulting series on the chart.

## Quick start

1. **Install dependencies** (from project root):

   ```bash
   pip install -e ".[constructor]"
   # or: pip install flask flask-cors
   ```

2. **Run the backend** (from project root):

   ```bash
   python factor_constructor_server.py
   ```

   Server runs at **http://0.0.0.0:5050**.

3. **Open the UI**:

   - Either open **http://localhost:5050** in a browser (the server serves `factor_constructor.html` at `/`).
   - Or open `factor_constructor.html` from the file system; then set the API base to `http://localhost:5050` if needed (the page uses `window.location.origin` when opened from the server).

## Features

- **Factor bank** (left): All available factors. Drag any factor into the pipeline to add it.
- **Pipeline** (bottom): Ordered list of factor blocks. The chain is applied in order (same as `Row(factors=[...])`).
  - **Drag** a block horizontally to reorder (drop before/after another block).
  - **Click** a block to open the parameter modal and edit its `__init__` arguments.
  - **×** on a block removes it from the pipeline.
- **Chart** (center): Plots the **output series** of the current pipeline (the last factor’s `processed_values`). Updates when you change order, parameters, or date range.
- **Header**: Date range and frequency (`D` / `W-MON` / `MS`) for the generated series.

## API

- `GET /api/factors` — list of factor types with id, name, and parameter schema (name, default, kind, type).
- `POST /api/compute` — body: `{ "factors": [ { "id": "sales", "params": { "level": 100, "scale": 20 } }, ... ], "date_left", "date_right", "date_freq" }`. Returns `{ "dates", "series", "column_name", "columns" }` or `{ "error": "..." }`.

## Workspace from description (LLM)

- **Page**: Open `/workspace-generator` (or click "From description" in the sidebar). One text field: describe the workspace (hierarchies, factors, groups, dates). The app sends the text to an LLM (OpenAI) with the state schema; the generated JSON is saved as a new workspace and the app redirects to it.
- **API key**: Set `OPENAI_API_KEY` in the server environment, or enter the key in the form (sent as `X-OpenAI-Key` header).
- **Schema for LLM**: See `STATE_SCHEMA_LLM.md` — full JSON schema of state with few-shot examples for generating config from natural language.

## Notes

- Factor order matters: dependencies and applicators (e.g. Sales multiplying OOS, Trend, Seasonality) are resolved by the existing `Row.activate_factors` logic.
- The constructor uses the same factor classes and `Row` as the rest of fakedemand; only the UI and the small Flask API are new.
