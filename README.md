# Proof Pyramid DAG Theorem Prover

An automated mathematical theorem prover structured as a **proof pyramid DAG**—with the target theorem at the apex (`n_0001`), axioms at the base, and lemmas, subgoals, and propositions in between. Uses a closed-loop agentic proposer/critic workflow in `run_prover.py`, persisting state in a SQLite database.

Logging is a feature of this prover—every run records detailed step activity, so it is strongly advised to read `log.md`. It includes mathematical formatting for the proof attempts, making steps, lemmas, and subgoals easy to follow and read.

As automated systems explore ever deeper mathematical territory, the human challenge shifts from generating proofs to comprehending them—making `log.md` a human window into the cosmos of mathematics.

## Setup

1. Install dependencies:
   ```bash
   uv sync
   ```
2. Add your Gemini API key to a local `.env` file:
   ```env
   GEMINI_API_KEY=your_api_key_here
   ```

## Usage

```bash
uv run run_prover.py --steps 5 --project MY_CRAZY_COSMOS_PROJECT_INIT
```

### CLI Options

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--steps` | `1` | Number of proposer/critic cycles to run |
| `--problem` | `P = NP` statement | Target theorem statement (`n_0001` if DB is empty) |
| `--problem-file` | `None` | Path to a text/markdown file with the problem statement |
| `--project` | `"PNP"` | Project/run name for default DB and log filenames |
| `--model` | `None` | Gemini model ID override |
| `--inspect` | `False` | Inspect DAG state & validation and exit |
| `--no-critic` | `False` | Skip the critic/verifier turn each step |
| `--summary-every` | `1` | Update recursive strategic summary every `N` steps (`0` disables) |
