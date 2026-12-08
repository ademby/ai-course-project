# Integrated Intelligent Agent for Emergency Management

This repository presents the final project of the Artificial Intelligence course we attended, during Fall 2026.
It demonstrates all the concepts and techniques we studied throughout this course.
## Blocks

| Block                                        | Files                                                    |
| -------------------------------------------- | -------------------------------------------------------- |
| 1 Environment & KR                           | `agent/env.py`, `data/*.json` (structured interface)     |
| 2 Logic (unification, deduction, resolution) | `agent/logic.py`, `agent/rules.py`                       |
| 3 ML + DL                                    | `agent/ml.py` (sklearn), `agent/dl.py` (GRU, NumPy BPTT) |
| 4 Search (UCS, A*, greedy baseline)          | `agent/search.py`                                        |
| 5 Planning (POP and Graphplan)               | `agent/planning.py`                                      |
| 6 Integration + dynamic replanning           | `agent/agent.py`, `main.py`                              |

## Run the project
```
pip install -r requirements.txt
python main.py train          # trains ML models (sklearn) and the GRU (pure NumPy) -> models/
python main.py demo           # 3 scenarios (complete + 2 dynamic) -> results/run_*.txt|json
python main.py scenario data/scenario_full.json
python ui_server.py          # web interface -> http://localhost:8000
python main.py interactive    # tiny shell: plan | add | down ID | up ID | meas PID HR SBP SPO2 | why Pred(args)
python experiments.py         # figures + search benchmark + logic traces -> results/
python tests/test_all.py
```


Optional: `pip install playwright && playwright install chromium && python make_screenshots.py` regenerates results/screenshots/.

Scale test: `python scale_benchmark.py` (about 4 min; add `quick` for a 1-min version) generates hospitals into data/scale/ and writes results/scale_results.json and results/fig_scale_*.png.
