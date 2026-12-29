<div align="center">

<img src="assets/script_title_header.png" width="100%" alt="Do LLMs Follow a Behavioral SCRIPT? Measuring Structural Choreography and Rigidity from Positions and Transitions">

<br>

<a href="https://mriyazat.github.io/script-metric/"><b>Step by step</b></a> — an interactive walkthrough of SCRIPT on real counselling data.
·

<a href="https://mriyazat.github.io/script-metric/project.html"><b>Project page</b></a> — the idea, the main results, and one reply taken through the metric.

<br>

<img src="assets/script_method_figure.png" width="100%" alt="Figure 1">

<sub><i>Figure 1 of the paper: from one annotated response to the score and the profile. The response (gold) is followed through every step.</i></sub>

<br><br>

<img src="assets/script_listening_figure.png" width="100%" alt="Figure 2">

<sub><i>Figure 2: where each behaviour sits, turn by turn. Five models repeat the same positional script at every stage of a conversation; the human therapist answering the same user changes as the conversation goes on. Right: the models' behaviour shifts with an explicit safety cue, far less with the affective intensity of the message.</i></sub>

<br><br>

<img src="assets/script_profile_figure.png" width="100%" alt="Figure B.3">

<sub><i>Figure B.3: tied scores, five profiles. Four of the five scores overlap; the profiles behind them name the model from a handful of annotated responses.</i></sub>

<br>


</div>

<br>

## Setup

<sub><i>Python 3.10+, two dependencies for the metric, five for the paper (the hand-built figures use a headless browser: an installed Google Chrome, or</i> <code>python -m playwright install chromium</code><i>). No API key needed: the blind LLM annotation layer of Testbed 1 is included as an event file (labels and positions, no text) at</i> <code>data/llm_span_events.csv</code><i>; the span-by-span agreement table of Appendix A ships as its result in</i> <code>data/</code><i>, and only regenerating it from scratch needs the per-reply cache, which a DeepSeek key rebuilds.</i></sub>

```bash
git clone https://github.com/Mriyazat/script-metric.git && cd script-metric
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash reproduce.sh data          # fetch and verify every input, once (~500 MB)
```

<br>

## Reproduce the paper

<sub><i>One command per table and figure. Each prints the files it wrote to</i> `out/`.</sub>

<table>
<tr><td><img src="https://img.shields.io/badge/Table%202-%C2%A75.1-26323a?style=flat-square" alt="Table 2"></td><td><code>bash reproduce.sh table2</code></td></tr>
<tr><td><img src="https://img.shields.io/badge/Table%203-%C2%A75.2-26323a?style=flat-square" alt="Table 3"></td><td><code>bash reproduce.sh table3</code></td></tr>
<tr><td><img src="https://img.shields.io/badge/Table%204-%C2%A75.3-26323a?style=flat-square" alt="Table 4"></td><td><code>bash reproduce.sh table4</code></td></tr>
<tr><td><img src="https://img.shields.io/badge/Figure%201-%C2%A73-3d6fae?style=flat-square" alt="Figure 1"></td><td><code>bash reproduce.sh fig1</code></td></tr>
<tr><td><img src="https://img.shields.io/badge/Figure%202-%C2%A75.1%E2%80%935.2-3d6fae?style=flat-square" alt="Figure 2"></td><td><code>bash reproduce.sh fig2</code></td></tr>
<tr><td><img src="https://img.shields.io/badge/Figure%203-%C2%A75.3-3d6fae?style=flat-square" alt="Figure 3"></td><td><code>bash reproduce.sh fig3</code></td></tr>
<tr><td><img src="https://img.shields.io/badge/all%20tables%20and%20figures%20above-%C2%A73%E2%80%935-2a9d8f?style=flat-square" alt="main"></td><td><code>bash reproduce.sh main</code></td></tr>
<tr><td><img src="https://img.shields.io/badge/all%20numbers%20in%20the%20prose-runs%20the%20appendix%20too-8e5bb5?style=flat-square" alt="numbers"></td><td><code>bash reproduce.sh numbers</code></td></tr>
<tr><td><img src="https://img.shields.io/badge/worked%20example-project%20page-e9a400?style=flat-square" alt="example"></td><td><code>bash reproduce.sh example</code></td></tr>
</table>

<sub><i>Appendix, one command per section.</i></sub>

<table>
<tr><td><img src="https://img.shields.io/badge/A-26323a?style=flat-square" alt="A"></td><td><code>bash reproduce.sh A</code></td>
    <td><img src="https://img.shields.io/badge/C.1-26323a?style=flat-square" alt="C.1"></td><td><code>bash reproduce.sh C1</code></td></tr>
<tr><td><img src="https://img.shields.io/badge/B.1-26323a?style=flat-square" alt="B.1"></td><td><code>bash reproduce.sh B1</code></td>
    <td><img src="https://img.shields.io/badge/C.2-26323a?style=flat-square" alt="C.2"></td><td><code>bash reproduce.sh C2</code></td></tr>
<tr><td><img src="https://img.shields.io/badge/B.2-26323a?style=flat-square" alt="B.2"></td><td><code>bash reproduce.sh B2</code></td>
    <td><img src="https://img.shields.io/badge/C.3-26323a?style=flat-square" alt="C.3"></td><td><code>bash reproduce.sh C3</code></td></tr>
<tr><td><img src="https://img.shields.io/badge/B.3-26323a?style=flat-square" alt="B.3"></td><td><code>bash reproduce.sh B3</code></td>
    <td><img src="https://img.shields.io/badge/C.4-26323a?style=flat-square" alt="C.4"></td><td><code>bash reproduce.sh C4</code></td></tr>
<tr><td><img src="https://img.shields.io/badge/B.4-26323a?style=flat-square" alt="B.4"></td><td><code>bash reproduce.sh B4</code></td>
    <td><img src="https://img.shields.io/badge/C.5-26323a?style=flat-square" alt="C.5"></td><td><code>bash reproduce.sh C5</code></td></tr>
<tr><td><img src="https://img.shields.io/badge/B.5-26323a?style=flat-square" alt="B.5"></td><td><code>bash reproduce.sh B5</code></td>
    <td><img src="https://img.shields.io/badge/C.6-26323a?style=flat-square" alt="C.6"></td><td><code>bash reproduce.sh C6</code></td></tr>
<tr><td><img src="https://img.shields.io/badge/D-26323a?style=flat-square" alt="D"></td><td><code>bash reproduce.sh D</code></td>
    <td><img src="https://img.shields.io/badge/all-2a9d8f?style=flat-square" alt="appendix"></td><td><code>bash reproduce.sh appendix</code></td></tr>
</table>

`bash reproduce.sh list` shows every target; `bash run_all.sh` runs the whole pipeline in order.

<br>

## Use SCRIPT on your own annotations

<sub><i>A CSV with</i> `response_id`, `label`, `position` <i>(span start in [0, 1]), one row per annotated span.</i> `examples/spans.csv` <i>is a ready-made example: 150 replies of one model under the 20-code manual.</i></sub>

```bash
python -m scriptmetric.metric  score    examples/spans.csv      # SCRIPT, C, M and z for the example

python -m scriptmetric.metric  score    spans.csv --shuffles 200 --bins 10 --profile out.json
python -m scriptmetric.metric  score    spans.csv --ceiling
python -m scriptmetric.metric  distance a.json b.json
python -m scriptmetric.metric  identify probe_spans.csv profiles_dir/

python -m scriptmetric.betting test    spans.csv --alpha 0.05 --ci
python -m scriptmetric.betting compare a.csv b.csv
```

```python
from scriptmetric import metric
score, profile = metric.compute(metric.load_spans("spans.csv"))
```

<br>

<br>

## Citation

If you use SCRIPT in your research, please cite our paper:

```bibtex
@inproceedings{badawi2026script,
  title={Do LLMs Follow a Behavioral Script? Measuring Structural Choreography and Rigidity from Positions and Transitions},
  author={Badawi, Abeer and Riyazat, Mohammadreza and Dolatabadi, Elham},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2026},
  url={https://scriptmetric.com/}
}
```



## Data

<sub><i>Datasets are downloaded from their original sources, at the exact versions used in the paper, by</i> `reproduce.sh data`<i>; none are stored in this repository.</i></sub>

[Cognitive Atrophy Benchmark](https://huggingface.co/datasets/abadawi/Cognitive_Atrophy_Benchmark) · [MINT / Lend an Ear](https://github.com/honglizhan/mint-empathy) · [AnnoMI](https://github.com/uccollab/AnnoMI) · [span annotations (WMT24, data-to-text, propaganda)](https://github.com/llm-span-annotators/span-annotation) · [RAGTruth](https://github.com/ParticleMedia/RAGTruth)
