# SenseNet

SenseNet finds fiber faults in a PON using the received power that every ONT already reports. We built it for the Nokia Ideathon 2026, focus area 2.5 (fiber sensing). We are three 2nd-year CSE (AI & ML) students at Easwari Engineering College.

Live demo: https://dhruvjoshi007.github.io/SenseNet/

## The problem

In India, the Department of Telecom put fibre cuts at about 10 lakh a year, with roughly ₹3,000 crore spent on repairs ([DT Next, 5 Dec 2022](https://www.dtnext.in/amp/story/city/2022/12/05/call-before-u-dig-app-to-prevent-damages-to-infra)). Most faults get found when customers call.

A GPON port feeds 16, 32 or 64 homes through passive splitters. When the feeder breaks, every one of those homes raises its own alarm. A small bend or some water in a closure is quieter. It costs a branch a little light, and the usual per-home alarm (around 3 dB below normal) never fires. DAS and OTDR can watch fiber, but they need extra hardware. Behind a splitter, an OTDR shot from the OLT also mixes every branch into one trace.

## The idea

A loss on one piece of fiber lowers the received power of every ONT below it and of no other ONT. If we know which homes hang off which splitter, the set of homes that changed points to the segment. The data already exists. ONTs report received power over OMCI (ITU-T G.988) in 0.002 dB steps, and the OLT measures each ONT's upstream power too.

## How it works

```
ONT Rx (OMCI) + OLT upstream Rx  ->  baseline per home  ->  change detection  ->  locate on the splitter tree  ->  guess the cause  ->  one alert
```

1. **Baseline.** Each home's normal level is the rolling mean of its recent readings that were not flagged. It freezes during an event so the fault isn't learned as normal. Temperature moves every fiber in a cable together, so we take that trend from a neighbouring port.
2. **Detection.** Readings become z-scores. A two-sided CUSUM catches steps and slow drift, and a short-window variance test catches shaking. Loss of signal is flagged directly. If the quiet warm-up readings wobble slowly (we saw this in real data), a "wobble guard" learns their range and only alarms outside it.
3. **Location.** For each segment we work out what share of its ONTs look wrong. At 80% or more on the feeder, we blame the feeder. Otherwise we blame any branch at 80% or more, and otherwise single drops. Alerts for child segments fold into the parent.
4. **Cause.** The shape of the change gives a first guess: loss of signal is a cut, a dip that recovers is construction, slow loss over hours is water or aging. A calibrated gradient-boosting model (`ml.py`) refines this. A dying gasp or a climbing laser bias points at the ONT, not the fiber.

## Results

Everything below about PON faults comes from our simulator. We say so next to each number.

**Field-like test (simulated, `field.py`).** We ran 1,500 faults with 5-minute polling, 0.15 dB noise and faults from 0.3 to 4 dB. Customers switched ONTs off, 3% of readings went missing, and two homes were swapped between branches in the inventory.

| Simulated, field-like | SenseNet | 3 dB per-home alarm |
|---|---|---|
| Faults found | 94.3% (95% CI 93.1 to 95.5) | 55.9% |
| Exact segment named | 86.1% | n/a |
| Alerts per fault | 1.56 | 6.0 |
| Median time to detect | 14 min | n/a |
| False alerts per port per day | 0.71 (0.66 are homes that went dark without a dying gasp) | n/a |

![Faults found by type](results_field/field_by_type.png)

Vibration is the weak spot at 83%. Five minutes between readings is slow for shaking.

**Clean lab test (simulated, `evaluate.py`).** With 1-minute polling and 0.08 dB noise, SenseNet found 99.9% of faults and named the exact segment 98.8% of the time. We treat these as best-case numbers.

**Real data (`real_check.py`, `sim_twin.py`).** We ran the detector on public telemetry from the ARNO optical testbed in Pisa ([dataset](https://github.com/Network-And-Services/optical-failure-dataset)). It is a long-haul link, not a PON, so location was not tested.
- It found all 131 labelled hard failures and all 46 soft ones.
- On the soft-failure trace it first raised 9.5 false alarms an hour. The real signal had a slow ±0.9 dB wobble that our simulator never produced.
- When we added that wobble to a simulated copy of the experiment, the copy showed the same problem (14.2 an hour).
- The wobble guard brings the real trace to 0. We designed it after seeing that trace, so that 0 is not an independent result.
- Real reading noise on the stable amplifiers was 0.05 to 0.09 dB.

All result tables live in `data_export/sensenet_results.xlsx` (built by `export_excel.py`).

## What we have not shown

- No real PON telemetry yet. The Fraunhofer HHI OLT-OTDR dataset has real GPON faults and is available on request. It is our next test.
- A home that goes dark without a dying gasp looks the same as a cut drop fiber.
- SenseNet names a segment. Finding the exact metre needs an OTDR, and we have only designed that hand-off.
- Fault type is right about 70% of the time in the field-like test. Location is the part to trust.
- Related patents: US 11589141 and US 9042723. We combine known ideas and do not claim to be first.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q                                   # 13 unit tests, about 2 s
python demo.py --kind step_dip --segment branch_1 --magnitude 2   # one fault, prints the alert, saves demo.png
streamlit run app.py                                  # dashboard where you can inject faults
python evaluate.py --quick                            # lab test, 10 runs per cell (drop --quick for the full run, about 10 min)
python field.py                                       # field-like test
python real_check.py && python sim_twin.py            # real ARNO data and its simulated copies (downloads the CSVs)
python export_excel.py && python plots.py             # workbook and figures
python -m http.server -d web                          # the web demo
```

## Files

| File | What it does |
|---|---|
| `config.py` | every setting in one place |
| `topology.py`, `sim.py` | the PON tree and the simulated readings |
| `detect.py`, `localize.py`, `classify.py` | detection, location on the tree, cause |
| `ml.py`, `ml_compare.py`, `drift_model.py` | trained cause classifier and slow-drift detector |
| `alerts.py`, `baseline.py` | JSON alert output, and today's 3 dB per-home alarm for comparison |
| `evaluate.py`, `field.py`, `ablation.py` | lab test, field-like test, and switching parts off one at a time |
| `real_check.py`, `sim_twin.py` | real ARNO data and its simulated copies |
| `export_excel.py`, `plots.py` | results workbook and figures (each figure has its source printed under it) |
| `db.py`, `export_demo.py`, `export_results.py`, `web/` | SQLite database and the web demo |

## AI use

We came up with the idea and wrote the plan and roadmap. Claude (Anthropic) built the prototype from that plan. It wrote most of the code, drew the images in the deck, and helped with the wording. We decided what to test and checked every result. When our first numbers looked too good, we asked for a harsher test.


## Contributors
- **DhruvJoshi007**
- **goksking**
